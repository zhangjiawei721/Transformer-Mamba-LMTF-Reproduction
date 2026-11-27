"""One diagnostic forward. No timings are reported from this instrumented process."""
import math
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from common import check,read,save,sha,precision
# Exact Kineto API names. Unlisted spellings remain available in the raw trace.
LAUNCH_APIS = {
    "cuda_runtime": {"cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel"},
    "cuda_driver": {"cuLaunchKernel", "cuLaunchKernelEx", "cuLaunchCooperativeKernel"},
}


def associated(events):
    """Join one device kernel to one classified API and an ordered module scope chain."""
    def valid_span(e):
        return (e.get("ph") == "X" and all(type(e.get(k)) in (int,float) and math.isfinite(e[k])
                for k in ("ts","dur")) and e["dur"] >= 0)

    spans = [e for e in events if valid_span(e)]
    scopes = [e for e in spans if e.get("cat") == "user_annotation" and e["name"].startswith("C04/")]
    check(scopes, "profiler module ranges missing")
    ops = [e for e in spans if e.get("cat") == "cpu_op"]
    kernels = [e for e in events if e.get("cat") == "kernel"]

    def correlation(e):
        value = e.get("args", {}).get("correlation")
        return value if type(value) is int and value > 0 else None

    def interval(e):
        start = e["ts"]
        return start, start + e["dur"]

    def enclosed(e, pool):
        start, end = interval(e)
        return sorted((p for p in pool if p.get("pid") == e["pid"] and p.get("tid") == e["tid"]
                       and p["ts"] <= start and interval(p)[1] >= end), key=lambda p: -p["dur"])

    def module_chain(e):
        if e.get("pid") is None or e.get("tid") is None or e["dur"] <= 0:
            return [], "invalid_cpu_range"
        start, end = interval(e)
        relevant = [p for p in scopes if (p.get("pid"), p.get("tid")) == (e["pid"], e["tid"])
                    and p["ts"] < end and interval(p)[1] > start]
        parents = enclosed(e, relevant)
        if not parents:
            return [], "no_enclosing_module"
        if len(relevant) != len(parents):
            return [], "partial_module_overlap"
        for outer, inner in zip(parents, parents[1:]):
            lo, hi = interval(outer)
            a, b = interval(inner)
            if (lo, hi) == (a, b) or a < lo or b > hi or not inner["name"].startswith(outer["name"] + "."):
                return [], "ambiguous_module_nesting"
        return [p["name"] for p in parents], None

    host_by_id = defaultdict(list)
    device_counts = defaultdict(int)
    for event in events:
        cid = correlation(event)
        if cid is not None and event.get("cat") in LAUNCH_APIS:
            host_by_id[cid].append(event)
    for event in kernels:
        device_counts[correlation(event)] += 1

    cpu = []
    for op in ops:
        ranges, _ = module_chain(op)
        if ranges:
            cpu.append(dict(op=op["name"], ranges=ranges, ts=op["ts"], pid=op["pid"], tid=op["tid"]))

    devices = []
    for kernel in kernels:
        cid = correlation(kernel)
        hits = host_by_id.get(cid, [])
        ranges, operators = [], []
        launch = None
        if not valid_span(kernel):
            reason = "missing_kernel_interval"
        elif cid is None:
            reason = "missing_or_invalid_correlation"
        elif len(hits) != 1 or device_counts[cid] != 1:
            reason = "nonunique_or_absent_correlation"
        elif hits[0].get("name") not in LAUNCH_APIS[hits[0]["cat"]]:
            reason = "unrecognized_launch_api"
        elif not valid_span(hits[0]):
            reason = "missing_launch_interval"
        else:
            launch = hits[0]
            ranges, reason = module_chain(launch)
            if launch["ts"] > kernel["ts"]:
                ranges, reason = [], "kernel_precedes_launch"
            if ranges:
                operators = [op["name"] for op in enclosed(launch, ops)]
        devices.append(dict(name=kernel["name"], correlation=cid, device=kernel.get("args", {}).get("device"),
                            launch_api=launch["name"] if launch else None, launch_ts=launch["ts"] if launch else None,
                            cpu_pid=launch.get("pid") if launch else None, cpu_tid=launch.get("tid") if launch else None,
                            ranges=ranges, operators=operators, attribution="linked" if ranges else "unidentified",
                            reason=reason))
    return dict(cpu_ops=cpu, device_kernels=devices, scope_count=len(scopes),
                module_kernel_status="linked evidence present" if any(d["ranges"] for d in devices) else "unidentified")


def scan_observer(wrapper_code, forward_code, owner, observations):
    """Attach SelectiveScanFn.forward observations to the invoking Python wrapper frame."""
    wrappers, forwards = {}, {}
    def observe(frame, event, arg):
        if frame.f_code is wrapper_code:
            if event == "call":
                item = dict(module=owner(), wrapper_entered=True, wrapper_returned_value=False, forward_calls=[])
                wrappers[frame] = item
                observations.append(item)
            elif event == "return" and frame in wrappers:
                wrappers.pop(frame)["wrapper_returned_value"] = arg is not None
        elif frame.f_code is forward_code:
            if event == "call":
                ancestor = frame.f_back
                while ancestor is not None and ancestor not in wrappers:
                    ancestor = ancestor.f_back
                if ancestor is not None:
                    item = dict(line42=False, resumed_after_line42=False, exception_at_line42=False, returned_value=False)
                    wrappers[ancestor]["forward_calls"].append(item)
                    forwards[frame] = item
            elif frame in forwards:
                item = forwards[frame]
                if event == "line" and frame.f_lineno == 42:
                    item["line42"] = True
                elif event == "line" and frame.f_lineno > 42 and item["line42"] and not item["exception_at_line42"]:
                    item["resumed_after_line42"] = True
                elif event == "exception" and frame.f_lineno == 42:
                    item["exception_at_line42"] = True
                elif event == "return":
                    forwards.pop(frame)["returned_value"] = arg is not None
    return observe


def capture(model,tensors,dest,task):
    import torch
    from mamba_ssm.modules import mamba_simple as ms
    from mamba_ssm.ops import selective_scan_interface as iface
    check(sys.gettrace() is None and sys.getprofile() is None,"pre-existing tracer")
    precision(torch)
    B=tensors[0].shape[0]
    check(dest.name==f"B{B}", "batch output location")
    H=task["H"]
    check(B in (1,32) and [tuple(t.shape) for t in tensors]==[(B,96,7),(B,96,4),(B,48+H,7),(B,48+H,4)]
          and all(t.device==torch.device("cuda:0") and t.dtype==torch.float32 for t in tensors),"input contract")
    check(not any(m.training for m in model.modules()),"eval mode")
    dest.mkdir(exist_ok=False)
    registry={}; calls=[]; stack=[]; pycalls=[]; executed=defaultdict(list)
    mods=dict(model.named_modules())
    mambas={id(m):n for n,m in mods.items() if isinstance(m,ms.Mamba)}
    for n,m in mods.items():
        if id(m) in mambas:
            registry[n]=dict(kind="Mamba",**{k:getattr(m,k) for k in ("use_fast_path","d_model","d_state","d_conv","expand","d_inner","dt_rank")})
        elif isinstance(m,torch.nn.Conv1d):
            parent=n.rpartition(".")[0]
            registry[n]=dict(kind="Mamba short convolution" if parent in mambas.values() else
                              "encoder feed-forward" if n.rsplit(".",1)[-1] in ("conv1","conv2") else "other Conv1d",
                              kernel_size=list(m.kernel_size),groups=m.groups)
    scan_calls=[]
    observe=scan_observer(iface.selective_scan_fn.__code__, iface.SelectiveScanFn.forward.__code__,
                          lambda: stack[-1][0] if stack else None, scan_calls)
    def python_trace(frame,event,arg):
        if frame.f_code is ms.Mamba.forward.__code__:
            name=mambas.get(id(frame.f_locals.get("self")))
            if name and event=="line":executed[name].append(frame.f_lineno)
            return python_trace
        if stack and frame.f_code.co_filename==iface.__file__:
            observe(frame,event,arg)
            if event in ("call","line"):
                pycalls.append([stack[-1][0],event,frame.f_code.co_name,frame.f_lineno])
            return python_trace
        return None
    def hooks(name):
        def enter(module,args):
            scope=torch.profiler.record_function("C04/"+name)
            scope.__enter__()
            stack.append((name,scope))
            calls.append(dict(module=name,ordinal=len(calls)+1,shapes=[list(x.shape) for x in args if torch.is_tensor(x)]))
        def leave(module,args,output):
            active,scope=stack.pop()
            check(active==name,"scope nesting")
            scope.__exit__(None,None,None)
        return enter,leave
    with torch.no_grad(), ExitStack() as cleanup:
        for n in registry:
            enter,leave=hooks(n)
            cleanup.callback(mods[n].register_forward_pre_hook(enter).remove)
            cleanup.callback(mods[n].register_forward_hook(leave).remove)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True,with_stack=True) as prof:
            try:
                sys.settrace(python_trace)
                y=model(*tensors)
                torch.cuda.synchronize()
                check(not stack,"unclosed module range")
            finally:
                sys.settrace(None)
                while stack: stack.pop()[1].__exit__(None,None,None)
        prof.export_chrome_trace(str(dest/"trace.json"))
    info=dict(shape=list(y.shape),dtype=str(y.dtype),device=str(y.device),finite=bool(torch.isfinite(y).all().item()))
    check(info==dict(shape=[B,H,7],dtype="torch.float32",device="cuda:0",finite=True),info)
    for n,entry in registry.items():
        entry["call_count"]=sum(c["module"]==n for c in calls)
        if entry["kind"]=="Mamba":
            path_lines=set(executed.get(n,[]))
            entry["branch_observations"]={
                "entered_inner_call_site":146 in path_lines,
                "entered_specialized_causal_call_site":172 in path_lines,
                "ordinary_conv1d_line_and_child_call":169 in path_lines and any(c["module"]==n+".conv1d" for c in calls),
                "standalone_scan_line_and_function_call":189 in path_lines and any(
                    caller==n and event=="call" and fn=="selective_scan_fn" for caller,event,fn,_ in pycalls)}
    evidence=dict(task=task["id"],batch=B,registry=registry,calls=calls,forward_lines=dict(executed),
                  interface_events=pycalls,selective_scan_calls=scan_calls,output=info,functions={n:callable(getattr(ms,n,None)) for n in
                  ("causal_conv1d_fn","mamba_inner_fn","selective_scan_fn")},trace_sha256=sha(dest/"trace.json"),
                  mamba_sha256=sha(Path(ms.__file__)),interface_sha256=sha(Path(iface.__file__)))
    save(dest/"module_evidence.json",evidence)
    linked=associated(read(dest/"trace.json")["traceEvents"])
    save(dest/"operator_kernel_links.json",linked)
    check(linked["device_kernels"] and linked["cpu_ops"],"Missing CUDA or scoped CPU activity; retain trace for review")
    names=[c["module"] for c in calls if registry[c["module"]]["kind"]=="Mamba"]
    if task["model"]=="TimeMachine":
        check([n.split(".")[-1] for n in names]==["mamba3","mamba4","mamba1","mamba2"] and len(mambas)==4,"TimeMachine call topology")
        cfg=task["config"]
        expected=[(1,cfg["n1"]),(cfg["n1"],1),(cfg["n2"],1),(1,cfg["n2"])]
        check([c["shapes"][0] for c in calls if c["module"] in names]==[[B*7,l,d] for l,d in expected],"TimeMachine token axes")
    else:
        check(len(mambas)==8 and [n.split(".")[-1] for n in names]==["attention","attention_r"]*2
              and sorted(n.split(".")[-1] for n in mambas.values() if not registry[n]["call_count"])==["man","man","man2","man2"],"S-Mamba call topology")
        check(sum(v["call_count"] for v in registry.values() if v["kind"]=="encoder feed-forward")==4,"encoder feed-forward calls")
    check(all(executed[n] for n in names),"Mamba source lines missing")
    save(dest/"condition_complete.json",dict(task=task["id"],batch=B,output=info,
         files={n:sha(dest/n) for n in ("trace.json","operator_kernel_links.json","module_evidence.json")}))
