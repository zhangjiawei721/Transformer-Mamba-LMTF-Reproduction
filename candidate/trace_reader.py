import math
from collections import defaultdict
from common import check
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


