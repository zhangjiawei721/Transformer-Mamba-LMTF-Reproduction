import subprocess,time,datetime,json
from common import check
def query(option, fields):
    return subprocess.check_output(["nvidia-smi",option+"="+fields,"--format=csv,noheader,nounits"],text=True,timeout=8).strip()

def sample():
    fields="uuid,driver_version,temperature.gpu,clocks.sm,clocks.mem,pstate,power.draw,power.limit,memory.free,utilization.gpu"
    vals=query("--query-gpu",fields)
    check("\n" not in vals,"More than one GPU")
    row=dict(zip(fields.split(","),[v.strip() for v in vals.split(",")]))
    row["compute_pids"]=query("--query-compute-apps","pid").splitlines()
    for field in ["clocks_throttle_reasons.active","clocks_throttle_reasons.hw_thermal_slowdown","clocks_throttle_reasons.sw_thermal_slowdown"]:
        try: row[field]=query("--query-gpu",field)
        except subprocess.CalledProcessError: row[field]="unavailable"
    row["utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    return row

def validate(r, gpu, pid):
    check((r["uuid"],r["driver_version"])==(gpu[2],gpu[3]),"Device changed")
    check(all(p==str(pid) for p in r["compute_pids"]),"Competing process")
    check(int(r["temperature.gpu"])<85 and int(r["memory.free"])>=2048,"Temperature or memory limit")
    check(not any(r.get(k,"").lower()=="active" for k in ("clocks_throttle_reasons.hw_thermal_slowdown","clocks_throttle_reasons.sw_thermal_slowdown")),"Thermal throttling")
    if pid is None: check(int(r["utilization.gpu"])==0,"GPU busy")

def monitored(cmd,env,logpath,bound):
    with logpath.open("x") as log:
        def inspect(pid):
            row=sample()
            validate(row,bound,pid)
            log.write(json.dumps({k:v for k,v in row.items() if k not in ("uuid","utc","compute_pids")})+"\n")
            log.flush()
        for i in range(3):
            inspect(None)
            if i<2:time.sleep(2)
        child=subprocess.Popen(cmd,env=env)
        try:
            while child.poll() is None:
                inspect(child.pid)
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:pass
        except BaseException:
            if child.poll() is None:child.terminate();child.wait()
            raise
        check(child.returncode==0,"timing child failed")
        inspect(child.pid)
