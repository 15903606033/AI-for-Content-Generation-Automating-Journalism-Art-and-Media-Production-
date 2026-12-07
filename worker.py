"""
UniGen-Media job worker.

Runs experiment jobs that are placed (as JSON files) in  <project>/jobs/queue/.
A job may only run a Python module inside the project's own `code/unigen` package,
using the project's virtual environment.  Nothing outside the project folder is touched:
all caches (Hugging Face, pip, torch, temp) are redirected into the project folder.

Job file format (jobs/queue/<id>.json):
    {"module": "unigen.stage_xyz", "args": ["--flag", "value"], "timeout_h": 6}

Stop the worker by closing its window, or by creating the file  jobs/STOP .
"""
import os, sys, json, time, re, subprocess, shutil, ctypes, datetime, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
J = os.path.join(ROOT, "jobs")
Q, RUN, DONE = (os.path.join(J, d) for d in ("queue", "running", "done"))
LOGD = os.path.join(ROOT, "logs", "jobs")
for d in (Q, RUN, DONE, LOGD):
    os.makedirs(d, exist_ok=True)

ENV = dict(os.environ)
ENV.update({
    "HF_HOME": os.path.join(ROOT, "hf_cache"),
    "TORCH_HOME": os.path.join(ROOT, "cache", "torch"),
    "PIP_CACHE_DIR": os.path.join(ROOT, "cache", "pip"),
    "TMP": os.path.join(ROOT, "cache", "tmp"),
    "TEMP": os.path.join(ROOT, "cache", "tmp"),
    "MPLCONFIGDIR": os.path.join(ROOT, "cache", "mpl"),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONPATH": CODE,
    "UNIGEN_ROOT": ROOT,
})
for k in ("TMP", "MPLCONFIGDIR"):
    os.makedirs(ENV[k], exist_ok=True)

MODULE_RE = re.compile(r"^unigen(\.[A-Za-z_][A-Za-z0-9_]*)+$")
ARG_RE = re.compile(r"^[A-Za-z0-9_\-\.=,:/ ]*$")


def keep_awake(on=True):
    """Ask Windows not to sleep while this process runs (reverts automatically when it exits)."""
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def gpu_stats():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        t = pynvml.nvmlDeviceGetTemperature(h, 0)
        return {"mem_used_gb": round(m.used / 1e9, 2), "mem_total_gb": round(m.total / 1e9, 2),
                "util": u.gpu, "temp_c": t}
    except Exception as e:
        return {"err": repr(e)}


def heartbeat(state, job=None):
    hb = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "state": state,
          "job": job, "gpu": gpu_stats()}
    tmp = os.path.join(J, "worker_heartbeat.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=1)
    os.replace(tmp, os.path.join(J, "worker_heartbeat.json"))


def run_job(path):
    jid = os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8") as f:
        job = json.load(f)
    mod, args = job.get("module", ""), [str(a) for a in job.get("args", [])]
    rp = os.path.join(RUN, os.path.basename(path))
    shutil.move(path, rp)
    res = {"id": jid, "module": mod, "args": args, "start": datetime.datetime.now().isoformat(timespec="seconds")}
    if not MODULE_RE.match(mod) or not all(ARG_RE.match(a) for a in args):
        res.update({"returncode": -100, "error": "rejected: module/args not allowed"})
    else:
        log = os.path.join(LOGD, jid + ".log")
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as lf:
            p = subprocess.Popen([sys.executable, "-u", "-m", mod] + args, cwd=CODE, env=ENV,
                                 stdout=lf, stderr=subprocess.STDOUT)
            limit = float(job.get("timeout_h", 12)) * 3600
            while p.poll() is None:
                heartbeat("running", jid)
                if os.path.exists(os.path.join(J, "KILL")):
                    p.kill(); os.remove(os.path.join(J, "KILL")); res["killed"] = True
                if time.time() - t0 > limit:
                    p.kill(); res["timeout"] = True
                time.sleep(20)
        res.update({"returncode": p.returncode, "minutes": round((time.time() - t0) / 60, 2)})
    res["end"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(DONE, jid + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.remove(rp)
    print(f"[{res['end']}] job {jid} finished rc={res.get('returncode')} ({res.get('minutes')} min)", flush=True)


def pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        try:
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                return True
        except Exception:
            pass
        return False


def single_instance() -> bool:
    lk = os.path.join(J, "worker.lock")
    if os.path.exists(lk):
        try:
            pid = int(open(lk).read().strip())
            if pid != os.getpid() and pid_alive(pid):
                return False
        except Exception:
            pass
    with open(lk, "w") as f:
        f.write(str(os.getpid()))
    return True


def env_ready() -> bool:
    r = subprocess.run([sys.executable, "-c", "import pandas, torch, transformers, diffusers, huggingface_hub"],
                       env=ENV, capture_output=True)
    return r.returncode == 0


def main():
    if not single_instance():
        print("Another worker is already running - this window can be closed.", flush=True)
        return
    while not env_ready():
        heartbeat("waiting_for_setup")
        print("waiting for setup to finish installing packages ...", flush=True)
        time.sleep(60)
    keep_awake(True)
    print("UniGen-Media worker started. Close this window to stop. Project:", ROOT, flush=True)
    # re-queue jobs interrupted by a previous shutdown
    for f in os.listdir(RUN):
        shutil.move(os.path.join(RUN, f), os.path.join(Q, f))
    while True:
        if os.path.exists(os.path.join(J, "STOP")):
            os.remove(os.path.join(J, "STOP"))
            heartbeat("stopped")
            break
        jobs = sorted(f for f in os.listdir(Q) if f.endswith(".json"))
        if jobs:
            try:
                print(f"[{datetime.datetime.now():%H:%M:%S}] starting job {jobs[0]}", flush=True)
                run_job(os.path.join(Q, jobs[0]))
            except Exception:
                traceback.print_exc()
                time.sleep(5)
        else:
            heartbeat("idle")
            time.sleep(15)
    keep_awake(False)


if __name__ == "__main__":
    main()
