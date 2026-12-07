"""Robust parallel model downloader (HTTP range requests with timeouts, retries and SHA-256 verification).
Models are stored in <project>/models/<owner>__<name>/ and picked up automatically by common.MODELS."""
from __future__ import annotations
import os, sys, time, hashlib, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from .common import MODELS, ROOT, log, jdump, P, local_model_dir
from .prefetch import pick_files

CHUNK = 8 * 1024 * 1024


def _meta(repo, fn):
    from huggingface_hub import hf_hub_url, get_hf_file_metadata
    m = get_hf_file_metadata(hf_hub_url(repo, fn))
    return m.size, (m.etag or "").strip('"'), m.location


def _from_hf_cache(repo, fn, size, dst):
    """Reuse a complete copy already present in the Hugging Face cache (HF_HOME)."""
    import glob, shutil
    hub = os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--" + repo.replace("/", "--"), "snapshots")
    for c in glob.glob(os.path.join(hub, "*", fn.replace("/", os.sep))):
        if os.path.getsize(c) == size:
            shutil.copyfile(c, dst)
            open(dst + ".ok", "w").close()
            log("  reused cached", fn)
            return True
    return False


def download_file(repo, fn, dst, workers=16):
    import requests, json
    size, etag, url = _meta(repo, fn)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == size and os.path.exists(dst + ".ok"):
        return size
    if size and _from_hf_cache(repo, fn, size, dst):
        return size
    if size is None or size < 64 * 1024 * 1024:   # small files: single stream
        for attempt in range(8):
            try:
                with requests.get(url, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    with open(dst + ".part", "wb") as f:
                        for b in r.iter_content(1 << 20):
                            f.write(b)
                os.replace(dst + ".part", dst)
                open(dst + ".ok", "w").close()
                return os.path.getsize(dst)
            except Exception as e:
                log("retry small", fn, repr(e)[:120]); time.sleep(2 + attempt * 2)
                size, etag, url = _meta(repo, fn)
        raise RuntimeError("failed " + fn)
    part, side = dst + ".part", dst + ".chunks"
    finished = set()
    if os.path.exists(part) and os.path.getsize(part) == size and os.path.exists(side):
        with open(side) as f:
            finished = {int(l) for l in f if l.strip()}
    else:
        with open(part, "wb") as f:
            f.truncate(size)
        open(side, "w").close()
    ranges = [(o, min(o + CHUNK, size) - 1) for o in range(0, size, CHUNK) if o not in finished]
    done = [sum(min(CHUNK, size - o) for o in finished)]
    lock = threading.Lock()
    state = {"url": url}

    def fetch(rg):
        a, b = rg
        for attempt in range(12):
            try:
                with requests.get(state["url"], headers={"Range": f"bytes={a}-{b}"}, stream=True, timeout=(15, 30)) as r:
                    if r.status_code in (401, 403):
                        raise RuntimeError("url expired")
                    r.raise_for_status()
                    data = r.content
                if len(data) != b - a + 1:
                    raise RuntimeError(f"short read {len(data)}")
                with open(part, "r+b") as f:
                    f.seek(a); f.write(data)
                with lock:
                    done[0] += len(data)
                    with open(side, "a") as sf:
                        sf.write(f"{a}\n")
                return
            except Exception as e:
                time.sleep(1 + attempt)
                if "expired" in str(e) or attempt % 4 == 3:
                    try:
                        state["url"] = _meta(repo, fn)[2]
                    except Exception:
                        pass
        raise RuntimeError(f"chunk {a}-{b} failed")

    t0, last = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, rg) for rg in ranges]
        for i, fu in enumerate(as_completed(futs)):
            fu.result()
            if time.time() - last > 15:
                last = time.time()
                log(f"  {fn}: {done[0] / 1e9:.2f}/{size / 1e9:.2f} GB  {done[0] / 1e6 / (time.time() - t0):.1f} MB/s")
    if len(etag) == 64:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != etag:
            raise RuntimeError(f"sha256 mismatch for {fn}")
    os.replace(part, dst)
    if os.path.exists(side):
        os.remove(side)
    open(dst + ".ok", "w").close()
    log(f"  done {fn} {size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
    return size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--background", action="store_true")
    a = ap.parse_args()
    if a.background:
        import subprocess
        logp = os.path.join(P["logs"], f"fastdl_bg_{a.keys.replace(',', '_')[:40]}.log")
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0
        with open(logp, "w", encoding="utf-8") as lf:
            subprocess.Popen([sys.executable, "-u", "-m", "unigen.fastdl", "--keys", a.keys, "--workers", str(a.workers)],
                             stdout=lf, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             env=os.environ.copy(), creationflags=flags)
        log("background download started ->", logp)
        return
    from .common import HUB_IDS
    rep = {}
    for k in a.keys.split(","):
        repo = HUB_IDS[k]
        d = local_model_dir(repo)
        try:
            files = pick_files(repo)
            tot = 0
            for fn in files:
                tot += download_file(repo, fn, os.path.join(d, fn.replace("/", os.sep)), a.workers) or 0
            open(os.path.join(d, "COMPLETE"), "w").close()
            rep[k] = {"repo": repo, "ok": True, "gb": round(tot / 1e9, 2), "n_files": len(files)}
            log("OK", k, repo, rep[k]["gb"], "GB")
        except Exception as e:
            rep[k] = {"repo": repo, "ok": False, "err": repr(e)[:300]}
            log("FAIL", k, repr(e)[:300])
    jdump(rep, os.path.join(P["logs"], f"fastdl_{a.keys.replace(',', '_')[:40]}.json"))


if __name__ == "__main__":
    main()
