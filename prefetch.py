"""Download all model checkpoints into the project-local Hugging Face cache (HF_HOME=<project>/hf_cache)."""
from __future__ import annotations
import os, sys, argparse, urllib.request
from .common import MODELS, P, log, jdump, ROOT

SKIP = (".h5", ".msgpack", ".ot", ".onnx", ".ckpt", ".pt", ".tflite", ".mlmodel", ".gguf")
SKIP_DIRS = ("onnx/", "openvino/", "coreml/", "flax_model", "tf_model", "rust_model")


def pick_files(repo: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo)
    files = [f for f in files if not f.endswith(SKIP) and not f.startswith(SKIP_DIRS) and "/onnx/" not in f]
    is_diffusers = "model_index.json" in files
    if is_diffusers:
        keep = [f for f in files if "/" in f or f == "model_index.json"]
        keep = [f for f in keep if not f.endswith(".bin") and not f.startswith(("safety_checker/", "feature_extractor/"))]
        weights = [f for f in keep if f.endswith(".safetensors")]
        comps = {f.split("/")[0] for f in weights}
        out = [f for f in keep if not f.endswith(".safetensors")]
        for c in comps:
            cw = [f for f in weights if f.startswith(c + "/")]
            fp16 = [f for f in cw if ".fp16." in f]
            out += fp16 if fp16 else [f for f in cw if "non_ema" not in f and "ema" not in f.split("/")[-1]] or cw
        return out
    st = [f for f in files if f.endswith(".safetensors")]
    if st:
        return [f for f in files if not f.endswith(".bin") or "training_args" in f]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="all")
    ap.add_argument("--background", action="store_true", help="detach and download while GPU jobs run")
    a = ap.parse_args()
    if a.background:
        import subprocess
        logp = os.path.join(P["logs"], f"prefetch_bg_{a.keys.replace(',', '_')[:40]}.log")
        flags = 0x00000008 | 0x00000200 if os.name == "nt" else 0   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        with open(logp, "w", encoding="utf-8") as lf:
            subprocess.Popen([sys.executable, "-u", "-m", "unigen.prefetch", "--keys", a.keys], stdout=lf, stderr=subprocess.STDOUT,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=os.environ.copy(), creationflags=flags)
        log("background prefetch started ->", logp)
        return
    from huggingface_hub import snapshot_download
    keys = list(MODELS) if a.keys == "all" else a.keys.split(",")
    report = {}
    for k in keys:
        repo = MODELS[k]
        try:
            files = pick_files(repo)
            path = snapshot_download(repo, allow_patterns=files)
            size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
            report[k] = {"repo": repo, "ok": True, "n_files": len(files), "gb": round(size / 1e9, 2)}
            log("OK", k, repo, report[k]["gb"], "GB")
        except Exception as e:
            report[k] = {"repo": repo, "ok": False, "err": repr(e)[:400]}
            log("FAIL", k, repo, repr(e)[:400])
    # LAION improved aesthetic predictor head (MLP on CLIP ViT-L/14 embeddings)
    ap_path = os.path.join(ROOT, "cache", "aesthetic", "sac+logos+ava1-l14-linearMSE.pth")
    os.makedirs(os.path.dirname(ap_path), exist_ok=True)
    if not os.path.exists(ap_path):
        try:
            urllib.request.urlretrieve("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth", ap_path)
            report["aesthetic_head"] = {"ok": True, "path": ap_path}
        except Exception as e:
            report["aesthetic_head"] = {"ok": False, "err": repr(e)}
    jdump(report, os.path.join(P["logs"], f"prefetch_{a.keys.replace(',', '_')[:40]}.json"))
    log("prefetch done", sum(v.get("ok", False) for v in report.values()), "/", len(report))


if __name__ == "__main__":
    main()
