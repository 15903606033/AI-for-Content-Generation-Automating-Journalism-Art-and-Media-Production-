"""Environment smoke test for the UniGen-Media project (writes only inside the project folder)."""
import os, sys, platform, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
info = {"python": sys.version, "platform": platform.platform(), "root": ROOT}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    info["cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["vram_gb"] = round(p.total_memory / 1e9, 2)
        info["capability"] = f"{p.major}.{p.minor}"
        info["bf16"] = torch.cuda.is_bf16_supported()
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20):
            b = a @ a
        torch.cuda.synchronize()
        info["fp16_matmul_tflops"] = round(20 * 2 * 4096 ** 3 / (time.time() - t) / 1e12, 2)
except Exception as e:
    info["torch_error"] = repr(e)
for mod in ["transformers", "diffusers", "sentence_transformers", "accelerate", "datasets", "faiss",
            "rank_bm25", "statsmodels", "bert_score", "rouge_score", "jiwer", "soundfile", "imageio_ffmpeg"]:
    try:
        m = __import__(mod)
        info[mod] = getattr(m, "__version__", "ok")
    except Exception as e:
        info[mod] = "MISSING: " + repr(e)
try:
    import imageio_ffmpeg
    info["ffmpeg_exe"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception as e:
    info["ffmpeg_exe"] = repr(e)
try:
    import urllib.request
    info["hf_reachable"] = urllib.request.urlopen("https://huggingface.co", timeout=20).status
except Exception as e:
    info["hf_reachable"] = repr(e)
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
with open(os.path.join(ROOT, "logs", "smoke_env.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))
