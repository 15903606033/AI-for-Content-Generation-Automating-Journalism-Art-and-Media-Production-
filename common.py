"""Shared utilities: paths, configuration, I/O, text processing, timing and GPU bookkeeping."""
from __future__ import annotations
import os, re, json, time, random, hashlib, contextlib, gc
from typing import Any, Iterable

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # Xet throughput collapsed on this connection
# large checkpoints are fetched with unigen.fastdl (parallel range requests with timeouts and SHA-256 checks)
ROOT = os.environ.get("UNIGEN_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = {
    "data": os.path.join(ROOT, "data"),
    "raw": os.path.join(ROOT, "data", "raw"),
    "bench": os.path.join(ROOT, "data", "benchmark"),
    "index": os.path.join(ROOT, "data", "index"),
    "out": os.path.join(ROOT, "outputs"),
    "res": os.path.join(ROOT, "results"),
    "fig": os.path.join(ROOT, "figures"),
    "cfg": os.path.join(ROOT, "configs"),
    "logs": os.path.join(ROOT, "logs"),
}
for _d in P.values():
    os.makedirs(_d, exist_ok=True)

FAKE = os.environ.get("UNIGEN_FAKE", "0") == "1"   # offline logic test with stub models

# --------------------------------------------------------------------------- models
MODELS = {
    # generators
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "phi3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "granite3.3-2b": "ibm-granite/granite-3.3-2b-instruct",
    "sd-turbo": "stabilityai/sd-turbo",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
    "sd1.5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "tts": "facebook/mms-tts-eng",
    # in-loop components (used by the framework)
    "dense": "BAAI/bge-base-en-v1.5",
    "nli": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "clip_loop": "openai/clip-vit-base-patch16",
    # independent evaluators (never used inside the framework)
    "minicheck": "lytang/MiniCheck-RoBERTa-Large",
    "nli_eval": "cross-encoder/nli-distilroberta-base",
    "siglip": "google/siglip-base-patch16-224",
    "blip_itm": "Salesforce/blip-itm-base-coco",
    "clip_eval": "openai/clip-vit-large-patch14",
    "asr": "openai/whisper-base",
    "bertscore": "roberta-large",
    "st_eval": "sentence-transformers/all-mpnet-base-v2",
    "ner": "dslim/bert-base-NER",
}

HUB_IDS = dict(MODELS)   # original Hugging Face repository ids


def local_model_dir(repo: str) -> str:
    return os.path.join(ROOT, "models", repo.replace("/", "__"))


# use a complete local copy (downloaded by unigen.fastdl) when present
for _k, _r in HUB_IDS.items():
    if os.path.exists(os.path.join(local_model_dir(_r), "COMPLETE")):
        MODELS[_k] = local_model_dir(_r)

# --------------------------------------------------------------------------- io
def jdump(obj: Any, path: str, indent: int | None = 1):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, default=_default)
    os.replace(tmp, path)


def _default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


def jload(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jl_write(rows: Iterable[dict], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=_default) + "\n")
    os.replace(tmp, path)


def jl_read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def seed_all(s: int):
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    except Exception:
        pass


def stable_hash(s: str, n: int = 10) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]

# --------------------------------------------------------------------------- text
_ABBR = r"(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|U\.S|U\.K|No|Inc|Ltd|Co|Corp|Gov|Gen|Sen|Rep|Rev|Fig|approx|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter robust to common abbreviations and decimals."""
    if not text:
        return []
    t = re.sub(r"\s+", " ", text.strip())
    # protect abbreviations
    prot = re.sub(r"\b(" + _ABBR + r")\.", lambda m: m.group(1) + "<DOT>", t)
    prot = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", prot)
    prot = re.sub(r"\b([A-Z])\.(?=[A-Z]\.)", r"\1<DOT>", prot)
    parts = re.split(r"(?:(?<=[.!?][\"'”’)])|(?<=[.!?]))\s+(?=[\"'“‘(]?[A-Z0-9£$€])", prot)
    out = []
    for p in parts:
        p = p.replace("<DOT>", ".").strip()
        if p:
            out.append(p)
    return out


CITE_RE = re.compile(r"\s*\[(?:E|e)\s*\d+(?:\s*[,;]\s*(?:E|e)?\s*\d+)*\]")


def strip_cites(s: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", CITE_RE.sub("", s)).strip()


def cited_ids(s: str) -> list[int]:
    ids = []
    for m in CITE_RE.finditer(s):
        ids += [int(x) for x in re.findall(r"\d+", m.group(0))]
    return sorted(set(ids))


_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40,
              "fifty": 50, "hundred": 100, "thousand": 1000, "million": 1e6, "billion": 1e9, "dozen": 12,
              "half": 0.5}
NUM_RE = re.compile(r"(?<![A-Za-z])[£$€]?\d[\d,]*(?:\.\d+)?\s?(?:%|per cent|percent|bn|m|k|million|billion|trillion)?", re.I)


def extract_numbers(s: str) -> list[str]:
    """Return normalised numeric mentions (digits only; years and quantities)."""
    out = []
    for m in NUM_RE.finditer(s):
        tok = m.group(0).strip()
        core = re.sub(r"[£$€,\s]", "", tok).lower()
        core = core.replace("percent", "%").replace("percent", "%").replace("per cent", "%")
        num = re.match(r"\d+(?:\.\d+)?", core)
        if not num:
            continue
        out.append(num.group(0).rstrip("0").rstrip(".") if "." in num.group(0) else num.group(0))
    return out


def numbers_in(text: str) -> set[str]:
    return set(extract_numbers(text))


def word_count(s: str) -> int:
    return len(re.findall(r"\b\w+\b", s or ""))


def truncate_words(s: str, n: int) -> str:
    w = s.split()
    return " ".join(w[:n])


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()

# --------------------------------------------------------------------------- timing / gpu
class Timer:
    def __init__(self):
        self.t = {}

    @contextlib.contextmanager
    def __call__(self, key: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[key] = self.t.get(key, 0.0) + time.perf_counter() - t0


def gpu_reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def gpu_peak_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1e9, 3)
    except Exception:
        pass
    return 0.0


def free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def device():
    if FAKE:
        return "cpu"
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def batched(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
