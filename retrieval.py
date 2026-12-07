"""Hybrid sparse-dense evidence retrieval with reciprocal rank fusion (RRF)."""
from __future__ import annotations
import hashlib
import os, re, math
import numpy as np
from .common import P, FAKE, log, MODELS, jl_read

_TOK = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or but is are was were be been with by at from as that this it its "
           "his her their they he she we you i not no has have had will would can could said says say also into "
           "about after before over under than then there which who what when where how why".split())


def toks(s: str) -> list[str]:
    return [t for t in _TOK.findall(s.lower()) if t not in STOP]


class SimpleBM25:
    """Okapi BM25 (k1=1.5, b=0.75) - fallback with the same interface as rank_bm25.BM25Okapi."""

    def __init__(self, docs, k1=1.5, b=0.75):
        import collections
        self.k1, self.b = k1, b
        self.tf = [collections.Counter(d) for d in docs]
        self.dl = np.array([len(d) for d in docs], dtype="float64")
        self.avg = self.dl.mean() if len(docs) else 1.0
        df = collections.Counter(t for d in self.tf for t in d)
        n = len(docs)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def get_scores(self, q):
        s = np.zeros(len(self.tf))
        for t in q:
            if t not in self.idf:
                continue
            f = np.array([d.get(t, 0) for d in self.tf], dtype="float64")
            s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl / self.avg))
        return s


class HybridRetriever:
    """score_RRF(p | x) = sum_r 1 / (k0 + rank_r(p | x)),  r in {BM25, dense}."""

    def __init__(self, corpus: list[dict] | None = None, dense_key: str = "dense", k0: int = 60, device: str = "cuda"):
        self.corpus = corpus if corpus is not None else jl_read(os.path.join(P["bench"], "corpus.jsonl"))
        self.pid2i = {p["pid"]: i for i, p in enumerate(self.corpus)}
        self.k0 = k0
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            BM25Okapi = SimpleBM25
        self.bm25 = BM25Okapi([toks(p["title"] + " " + p["text"]) for p in self.corpus])
        self.dense_key = dense_key
        if FAKE:
            self.enc = None
            rng = np.random.default_rng(0)
            self.E = rng.normal(size=(len(self.corpus), 16)).astype("float32")
            self.E /= np.linalg.norm(self.E, axis=1, keepdims=True)
            return
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer(MODELS[dense_key], device=device)
        h = hashlib.sha1("\n".join(p["pid"] + "\t" + p["text"] for p in self.corpus).encode("utf-8")).hexdigest()[:12]
        cache = os.path.join(P["index"], f"dense_{dense_key}_{len(self.corpus)}_{h}.npy")
        if os.path.exists(cache):
            self.E = np.load(cache)
        else:
            self.E = self.enc.encode([p["title"] + ". " + p["text"] for p in self.corpus], batch_size=64,
                                     normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype("float32")
            np.save(cache, self.E)
        log("retriever ready", self.E.shape)

    def encode_query(self, qs: list[str]) -> np.ndarray:
        if FAKE:
            rng = np.random.default_rng(abs(hash(qs[0])) % 1000)
            q = rng.normal(size=(len(qs), 16)).astype("float32")
            return q / np.linalg.norm(q, axis=1, keepdims=True)
        inst = "Represent this sentence for searching relevant passages: "
        return self.enc.encode([inst + q for q in qs], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    def encode_text(self, xs: list[str]) -> np.ndarray:
        if FAKE:
            out = []
            for x in xs:
                rng = np.random.default_rng(abs(hash(x)) % (2 ** 31))
                v = rng.normal(size=16).astype("float32"); out.append(v / np.linalg.norm(v))
            return np.stack(out) if out else np.zeros((0, 16), "float32")
        return self.enc.encode(xs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=64)

    def retrieve(self, query: str, k: int = 6, exclude: set | None = None, extra: list[dict] | None = None,
                 depth: int = 100) -> list[dict]:
        exclude = exclude or set()
        bm = np.asarray(self.bm25.get_scores(toks(query)))
        de = self.E @ self.encode_query([query])[0]
        rb = np.argsort(-bm)[:depth]
        rd = np.argsort(-de)[:depth]
        fused = {}
        for r, i in enumerate(rb):
            fused[i] = fused.get(i, 0.0) + 1.0 / (self.k0 + r + 1)
        for r, i in enumerate(rd):
            fused[i] = fused.get(i, 0.0) + 1.0 / (self.k0 + r + 1)
        cands = [(s, i) for i, s in fused.items() if self.corpus[i]["pid"] not in exclude]
        cands.sort(key=lambda x: -x[0])
        hits = [dict(self.corpus[i], score=float(s), bm25_rank=int(np.where(rb == i)[0][0]) + 1 if i in set(rb) else None,
                     dense=float(de[i])) for s, i in cands[:k]]
        if extra:
            # conflicting copies are ranked immediately after their source passage (index containing both)
            out = []
            src = {e["pid"].replace("_conflict", ""): e for e in extra}
            for h in hits:
                out.append(h)
                if h["pid"] in src:
                    out.append(dict(src[h["pid"]], score=h["score"] - 1e-6, injected=True))
            hits = out[:k]
        return hits
