"""
Independent evaluation.  None of the evaluators below is used inside the generation framework:
  factual support      MiniCheck-RoBERTa-Large (Tang et al., 2024)            [framework uses DeBERTa-v3 NLI]
  contradiction        cross-encoder NLI DistilRoBERTa (SNLI+MNLI)               [framework uses DeBERTa-v3 NLI]
  entities             BERT-base-NER                                            [framework uses a capitalisation rule]
  image-text           SigLIP-base, BLIP-ITM-base, CLIP ViT-L/14 (+LAION aesthetic head)  [framework uses CLIP ViT-B/16]
  narration            Whisper-base ASR (WER), all-mpnet-base-v2 semantic similarity
Evidence for factual evaluation E_eval = retrieved passages  U  full gold source article.
"""
from __future__ import annotations
import os, re, glob, argparse, collections, time, math
import numpy as np
import pandas as pd
from .common import (P, FAKE, MODELS, ROOT, log, jload, jdump, jl_read, split_sentences, strip_cites, cited_ids,
                     numbers_in, word_count, free_gpu, norm_text, batched)
from .verify import claims_of
from .pipeline import units
from .retrieval import toks


def chunk_words(text: str, n: int = 300) -> list[str]:
    sents = split_sentences(text)
    out, cur = [], []
    for s in sents:
        if cur and word_count(" ".join(cur + [s])) > n:
            out.append(" ".join(cur)); cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out or [text]


# ============================================================================== evaluators
class MiniCheck:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODELS["minicheck"])
        self.model = AutoModelForSequenceClassification.from_pretrained(MODELS["minicheck"], torch_dtype=torch.float16).to("cuda").eval()

    def support(self, pairs: list[tuple[str, str]], bs: int = 32) -> np.ndarray:
        """P(supported | doc_chunk, claim) - doc first, claim second, joined by the EOS token (as in MiniCheck)."""
        if FAKE:
            return np.array([0.9 if set(re.findall(r"\d+", c)) <= set(re.findall(r"\d+", d)) else 0.1 for d, c in pairs])
        torch = self.torch
        out = []
        texts = [self.tok.eos_token.join([d, c]) for d, c in pairs]
        order = np.argsort([-len(t) for t in texts])
        res = np.zeros(len(texts))
        for idx in batched(list(order), bs):
            enc = self.tok([texts[i] for i in idx], max_length=512, truncation=True, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                p = torch.softmax(self.model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
            res[idx] = p
        return res


class NLIEval:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODELS["nli_eval"])
        self.model = AutoModelForSequenceClassification.from_pretrained(MODELS["nli_eval"], torch_dtype=torch.float16).to("cuda").eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        # cross-encoder NLI checkpoints use the order (contradiction, entailment, neutral)
        self.ic, self.ie = lab.get("contradiction", 0), lab.get("entailment", 1)

    def contra(self, pairs, bs=32):
        if FAKE:
            return np.array([0.6 if set(re.findall(r"\d+", h)) - set(re.findall(r"\d+", p)) else 0.05 for p, h in pairs])
        torch = self.torch
        res = np.zeros(len(pairs))
        order = np.argsort([-len(p) - len(h) for p, h in pairs])
        for idx in batched(list(order), bs):
            enc = self.tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                pr = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.ic].cpu().numpy()
            res[idx] = pr
        return res


class NER:
    def __init__(self):
        if FAKE:
            return
        from transformers import pipeline
        self.p = pipeline("ner", model=MODELS["ner"], aggregation_strategy="simple", device=0)

    def ents(self, texts):
        if FAKE:
            return [[m for m in re.findall(r"\b[A-Z][a-z]{3,}\b", t)] for t in texts]
        out = []
        if not texts:   # e.g. every brief of a run abstained
            return out
        for r in self.p(texts, batch_size=16):
            out.append([e["word"].strip() for e in r if e["score"] >= 0.6 and len(e["word"].strip()) > 1])
        return out


class SigLIP:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.model = AutoModel.from_pretrained(MODELS["siglip"], torch_dtype=torch.float16).to("cuda").eval()
        self.proc = AutoProcessor.from_pretrained(MODELS["siglip"])

    def img(self, ims):
        if FAKE:
            return np.stack([np.asarray(i.resize((4, 4))).astype("float32").reshape(-1)[:16] / 255 + 0.01 for i in ims])
        torch = self.torch
        out = []
        for b in batched(ims, 16):
            x = self.proc(images=b, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            with torch.inference_mode():
                e = self.model.get_image_features(pixel_values=x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def txt(self, ts):
        if FAKE:
            return np.stack([np.random.default_rng(abs(hash(t)) % 2 ** 31).random(16).astype("float32") for t in ts])
        torch = self.torch
        out = []
        for b in batched(ts, 32):
            x = self.proc(text=b, return_tensors="pt", padding="max_length", truncation=True, max_length=64).to("cuda")
            with torch.inference_mode():
                e = self.model.get_text_features(**x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)


class BLIPITM:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import BlipForImageTextRetrieval, BlipProcessor
        self.torch = torch
        self.model = BlipForImageTextRetrieval.from_pretrained(MODELS["blip_itm"], torch_dtype=torch.float16).to("cuda").eval()
        self.proc = BlipProcessor.from_pretrained(MODELS["blip_itm"])

    def itm(self, ims, ts):
        if FAKE:
            return np.full(len(ims), 0.5)
        torch = self.torch
        out = []
        for i in range(0, len(ims), 16):
            x = self.proc(images=ims[i:i + 16], text=ts[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
            x["pixel_values"] = x["pixel_values"].half()
            with torch.inference_mode():
                lo = self.model(**x, use_itm_head=True).itm_score.float()
            out.append(torch.softmax(lo, -1)[:, 1].cpu().numpy())
        return np.concatenate(out)


class CLIPL:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(MODELS["clip_eval"], torch_dtype=torch.float16).to("cuda").eval()
        self.proc = CLIPProcessor.from_pretrained(MODELS["clip_eval"])
        self.head = None
        hp = os.path.join(ROOT, "cache", "aesthetic", "sac+logos+ava1-l14-linearMSE.pth")
        if os.path.exists(hp):
            sd = torch.load(hp, map_location="cuda")
            # LAION improved-aesthetic-predictor MLP: 768-1024-128-64-16-1 (dropouts between)
            import torch.nn as nn
            m = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                              nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
            sd = {k.replace("layers.", ""): v for k, v in sd.items()}
            m.load_state_dict(sd)
            self.head = m.to("cuda").eval()

    def img(self, ims):
        if FAKE:
            return np.stack([np.asarray(i.resize((4, 4))).astype("float32").reshape(-1)[:16] / 255 + 0.01 for i in ims])
        torch = self.torch
        out = []
        for b in batched(ims, 32):
            x = self.proc(images=b, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            with torch.inference_mode():
                e = self.model.get_image_features(pixel_values=x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def txt(self, ts):
        if FAKE:
            return np.stack([np.random.default_rng(abs(hash(t)) % 2 ** 31).random(16).astype("float32") for t in ts])
        torch = self.torch
        out = []
        for b in batched(ts, 64):
            x = self.proc(text=b, return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
            with torch.inference_mode():
                e = self.model.get_text_features(**x).float()
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)

    def aesthetic(self, emb):
        if FAKE or self.head is None:
            return np.full(len(emb), np.nan)
        torch = self.torch
        with torch.inference_mode():
            return self.head(torch.tensor(emb, device="cuda", dtype=torch.float32)).squeeze(-1).cpu().numpy()


class ASR:
    def __init__(self):
        if FAKE:
            return
        import torch
        from transformers import pipeline
        self.p = pipeline("automatic-speech-recognition", model=MODELS["asr"], torch_dtype=torch.float16, device=0)

    def transcribe(self, paths):
        if FAKE:
            return ["the council said schools will close" for _ in paths]
        import wave
        arrs = []
        for p in paths:
            with wave.open(p, "rb") as w:
                x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32767
                arrs.append({"raw": x, "sampling_rate": w.getframerate()})
        gk = {"language": "en", "task": "transcribe"}
        short = [i for i, a in enumerate(arrs) if len(a["raw"]) <= 29.5 * a["sampling_rate"]]
        long_ = [i for i in range(len(arrs)) if i not in set(short)]
        out = [""] * len(arrs)
        if short:   # clips under 30 s are batched
            for i, r in zip(short, self.p([arrs[i] for i in short], batch_size=8, generate_kwargs=gk)):
                out[i] = r["text"].strip()
        for i in long_:   # longer clips are transcribed one at a time in 30-s chunks
            out[i] = self.p(dict(arrs[i]), chunk_length_s=30, generate_kwargs=gk)["text"].strip()
        return out


class STEnc:
    def __init__(self):
        if FAKE:
            return
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(MODELS["st_eval"], device="cuda")

    def enc(self, ts):
        if FAKE:
            return np.stack([np.random.default_rng(abs(hash(t)) % 2 ** 31).random(16).astype("float32") for t in ts])
        return self.m.encode(ts, normalize_embeddings=True, convert_to_numpy=True, batch_size=32, show_progress_bar=False)


def wer(ref: str, hyp: str) -> float:
    try:
        import jiwer
        return float(jiwer.wer(norm_text(ref), norm_text(hyp)))
    except Exception:
        r, h = norm_text(ref).split(), norm_text(hyp).split()
        d = np.arange(len(h) + 1)
        for i in range(1, len(r) + 1):
            prev, d[0] = d.copy(), i
            for j in range(1, len(h) + 1):
                d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        return d[len(h)] / max(1, len(r))


def pct_null(pos: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Calibrate matched similarities against the mismatched (off-diagonal) null of the same evaluator:
    share of mismatched pairs in the evaluated set that score below the matched pair."""
    n = M.shape[0]
    off = M[~np.eye(n, dtype=bool)]
    off = np.sort(off)
    return np.searchsorted(off, pos, side="right") / max(1, len(off))


# ============================================================================== main evaluation
def load_items(run: str, cfg: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(P["out"], run, cfg, "items", "*.json")))
    mp = os.path.join(P["out"], run, "run_meta.json")
    if os.path.exists(mp) and jload(mp).get("bids"):
        keep = set(jload(mp)["bids"])
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in keep]
    return [jload(f) for f in files]


def main():
    from .llm import install_plain_causal_mask
    install_plain_causal_mask()   # same vmap-free causal mask as in generation (Whisper decoder)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--configs", default="")
    ap.add_argument("--skip_media", action="store_true")
    ap.add_argument("--kvers", action="store_true", help="also evaluate C4 text after each refinement iteration")
    a = ap.parse_args()
    run_dir = os.path.join(P["out"], a.run)
    cfgs = a.configs.split(",") if a.configs else sorted(d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d)) and not d.startswith("_"))
    arts = {r["aid"]: r for r in jl_read(os.path.join(P["bench"], "articles.jsonl"))}
    briefs = {b["bid"]: b for b in jl_read(os.path.join(P["bench"], "briefs.jsonl"))}
    corpus = {p["pid"]: p for p in jl_read(os.path.join(P["bench"], "corpus.jsonl"))}
    I = {c: load_items(a.run, c) for c in cfgs}
    out_dir = os.path.join(P["res"], a.run)
    os.makedirs(out_dir, exist_ok=True)
    rows = {c: {it["bid"]: {"bid": it["bid"], "cat": it["cat"], "cfg": c} for it in I[c]} for c in cfgs}
    claim_rows = []
    t_eval = {}

    def eval_docs(it):
        gold = arts[briefs[it["bid"]]["aid"]]["content"]
        ev = [e["text"] for e in it["ev"] if e["pid"] != "brief"]
        if it["cfg"] == "A_noret":   # judged against the same evidence pool as all other configurations
            ev = [corpus[p]["text"] for p in it.get("eval_pids", [])] or ev
        return chunk_words(" ".join(ev), 300) + chunk_words(gold, 300), ev, gold

    # A_noret had no retrieval; evaluate it against the evidence retrieved for C4 for the same brief
    if "A_noret" in I:
        ref = "C4" if "C4" in I else next(c for c in cfgs if c != "A_noret")
        refev = {it["bid"]: [e["pid"] for e in it["ev"]] for it in I[ref]}
        for it in I["A_noret"]:
            it["eval_pids"] = refev.get(it["bid"], [])

    # -------------------------------------------------------------- 1. MiniCheck
    t0 = time.time()
    mc = MiniCheck()
    texts_to_check = []   # (cfg, bid, kind, unit, claim_text, docs)
    for c in cfgs:
        for it in I[c]:
            docs, ev, gold = eval_docs(it)
            pk = it["pkg"]
            for u in units(pk):
                texts_to_check.append((c, it["bid"], "text", u, u["text"], docs))
            for k, sc in enumerate(it.get("scenes", [])):
                for s in split_sentences(sc.get("narration", "")):
                    if word_count(s) >= 4:
                        texts_to_check.append((c, it["bid"], "narr_fact", {"part": f"scene{k}"}, s, docs))
                        texts_to_check.append((c, it["bid"], "narr_cons", {"part": f"scene{k}"}, s, chunk_words(strip_cites(pk["article"]), 300)))
            lead = briefs[it["bid"]]["gold_lead"]
            for s in split_sentences(lead)[:5]:
                texts_to_check.append((c, it["bid"], "coverage", {"part": "gold_lead"}, s, chunk_words(strip_cites(pk["article"]), 300)))
            for u in units(pk):
                if u["part"] == "article" and cited_ids(u["text"]):
                    cit = [ev[i - 1] for i in cited_ids(u["text"]) if 0 < i <= len(ev)]
                    if cit:
                        texts_to_check.append((c, it["bid"], "citation", u, u["text"], [" ".join(cit)]))
            if a.kvers and it.get("pkg_by_k") and c == "C4":
                for kk, v in enumerate(it["pkg_by_k"]):
                    for u in units(v["pkg"]):
                        texts_to_check.append((c, it["bid"], f"kver{kk}", u, u["text"], docs))
    pairs, owner = [], []
    for n, (c, bid, kind, u, claim, docs) in enumerate(texts_to_check):
        cl = strip_cites(claim)
        for d in docs:
            pairs.append((d, cl)); owner.append(n)
    log("MiniCheck pairs", len(pairs))
    pr = mc.support(pairs)
    best = np.zeros(len(texts_to_check))
    np.maximum.at(best, np.array(owner, dtype=int), pr) if pairs else None
    free_gpu(mc)
    t_eval["minicheck_s"] = time.time() - t0

    # -------------------------------------------------------------- 2. contradiction (BART-MNLI) for unsupported text claims
    t0 = time.time()
    ne = NLIEval()
    cpairs, cown = [], []
    for n, (c, bid, kind, u, claim, docs) in enumerate(texts_to_check):
        if kind in ("text", "narr_fact") and best[n] < 0.5:
            it_ev = docs
            ct = toks(strip_cites(claim))
            rk = sorted(it_ev, key=lambda d: -len([t for t in ct if t in set(toks(d))]))[:3]
            for d in rk:
                cpairs.append((d, strip_cites(claim))); cown.append(n)
    cp = ne.contra(cpairs) if cpairs else np.zeros(0)
    cmax = np.zeros(len(texts_to_check))
    if len(cp):
        np.maximum.at(cmax, np.array(cown), cp)
    free_gpu(ne)
    t_eval["contra_s"] = time.time() - t0

    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for n, (c, bid, kind, u, claim, docs) in enumerate(texts_to_check):
        sup = best[n] >= 0.5
        lab = "supported" if sup else ("contradicted" if cmax[n] >= 0.5 else "unsupported")
        agg[(c, bid)][kind].append((sup, lab, u.get("part")))
        if kind in ("text", "narr_fact", "kver0", "kver1", "kver2", "kver3"):
            claim_rows.append({"cfg": c, "bid": bid, "kind": kind, "part": u.get("part"), "claim": strip_cites(claim)[:400],
                               "p_support": round(float(best[n]), 4), "p_contra": round(float(cmax[n]), 4), "label": lab})
    for c in cfgs:
        for it in I[c]:
            r = rows[c][it["bid"]]
            A = agg[(c, it["bid"])]
            txt = A["text"]
            r["n_claims"] = len(txt)
            r["support_rate"] = np.mean([s for s, _, _ in txt]) if txt else np.nan
            r["unsupported_rate"] = np.mean([l == "unsupported" for _, l, _ in txt]) if txt else np.nan
            r["contradiction_rate"] = np.mean([l == "contradicted" for _, l, _ in txt]) if txt else np.nan
            r["n_unsupported"] = int(sum(not s for s, _, _ in txt))
            art = [x for x in txt if x[2] == "article"]
            r["article_support_rate"] = np.mean([s for s, _, _ in art]) if art else np.nan
            hd = [x for x in txt if x[2] == "headline"]
            r["headline_supported"] = float(hd[0][0]) if hd else np.nan
            sm = [x for x in txt if x[2] == "summary"]
            r["summary_support_rate"] = np.mean([s for s, _, _ in sm]) if sm else np.nan
            r["coverage_gold_lead"] = np.mean([s for s, _, _ in A["coverage"]]) if A["coverage"] else np.nan
            r["citation_precision"] = np.mean([s for s, _, _ in A["citation"]]) if A["citation"] else np.nan
            arts_u = [u for u in units(it["pkg"]) if u["part"] == "article"]
            r["citation_coverage"] = np.mean([bool(cited_ids(u["text"])) for u in arts_u]) if arts_u else np.nan
            r["narr_fact_rate"] = np.mean([s for s, _, _ in A["narr_fact"]]) if A["narr_fact"] else np.nan
            r["narr_consistency_rate"] = np.mean([s for s, _, _ in A["narr_cons"]]) if A["narr_cons"] else np.nan
            for kk in range(4):
                kv = A.get(f"kver{kk}")
                if kv:
                    r[f"kver{kk}_support_rate"] = np.mean([s for s, _, _ in kv])
                    r[f"kver{kk}_n_claims"] = len(kv)
            # rule-based checks
            docs, ev, gold = eval_docs(it)
            evt = " ".join(ev) + " " + gold
            nums = numbers_in(strip_cites(it["pkg"]["article"] + " " + it["pkg"]["summary"] + " " + it["pkg"]["headline"]))
            r["n_numbers"] = len(nums)
            r["numeric_precision"] = np.mean([x in numbers_in(evt) for x in nums]) if nums else np.nan
            art_text = strip_cites(it["pkg"]["article"])
            r["article_words"] = word_count(art_text)
            r["abstain"] = float(bool(it.get("abstain")))
            r["removed_claims"] = len(it.get("removed_claims", []))
            r["plan_parse_ok"] = float(it.get("plan_parse_ok", np.nan)) if "plan_parse_ok" in it else np.nan
            r["format_ok"] = float(it["pkg"].get("format_ok", True))
            try:
                import textstat
                r["flesch"] = textstat.flesch_reading_ease(art_text) if art_text else np.nan
            except Exception:
                r["flesch"] = np.nan
            w = art_text.lower().split()
            tri = list(zip(w, w[1:], w[2:]))
            r["distinct3"] = len(set(tri)) / max(1, len(tri))
            gold_pids = {p for p in [e["pid"] for e in it["ev"]] if p.startswith(briefs[it["bid"]]["aid"] + "_p")}
            r["retrieval_gold_share"] = len(gold_pids) / max(1, len([e for e in it["ev"] if e["pid"] != "brief"])) if it["cfg"] != "A_noret" else np.nan
            r["retrieval_injected"] = sum(e.get("injected", False) for e in it["ev"])
            if it.get("ev") and any(e.get("injected") for e in it["ev"]):
                bad = set()
                for e in it["ev"]:
                    if e.get("injected"):
                        src = corpus.get(e["pid"].replace("_conflict", ""), {}).get("text", "")
                        bad |= numbers_in(e["text"]) - numbers_in(src)
                r["conflict_numbers_used"] = len(nums & bad)
                r["conflict_flagged"] = float(len((it.get("z") or {}).get("conflicts", [])) > 0)
            for k, v in it.get("cost", {}).items():
                r[f"cost_{k}"] = v
            co = it.get("cost", {})
            r["latency_s"] = sum(co.get(k, 0.0) for k in ("retr_s", "llm_s", "nli_s", "img_s", "tts_s", "compose_s"))
            r["text_iters"] = it.get("text_iters", 0)
            r["narr_repaired"] = it.get("narr_repaired", 0)

    # -------------------------------------------------------------- 3. NER entity precision
    t0 = time.time()
    ner = NER()
    keys, texts = [], []
    for c in cfgs:
        for it in I[c]:
            keys.append((c, it["bid"], "art")); texts.append(strip_cites(it["pkg"]["headline"] + ". " + it["pkg"]["article"])[:3000])
            keys.append((c, it["bid"], "nar")); texts.append(" ".join(s["narration"] for s in it.get("scenes", []))[:2000])
    ents = ner.ents(texts)
    E = {k: e for k, e in zip(keys, ents)}
    for c in cfgs:
        for it in I[c]:
            r = rows[c][it["bid"]]
            docs, ev, gold = eval_docs(it)
            evl = (" ".join(ev) + " " + gold).lower()
            ea = set(E[(c, it["bid"], "art")])
            en = set(E[(c, it["bid"], "nar")])
            ok = lambda e, txt: e.lower() in txt or all(w.lower() in txt for w in e.split() if len(w) > 2)
            r["n_entities"] = len(ea)
            r["entity_precision"] = np.mean([ok(e, evl) for e in ea]) if ea else np.nan
            arl = strip_cites(it["pkg"]["article"]).lower()
            r["narr_entity_consistency"] = np.mean([ok(e, arl) for e in en]) if en else np.nan
    free_gpu(ner)
    t_eval["ner_s"] = time.time() - t0

    # -------------------------------------------------------------- 4. reference-based headline metrics + semantic relevance
    t0 = time.time()
    try:
        from rouge_score import rouge_scorer
        rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    except Exception:
        rs = None
    hyp, ref, hk = [], [], []
    for c in cfgs:
        for it in I[c]:
            r = rows[c][it["bid"]]
            g = briefs[it["bid"]]["gold_title"]
            h = strip_cites(it["pkg"]["headline"])
            if rs:
                sc = rs.score(g, h)
                r["headline_rouge1"], r["headline_rouge2"], r["headline_rougeL"] = (sc[k].fmeasure for k in ("rouge1", "rouge2", "rougeL"))
            hyp.append(h); ref.append(g); hk.append((c, it["bid"]))
    if not FAKE:
        try:
            import bert_score
            from bert_score import score as bscore
            bp = os.path.join(os.path.dirname(bert_score.__file__), "rescale_baseline", "en", "roberta-large.tsv")
            _, _, F = bscore(hyp, ref, model_type=MODELS["bertscore"], num_layers=17, lang="en", rescale_with_baseline=True,
                             baseline_path=bp, batch_size=32, device="cuda")
            for (c, bid), f in zip(hk, F.tolist()):
                rows[c][bid]["headline_bertscore"] = f
        except Exception as e:
            log("bertscore failed", repr(e))
    st = STEnc()
    for c in cfgs:
        its = I[c]
        A = st.enc([strip_cites(it["pkg"]["article"]) or "." for it in its])
        G = st.enc([arts[briefs[it["bid"]]["aid"]]["content"][:4000] for it in its])
        N = st.enc([" ".join(s["narration"] for s in it.get("scenes", [])) or "." for it in its])
        for i, it in enumerate(its):
            r = rows[c][it["bid"]]
            r["semantic_relevance"] = float(A[i] @ G[i])
            r["narr_article_sim"] = float(N[i] @ A[i])
        M = N @ A.T
        cal = pct_null(np.diag(M), M) if len(its) > 1 else np.full(len(its), np.nan)
        rk = (M >= np.diag(M)[:, None]).sum(1)
        for i, it in enumerate(its):
            rows[c][it["bid"]]["narr_article_cal"] = float(cal[i])
            rows[c][it["bid"]]["narr_article_r1"] = float(rk[i] == 1)
    free_gpu(st)
    t_eval["text_misc_s"] = time.time() - t0

    has_media = all(it.get("hero") for c in cfgs for it in I[c])
    if not a.skip_media and has_media:
        from PIL import Image
        # ---------------------------------------------------------- 5. SigLIP image metrics
        t0 = time.time()
        sg = SigLIP()
        style_p = sg.txt(["an illustration", "a digital painting", "a drawing", "a photograph", "a realistic photo"])
        for c in cfgs:
            its = I[c]
            ns = len(its[0]["hero"]) if its else 0
            Gt = sg.txt([(briefs[it["bid"]]["gold_title"] + ". " + briefs[it["bid"]]["gold_description"]) for it in its])
            Ht = sg.txt([(strip_cites(it["pkg"]["headline"]) + ". " + strip_cites(it["pkg"]["summary"])) for it in its])
            per = collections.defaultdict(list)
            for g in range(ns):
                Ie = sg.img([Image.open(it["hero"][g]["selected_path"]).convert("RGB") for it in its])
                Mg = Ie @ Gt.T
                Mh = Ie @ Ht.T
                rk = (Mg >= np.diag(Mg)[:, None]).sum(1)
                calg, calh = pct_null(np.diag(Mg), Mg), pct_null(np.diag(Mh), Mh)
                lp = 100 * Ie @ style_p.T
                lp = np.exp(lp - lp.max(1, keepdims=True)); lp /= lp.sum(1, keepdims=True)
                for i, it in enumerate(its):
                    per[it["bid"]].append({"sig_gold": Mg[i, i], "sig_gen": Mh[i, i], "r1": float(rk[i] == 1), "r5": float(rk[i] <= 5),
                                           "mrr": 1.0 / rk[i], "sig_gold_cal": calg[i], "sig_gen_cal": calh[i], "illus": lp[i, :3].sum()})
            for it in its:
                r = rows[c][it["bid"]]
                for k in per[it["bid"]][0]:
                    r[f"img_{k}"] = float(np.mean([d[k] for d in per[it["bid"]]]))
            # scene <-> narration alignment
            acc, diag_cal = {}, {}
            Ns = [sg.txt([s["narration"] or "." for s in it["scenes"]]) for it in its]
            Ss = [sg.img([Image.open(s["selected_path"]).convert("RGB") for s in it["scenes"]]) for it in its]
            allN = np.concatenate(Ns)
            for i, it in enumerate(its):
                M = Ss[i] @ Ns[i].T
                r = rows[c][it["bid"]]
                r["scene_align_acc"] = float(np.mean(M.argmax(1) == np.arange(len(M))))
                own = np.diag(M)
                other = Ss[i] @ np.delete(allN, slice(3 * i, 3 * i + 3), axis=0).T
                r["scene_narr_cal"] = float(np.mean([(other[k] < own[k]).mean() for k in range(len(own))]))
                r["scene_narr_sim"] = float(own.mean())
        free_gpu(sg)
        t_eval["siglip_s"] = time.time() - t0
        # ---------------------------------------------------------- 6. BLIP-ITM
        t0 = time.time()
        bl = BLIPITM()
        for c in cfgs:
            its = I[c]
            ns = len(its[0]["hero"]) if its else 0
            vals = collections.defaultdict(list)
            for g in range(ns):
                ims = [Image.open(it["hero"][g]["selected_path"]).convert("RGB") for it in its]
                p = bl.itm(ims, [briefs[it["bid"]]["gold_description"] for it in its])
                for it, v in zip(its, p):
                    vals[it["bid"]].append(v)
            for it in its:
                rows[c][it["bid"]]["img_blip_itm"] = float(np.mean(vals[it["bid"]]))
        free_gpu(bl)
        t_eval["blip_s"] = time.time() - t0
        # ---------------------------------------------------------- 7. CLIP-L (CLIPScore, aesthetics, diversity)
        t0 = time.time()
        cl = CLIPL()
        for c in cfgs:
            its = I[c]
            ns = len(its[0]["hero"]) if its else 0
            T = cl.txt([briefs[it["bid"]]["gold_description"] for it in its])
            embs = []
            for g in range(ns):
                embs.append(cl.img([Image.open(it["hero"][g]["selected_path"]).convert("RGB") for it in its]))
            for i, it in enumerate(its):
                r = rows[c][it["bid"]]
                cs = [2.5 * max(float(embs[g][i] @ T[i]), 0) for g in range(ns)]
                r["img_clipscore"] = float(np.mean(cs))
                ae = cl.aesthetic(np.stack([embs[g][i] for g in range(ns)]))
                r["img_aesthetic"] = float(np.nanmean(ae)) if not np.all(np.isnan(ae)) else np.nan
                if ns > 1:
                    E_ = np.stack([embs[g][i] for g in range(ns)])
                    S_ = E_ @ E_.T
                    r["img_seed_diversity"] = float(1 - S_[~np.eye(ns, dtype=bool)].mean())
        free_gpu(cl)
        t_eval["clipl_s"] = time.time() - t0
        # ---------------------------------------------------------- 8. ASR intelligibility
        t0 = time.time()
        asr = ASR()
        for c in cfgs:
            paths, own = [], []
            for it in I[c]:
                for k, s in enumerate(it.get("scenes", [])):
                    if s.get("audio_path"):
                        paths.append(s["audio_path"]); own.append((it["bid"], k, s["narration"]))
            hyps = asr.transcribe(paths) if paths else []
            ww = collections.defaultdict(list)
            for (bid, k, refn), h in zip(own, hyps):
                ww[bid].append(wer(refn, h))
            for it in I[c]:
                rows[c][it["bid"]]["narr_wer"] = float(np.mean(ww[it["bid"]])) if ww[it["bid"]] else np.nan
                rows[c][it["bid"]]["narr_seconds"] = it.get("narration_wav_s", np.nan)
        free_gpu(asr)
        t_eval["asr_s"] = time.time() - t0
        # ---------------------------------------------------------- 9. multimodal consistency index (independent evaluators)
        for c in cfgs:
            for it in I[c]:
                r = rows[c][it["bid"]]
                comps = [r.get("img_sig_gen_cal"), r.get("narr_article_cal"), r.get("scene_narr_cal")]
                comps = [x for x in comps if x is not None and not (isinstance(x, float) and math.isnan(x))]
                r["MCI"] = float(np.mean(comps)) if comps else np.nan

    allrows = [r for c in cfgs for r in rows[c].values()]
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(out_dir, "items.csv"), index=False)
    pd.DataFrame(claim_rows).to_csv(os.path.join(out_dir, "claims.csv"), index=False)
    summ = df.groupby("cfg").mean(numeric_only=True).T
    summ.to_csv(os.path.join(out_dir, "summary_means.csv"))
    jdump({"eval_seconds": t_eval, "n_items": len(df), "configs": cfgs}, os.path.join(out_dir, "eval_meta.json"))
    log("EVAL DONE", a.run, df.shape)
    with pd.option_context("display.max_rows", 200, "display.width", 250):
        print(summ.round(4))


if __name__ == "__main__":
    main()
