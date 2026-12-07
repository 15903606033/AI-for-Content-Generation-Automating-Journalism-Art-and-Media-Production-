"""
UniGen-Media pipeline: baseline configurations (C1-C3, C3SR), the proposed verification-guided framework (C4)
and its architecture-level ablations.  Work is executed stage-wise over all briefs so that only one large
model resides on the 8 GB GPU at a time; every intermediate artefact, verdict, cost and timing is persisted.

Configurations
  C1   Independent generation        - text, illustration and narration each generated from the request x (and D)
  C2   Sequential generation         - text from (x, D); illustration prompt and narration derived from the text
  C3   Shared semantic conditioning  - all components conditioned on a structured content plan z = f(x, D)
  C3SR C3 + self-refinement (LLM self-review of text) + best-of-N image selection by raw CLIP (compute-matched)
  C4   UniGen-Media (proposed)       - verified plan z*, claim-level verification + targeted repair, calibrated
                                       cross-modal verification, verification-guided image/narration refinement
Ablations of C4: A_noret, A_noshared, A_nofact, A_noxmodal, A_norefine, A_nocal
"""
from __future__ import annotations
import os, re, copy, time, argparse, random
import numpy as np
from .common import (P, FAKE, log, jdump, jload, jl_read, jl_write, Timer, free_gpu, gpu_reset_peak, gpu_peak_gb,
                     split_sentences, strip_cites, word_count, stable_hash, seed_all)
from . import prompts as PR
from .llm import ChatLLM, parse_json_obj, parse_sections
from .verify import claims_of, NLIVerifier, entity_mentions
from .vision import STYLE_SUFFIX

MAIN = ["C1", "C2", "C3", "C3SR", "C4"]
ABL = ["A_noret", "A_noshared", "A_nofact", "A_noxmodal", "A_norefine", "A_nocal"]
PLAN_RAW = {"C3", "C3SR", "A_nofact"}
PLAN_VER = {"C4", "A_noxmodal", "A_norefine", "A_nocal"}
TEXT_REFINE = {"C4", "A_noret", "A_noshared", "A_noxmodal", "A_nocal"}   # verification-guided text repair
NARR_VERIFY = {"C4", "A_noret", "A_noshared", "A_nofact", "A_nocal", "A_norefine"}
IMG_SINGLE = {"C1", "C2", "C3", "A_noxmodal"}
IMG_REPAIR = {"C4", "A_noret", "A_nofact"}
TEXT_VERIFY = {"C4", "A_noret", "A_noshared", "A_noxmodal", "A_nocal", "A_norefine"}   # pay for claim verification

W_TEXT = {"f": 1.0, "s": 0.5, "q": 0.2, "c": 0.05}
W_IMG = {"s": 1.0, "q": 0.3, "c": 0.05}


# =============================================================================================== helpers
def pkg_text(pkg: dict) -> str:
    return f"HEADLINE: {pkg['headline']}\nSUMMARY: {pkg['summary']}\nARTICLE:\n{pkg['article']}"


def parse_pkg(txt: str) -> dict:
    s = parse_sections(txt, ["HEADLINE", "SUMMARY", "ARTICLE"])
    s = {k: re.sub(r"[ \t]+", " ", v) for k, v in s.items()}
    art = s["ARTICLE"].strip()
    if not art:   # model ignored the format: treat everything after the first line as article
        lines = [l for l in (txt or "").splitlines() if l.strip()]
        art = "\n".join(lines[1:]) if len(lines) > 1 else (txt or "")
    head = re.sub(r"^#+\s*", "", s["HEADLINE"].split("\n")[0]).strip().strip('"') or (split_sentences(strip_cites(art))[:1] or [""])[0][:90]
    summ = re.sub(r"\s+", " ", s["SUMMARY"]).strip() or " ".join(split_sentences(strip_cites(art))[:2])
    return {"headline": head, "summary": summ, "article": art, "format_ok": bool(s["HEADLINE"] and s["ARTICLE"])}


def units(pkg: dict) -> list[dict]:
    """Claim units of a package: headline, summary sentences, article sentences (with location)."""
    out = [{"part": "headline", "i": 0, "text": pkg["headline"]}] if word_count(pkg["headline"]) >= 3 else []
    out += [{"part": "summary", "i": i, "text": s} for i, s in enumerate(claims_of(pkg["summary"], 4))]
    out += [{"part": "article", "i": i, "text": s} for i, s in enumerate(claims_of(pkg["article"], 5))]
    return out


def replace_sentence(text: str, old: str, new: str | None) -> str:
    if old not in text:
        return text
    if new is None:
        t = text.replace(old, "", 1)
        return re.sub(r"[ \t]{2,}", " ", t).replace(" \n", "\n").strip()
    return text.replace(old, new, 1)


def normalize_plan(z: dict | None, x: str, ev: list[dict]) -> tuple[dict, bool]:
    ok = isinstance(z, dict) and isinstance(z.get("facts"), list) and len(z.get("facts")) > 0
    if not ok:   # deterministic fallback: lead sentences of the top passages
        sents = []
        for e in ev[:4]:
            sents += [(s, f"E{ev.index(e) + 1}") for s in split_sentences(e["text"])[:2]]
        z = {"topic": " ".join(x.split()[:8]), "angle": x, "entities": [],
             "facts": [{"id": f"F{i + 1}", "text": s, "evidence": [eid]} for i, (s, eid) in enumerate(sents[:8])],
             "visual": {"subject": " ".join(x.split()[:12]), "elements": [], "setting": "", "mood": ""},
             "scenes": []}
    z = copy.deepcopy(z)
    z["topic"] = str(z.get("topic", ""))[:120]
    z["angle"] = str(z.get("angle", ""))[:300]
    z["entities"] = [e for e in z.get("entities", []) if isinstance(e, dict) and e.get("name")][:8]
    facts = []
    for i, f in enumerate(z.get("facts", [])[:10]):
        if isinstance(f, str):
            f = {"text": f}
        if not isinstance(f, dict) or not str(f.get("text", "")).strip():
            continue
        evs = f.get("evidence", [])
        evs = [evs] if isinstance(evs, str) else evs
        facts.append({"id": f"F{len(facts) + 1}", "text": str(f["text"]).strip(), "evidence": [str(e) for e in evs][:3],
                      "orig_id": str(f.get("id", f"F{i + 1}"))})
    # remap scene focus ids to the renumbered facts
    idmap = {f["orig_id"]: f["id"] for f in facts}
    z["facts"] = facts
    v = z.get("visual", {}) if isinstance(z.get("visual"), dict) else {}
    els = v.get("elements", [])
    els = [els] if isinstance(els, str) else els
    z["visual"] = {"subject": str(v.get("subject", "")).strip() or z["topic"],
                   "elements": [str(e).strip() for e in els if str(e).strip()][:5],
                   "setting": str(v.get("setting", "")).strip(), "mood": str(v.get("mood", "")).strip()}
    scenes = []
    for s in (z.get("scenes") or [])[:3]:
        if not isinstance(s, dict):
            continue
        foc = s.get("focus", [])
        foc = [foc] if isinstance(foc, str) else foc
        scenes.append({"focus": [idmap.get(str(f), str(f)) for f in foc][:3], "visual": str(s.get("visual", "")).strip() or z["visual"]["subject"]})
    while len(scenes) < 3:   # pad: distribute facts over remaining scenes
        k = len(scenes)
        fids = [f["id"] for f in facts[k::3]][:2]
        scenes.append({"focus": fids, "visual": z["visual"]["subject"] + (", " + z["visual"]["elements"][k] if len(z["visual"]["elements"]) > k else "")})
    z["scenes"] = scenes
    return z, ok


def plan_image_prompt(z: dict, front: list[str] | None = None) -> str:
    v = z["visual"]
    els = list(v["elements"])
    if front:
        els = [e for e in front] + [e for e in els if e not in front]
        parts = [", ".join(front), v["subject"]] + [e for e in els if e not in front]
    else:
        parts = [v["subject"]] + els
    parts += [v["setting"], (v["mood"] + " mood") if v["mood"] else ""]
    return ", ".join(p for p in parts if p) + ", " + STYLE_SUFFIX


def parse_narration(txt: str, with_visual: bool) -> list[dict]:
    keys = []
    for i in (1, 2, 3):
        if with_visual:
            keys.append(f"SCENE {i} VISUAL")
        keys.append(f"SCENE {i} NARRATION")
    s = parse_sections(txt, keys)
    out = []
    for i in (1, 2, 3):
        nar = strip_cites(s.get(f"SCENE {i} NARRATION", "")).replace("\n", " ").strip()
        vis = s.get(f"SCENE {i} VISUAL", "").replace("\n", " ").strip() if with_visual else ""
        out.append({"narration": nar, "visual": vis})
    if not any(o["narration"] for o in out):   # unformatted reply: split sentences into three parts
        sents = split_sentences(strip_cites(txt or ""))
        for i in range(3):
            out[i]["narration"] = " ".join(sents[i::3][:2])
    return out


def add_cost(st: dict, key: str, val: float):
    st.setdefault("cost", {})
    st["cost"][key] = st["cost"].get(key, 0.0) + float(val)


def text_quality(pkg: dict) -> float:
    """Q_txt in [0,1]: length conformity to the 250-350 word brief x non-redundancy (distinct-3)."""
    art = strip_cites(pkg["article"])
    wc = word_count(art)
    lc = 1.0 if 250 <= wc <= 350 else max(0.0, 1 - min(abs(wc - 250), abs(wc - 350)) / 250)
    w = art.lower().split()
    tri = list(zip(w, w[1:], w[2:]))
    d3 = len(set(tri)) / max(1, len(tri))
    return float(lc * d3)


def plan_coverage(verdicts_vs_pkg: list[float]) -> float:
    return float(np.mean(verdicts_vs_pkg)) if verdicts_vs_pkg else 0.0


# =============================================================================================== runner
class Runner:
    def __init__(self, a):
        self.a = a
        self.run_dir = os.path.join(P["out"], a.run)
        os.makedirs(self.run_dir, exist_ok=True)
        briefs = jl_read(os.path.join(P["bench"], "briefs.jsonl"))
        briefs = [b for b in briefs if b["split"] == a.split]
        if a.bids:
            keep = set(jl_read(a.bids)[0]["bids"]) if a.bids.endswith(".jsonl") else set(a.bids.split(","))
            briefs = [b for b in briefs if b["bid"] in keep]
        if a.subset == "robust":
            keep = set(jload(os.path.join(P["bench"], "stats.json"))["robust_subset"])
            briefs = [b for b in briefs if b["bid"] in keep]
        if a.limit:
            briefs = briefs[:a.limit]
        self.variant = {}
        if a.variant:
            for r in jl_read(os.path.join(P["bench"], f"robust_{a.variant}.jsonl")):
                self.variant[r["bid"]] = r
            briefs = [b for b in briefs if b["bid"] in self.variant]
            for b in briefs:
                if "request" in self.variant[b["bid"]]:
                    b["request"] = self.variant[b["bid"]]["request"]
        self.briefs = briefs
        self.cfgs = a.configs.split(",")
        self.S = {c: {b["bid"]: {"bid": b["bid"], "cfg": c, "cat": b["cat"], "request": b["request"]} for b in briefs} for c in self.cfgs}
        self.timer = Timer()
        self.phase_mem = {}
        self.llm = self.nli = None
        log(f"run={a.run} split={a.split} briefs={len(briefs)} cfgs={self.cfgs} llm={a.llm} img={a.img} variant={a.variant}")

    def has(self, *cs):
        return any(c in self.cfgs for c in cs)

    def each(self, cs):
        for c in cs:
            if c in self.cfgs:
                for b in self.briefs:
                    yield c, b, self.S[c][b["bid"]]

    # ------------------------------------------------------------------ model management
    def use_llm(self):
        if self.nli is not None:
            free_gpu(self.nli); self.nli = None
        if self.llm is None:
            free_gpu()
            self.llm = ChatLLM(self.a.llm, max_batch=self.a.llm_batch, load_4bit=self.a.llm_4bit, dtype=self.a.llm_dtype)
        return self.llm

    def use_nli(self):
        if self.llm is not None:
            free_gpu(self.llm); self.llm = None
        if self.nli is None:
            free_gpu()
            self.nli = NLIVerifier()
        return self.nli

    def release(self):
        if self.llm is not None:
            free_gpu(self.llm); self.llm = None
        if self.nli is not None:
            free_gpu(self.nli); self.nli = None
        free_gpu()

    def gen(self, jobs: list[tuple[list, list[dict]]], max_new: int, desc: str):
        """jobs: [(states_to_charge, conversation)] -> replies.  Every configuration that depends on an artefact is
        charged its full cost, so per-configuration costs equal those of running that configuration alone."""
        if not jobs:
            return []
        llm = self.use_llm()
        gpu_reset_peak()
        outs, stats = llm.generate([c for _, c in jobs], max_new_tokens=max_new, desc=desc)
        self.phase_mem[f"llm:{desc}"] = gpu_peak_gb()
        for (sts, _), s in zip(jobs, stats):
            for st in (sts if isinstance(sts, list) else [sts]):
                add_cost(st, "llm_s", s["seconds"]); add_cost(st, "tok_in", s["prompt_tokens"]); add_cost(st, "tok_out", s["gen_tokens"])
                add_cost(st, "llm_calls", 1)
        return outs

    def verify(self, jobs: list[tuple[dict, str, list[str]]], desc: str):
        """jobs: [(state, claim, evidence_texts)] -> verdicts; NLI time charged per pair."""
        if not jobs:
            return []
        nli = self.use_nli()
        gpu_reset_peak()
        t0 = time.time()
        res = nli.verify([{"claim": c, "evidence": e} for _, c, e in jobs], m=self.a.nli_m)
        dt = time.time() - t0
        self.phase_mem[f"nli:{desc}"] = gpu_peak_gb()
        for (sts, _, _), r in zip(jobs, res):
            for st in (sts if isinstance(sts, list) else [sts]):
                add_cost(st, "nli_s", dt / len(jobs)); add_cost(st, "nli_claims", 1)
        log(f"NLI[{desc}] {len(jobs)} claims in {dt:.1f}s; supported={np.mean([r['label'] == 'supported' for r in res]):.3f}")
        return res

    # ------------------------------------------------------------------ phase 0: retrieval
    def phase_retrieval(self):
        from .retrieval import HybridRetriever
        with self.timer("retrieval"):
            R = HybridRetriever()
            for b in self.briefs:
                v = self.variant.get(b["bid"], {})
                k = v.get("k", self.a.k)
                t0 = time.time()
                ev = R.retrieve(b["request"], k=k, exclude=set(v.get("exclude_pids", [])), extra=v.get("add_passages"))
                dt = time.time() - t0
                ev = [{"pid": e["pid"], "aid": e["aid"], "title": e["title"], "text": e["text"], "score": round(e["score"], 5),
                       "injected": e.get("injected", False)} for e in ev]
                for c in self.cfgs:
                    st = self.S[c][b["bid"]]
                    if c == "A_noret":
                        st["ev"] = [{"pid": "brief", "aid": "brief", "title": "", "text": b["request"], "score": 1.0, "injected": False}]
                    else:
                        st["ev"] = ev
                        add_cost(st, "retr_s", dt)
                    st["gold_aid"] = b["aid"]
            free_gpu(R)

    # ------------------------------------------------------------------ phase 1: plans, baseline text, narrations
    def phase_text_baselines(self):
        a = self.a
        with self.timer("llm_phase1"):
            # (a) raw content plans z = f(x, D)
            need_raw = [c for c in self.cfgs if c in PLAN_RAW | PLAN_VER]
            need_noret = "A_noret" in self.cfgs
            jobs, keys = [], []
            for b in self.briefs:
                if need_raw:
                    st0 = self.S[need_raw[0]][b["bid"]]
                    jobs.append(([self.S[c][b["bid"]] for c in need_raw], PR.plan(b["request"], st0["ev"]))); keys.append(("raw", b["bid"]))
                if need_noret:
                    st = self.S["A_noret"][b["bid"]]
                    jobs.append(([st], PR.plan(b["request"], st["ev"]))); keys.append(("noret", b["bid"]))
            outs = self.gen(jobs, 900, "plan")
            for (kind, bid), o in zip(keys, outs):
                cs = need_raw if kind == "raw" else ["A_noret"]
                src = self.S[cs[0]][bid]
                z, ok = normalize_plan(parse_json_obj(o), src["request"], src["ev"])
                for c in cs:
                    st = self.S[c][bid]
                    st["z_raw"], st["z_raw_text"], st["plan_parse_ok"] = copy.deepcopy(z), o, ok
            # (b) independent text (C1; shared by C2 and A_noshared)
            ind = [c for c in self.cfgs if c in ("C1", "C2", "A_noshared")]
            if ind:
                jobs = [([self.S[c][b["bid"]] for c in ind], PR.article_indep(b["request"], self.S[ind[0]][b["bid"]]["ev"])) for b in self.briefs]
                outs = self.gen(jobs, a.max_article_tokens, "article_indep")
                for b, o in zip(self.briefs, outs):
                    src = self.S[ind[0]][b["bid"]]
                    for c in ind:
                        st = self.S[c][b["bid"]]
                        st["pkg0_raw"], st["pkg"] = o, parse_pkg(o)
            # (c) plan-conditioned text with the raw plan (C3, C3SR, A_nofact)
            pl = [c for c in self.cfgs if c in PLAN_RAW]
            if pl:
                jobs = [([self.S[c][b["bid"]] for c in pl], PR.article_plan(b["request"], self.S[pl[0]][b["bid"]]["z_raw"], self.S[pl[0]][b["bid"]]["ev"])) for b in self.briefs]
                outs = self.gen(jobs, a.max_article_tokens, "article_plan_raw")
                for b, o in zip(self.briefs, outs):
                    src = self.S[pl[0]][b["bid"]]
                    for c in pl:
                        st = self.S[c][b["bid"]]
                        st["pkg0_raw"], st["pkg"] = o, parse_pkg(o)
            # (d) C3SR: single-pass self-review/revision of the C3 package
            if "C3SR" in self.cfgs:
                jobs = [([self.S["C3SR"][b["bid"]]], PR.self_refine(b["request"], self.S["C3SR"][b["bid"]]["ev"], **{k: self.S["C3SR"][b["bid"]]["pkg"][k] for k in ("headline", "summary", "article")}))
                        for b in self.briefs]
                outs = self.gen(jobs, a.max_article_tokens, "self_refine")
                for b, o in zip(self.briefs, outs):
                    st = self.S["C3SR"][b["bid"]]
                    st["pkg_draft"] = st["pkg"]
                    p = parse_pkg(o)
                    st["pkg"] = p if word_count(p["article"]) >= 60 else st["pkg"]
            # (e) C2 / A_noshared illustration prompt derived from the article
            seq = [c for c in self.cfgs if c in ("C2", "A_noshared")]
            if seq:
                jobs = [([self.S[c][b["bid"]] for c in seq], PR.image_prompt_from_article(**{k: self.S[seq[0]][b["bid"]]["pkg"][k] for k in ("headline", "summary", "article")})) for b in self.briefs]
                outs = self.gen(jobs, 90, "img_prompt_from_article")
                for b, o in zip(self.briefs, outs):
                    vp = strip_cites(o.strip().strip('"').split("\n")[0])
                    for c in seq:
                        self.S[c][b["bid"]]["hero_prompt"] = vp.rstrip(".") + ", " + STYLE_SUFFIX
            # (f) narrations for baselines
            jobs, keys = [], []
            for c, b, st in self.each(["C1"]):
                jobs.append(([st], PR.narration_indep(b["request"], st["ev"]))); keys.append((c, b["bid"], True))
            for c, b, st in self.each(["C2"]):
                jobs.append(([st], PR.narration_from_article(st["pkg"]["headline"], st["pkg"]["article"]))); keys.append((c, b["bid"], True))
            for c, b, st in self.each(["C3", "C3SR", "A_nofact"]):
                if c == "A_nofact" and "C3" in self.cfgs:
                    continue
                tg = [st] + ([self.S["A_nofact"][b["bid"]]] if c == "C3" and "A_nofact" in self.cfgs else [])
                jobs.append((tg, PR.narration_plan(st["z_raw"], st["pkg"]["headline"], st["pkg"]["article"]))); keys.append((c, b["bid"], False))
            outs = self.gen(jobs, 420, "narration_baselines")
            for (c, bid, wv), o in zip(keys, outs):
                st = self.S[c][bid]
                st["narr_raw"] = o
                st["scenes"] = parse_narration(o, wv)
                if c == "C3" and "A_nofact" in self.cfgs:
                    self.S["A_nofact"][bid]["narr_raw"] = o
                    self.S["A_nofact"][bid]["scenes"] = copy.deepcopy(st["scenes"])

    # ------------------------------------------------------------------ phase 2: verify plans + diagnostic verification
    def phase_verify_plans(self):
        with self.timer("nli_plans"):
            groups = {}
            for c in self.cfgs:
                if c in PLAN_VER or c == "A_noret":
                    key = "noret" if c == "A_noret" else "ver"
                    groups.setdefault(key, []).append(c)
            for key, cs in groups.items():
                jobs, own = [], []
                for b in self.briefs:
                    st = self.S[cs[0]][b["bid"]]
                    evs = [e["text"] for e in st["ev"]]
                    for f in st["z_raw"]["facts"]:
                        jobs.append(([self.S[c][b["bid"]] for c in cs], f["text"], evs)); own.append((b["bid"], f["id"]))
                res = self.verify(jobs, f"plan_facts_{key}")
                byb = {}
                for (bid, fid), r in zip(own, res):
                    byb.setdefault(bid, {})[fid] = r
                for b in self.briefs:
                    src = self.S[cs[0]][b["bid"]]
                    z = copy.deepcopy(src["z_raw"])
                    vd = byb.get(b["bid"], {})
                    kept = [f for f in z["facts"] if vd.get(f["id"], {}).get("label") == "supported"]
                    dropped = [dict(f, verdict=vd.get(f["id"], {}).get("label")) for f in z["facts"] if f not in kept]
                    z["facts"] = kept
                    kept_ids = {f["id"] for f in kept}
                    for s in z["scenes"]:
                        s["focus"] = [f for f in s["focus"] if f in kept_ids] or [f["id"] for f in kept[:1]]
                    z["conflicts"] = [d for d in dropped if d["verdict"] == "contradicted"]
                    for c in cs:
                        st = self.S[c][b["bid"]]
                        st["z"], st["z_fact_verdicts"], st["z_dropped"] = copy.deepcopy(z), vd, dropped
            for c in self.cfgs:
                if c in PLAN_RAW:
                    for b in self.briefs:
                        self.S[c][b["bid"]]["z"] = self.S[c][b["bid"]]["z_raw"]

    def verify_pkg(self, items: list[tuple[str, str, dict]], desc: str, targets: list[list] | None = None):
        """items: [(cfg, bid, pkg)] -> list of unit verdict lists aligned with items; costs charged to targets."""
        jobs, own = [], []
        for n, (c, bid, pkg) in enumerate(items):
            st = self.S[c][bid]
            evs = [e["text"] for e in st["ev"]]
            tg = targets[n] if targets is not None else [st]
            for u in units(pkg):
                jobs.append((tg, u["text"], evs)); own.append(n)
        res = self.verify(jobs, desc)
        out = [[] for _ in items]
        for n, r in zip(own, res):
            out[n].append(r)
        for n, (c, bid, pkg) in enumerate(items):
            us = units(pkg)
            for u, r in zip(us, out[n]):
                r["part"], r["i"] = u["part"], u["i"]
        return out

    def J_text(self, st: dict, pkg: dict, verdicts: list[dict], cost_round: int) -> dict:
        """J(T) = lam_f F(T,D) + lam_s S(T,z) + lam_q Q(T) - lam_c C(T)."""
        F = float(np.mean([v["label"] == "supported" for v in verdicts])) if verdicts else 0.0
        z = st.get("z") or {}
        art = strip_cites(pkg["article"]).lower()
        if z.get("facts"):   # plan coverage: share of verified plan facts whose content words appear in T
            cov = []
            for f in z["facts"]:
                ws = [w for w in re.findall(r"[a-z0-9]+", f["text"].lower()) if len(w) > 3]
                cov.append(np.mean([w in art for w in ws]) if ws else 0.0)
            S = float(np.mean(cov))
        else:
            S = 1.0
        Q = text_quality(pkg)
        C = cost_round / max(1, self.a.kmax)
        J = W_TEXT["f"] * F + W_TEXT["s"] * S + W_TEXT["q"] * Q - W_TEXT["c"] * C
        return {"J": round(J, 4), "F": round(F, 4), "S": round(S, 4), "Q": round(Q, 4), "C": round(C, 4)}

    # ------------------------------------------------------------------ phase 3: verified-plan text + refinement loop
    def phase_text_refine(self):
        a = self.a
        with self.timer("llm_c4_text"):
            ver = [c for c in self.cfgs if c in PLAN_VER]
            jobs, keys = [], []
            if ver:
                for b in self.briefs:
                    st = self.S[ver[0]][b["bid"]]
                    jobs.append(([self.S[c][b["bid"]] for c in ver], PR.article_plan(b["request"], st["z"], st["ev"]))); keys.append((ver, b["bid"]))
            if "A_noret" in self.cfgs:
                for b in self.briefs:
                    st = self.S["A_noret"][b["bid"]]
                    jobs.append(([st], PR.article_plan(b["request"], st["z"], st["ev"]))); keys.append((["A_noret"], b["bid"]))
            outs = self.gen(jobs, a.max_article_tokens, "article_plan_verified")
            for (cs, bid), o in zip(keys, outs):
                src = self.S[cs[0]][bid]
                for c in cs:
                    st = self.S[c][bid]
                    st["pkg0_raw"], st["pkg"] = o, parse_pkg(o)
        # ---- iteration-0 verification of every configuration's text (diagnostic for baselines)
        with self.timer("nli_text_iter0"):
            groups = {}
            for c in self.cfgs:   # identical texts are verified once
                for b in self.briefs:
                    st = self.S[c][b["bid"]]
                    key = (b["bid"], stable_hash(pkg_text(st["pkg"]) + "|" + "|".join(e["pid"] for e in st["ev"])))
                    groups.setdefault(key, []).append(c)
            for k in groups:   # verifying configurations lead each group
                groups[k].sort(key=lambda c: c not in TEXT_VERIFY)
            items = [(cs[0], bid, self.S[cs[0]][bid]["pkg"]) for (bid, _), cs in groups.items()]
            tg = [[self.S[c][bid] for c in cs if c in TEXT_VERIFY] for (bid, _), cs in groups.items()]
            vds = self.verify_pkg(items, "text_iter0", targets=tg)
            for ((bid, _), cs), vd in zip(groups.items(), vds):
                for c in cs:
                    st = self.S[c][bid]
                    st["verdicts0"] = copy.deepcopy(vd)
                    st["versions"] = [{"iter": 0, "pkg": copy.deepcopy(st["pkg"]), "verdicts": copy.deepcopy(vd), **self.J_text(st, st["pkg"], vd, 0)}]
        # ---- verification-guided targeted repair
        ref = [c for c in self.cfgs if c in TEXT_REFINE]
        # configurations sharing identical text and evidence are refined once (C4, A_noxmodal, A_nocal)
        shared = {}
        for c in ref:
            for b in self.briefs:
                st = self.S[c][b["bid"]]
                key = (b["bid"], stable_hash(pkg_text(st["pkg"]) + "|" + "|".join(e["pid"] for e in st["ev"]) + "|" + str(c == "A_noret")))
                shared.setdefault(key, []).append(c)
        leaders = [(cs[0], bid) for (bid, _), cs in shared.items()]
        grp = {(cs[0], bid): [self.S[c][bid] for c in cs] for (bid, _), cs in shared.items()}
        active = set(leaders)
        for r in range(1, a.kmax + 1):
            with self.timer(f"refine_iter{r}"):
                jobs, keys = [], []
                for (c, bid) in sorted(active):
                    st = self.S[c][bid]
                    cur = st["versions"][-1]
                    flagged = [v for v in cur["verdicts"] if v["label"] != "supported"]
                    if not flagged:
                        active.discard((c, bid)); continue
                    pkg = cur["pkg"]
                    evt = PR.fmt_evidence(st["ev"])
                    for v in flagged:
                        sents = units(pkg)
                        loc = [k for k, u in enumerate(sents) if u["text"] == v["claim"]]
                        before = sents[loc[0] - 1]["text"] if loc and loc[0] > 0 else ""
                        after = sents[loc[0] + 1]["text"] if loc and loc[0] + 1 < len(sents) else ""
                        reason = {"contradicted": "the evidence contradicts this sentence",
                                  "unsupported": "this sentence is not supported by the evidence"}[v["label"]]
                        if v["bad_numbers"]:
                            reason += f"; the number(s) {', '.join(v['bad_numbers'])} do not appear in the evidence"
                        if v["bad_entities"]:
                            reason += f"; the name(s) {', '.join(v['bad_entities'][:3])} do not appear in the evidence"
                        jobs.append((grp[(c, bid)], PR.repair(v["claim"], reason, evt, before, after)))
                        keys.append((c, bid, v["claim"], v["part"]))
                outs = self.gen(jobs, 160, f"repair_iter{r}")
                newpk = {}
                for (c, bid, claim, part), o in zip(keys, outs):
                    st = self.S[c][bid]
                    pk = newpk.setdefault((c, bid), copy.deepcopy(st["versions"][-1]["pkg"]))
                    rep = o.strip().strip('"').split("\n")[0].strip()
                    if not rep or rep.upper().startswith("DELETE") or word_count(rep) < 3:
                        rep = None
                    field = {"headline": "headline", "summary": "summary", "article": "article"}[part]
                    if field == "headline":
                        pk["headline"] = strip_cites(rep) if rep else pk["headline"]
                    else:
                        pk[field] = replace_sentence(pk[field], claim, rep)
                items = [(c, bid, pk) for (c, bid), pk in newpk.items()]
                vds = self.verify_pkg(items, f"text_iter{r}", targets=[grp[(c, bid)] for (c, bid), _ in newpk.items()])
                for (c, bid, pk), vd in zip(items, vds):
                    st = self.S[c][bid]
                    j_new = self.J_text(st, pk, vd, r)
                    acc = j_new["J"] >= st["versions"][-1]["J"]
                    st["versions"].append({"iter": r, "pkg": pk, "verdicts": vd, "accepted": acc, **j_new})
                    if not acc:   # keep previous version; stop refining this item
                        st["versions"][-1]["rejected"] = True
                        active.discard((c, bid))
        # ---- finalisation: abstain from (delete) claims that remain unsupported after K_max
        for (bid, _), cs in shared.items():
            lead = self.S[cs[0]][bid]
            acc_vers = [v for v in lead["versions"] if not v.get("rejected")]
            per_k = []
            for kk in range(0, a.kmax + 1):   # version after <=kk iterations, followed by deletion of flagged claims
                vv = [v for v in acc_vers if v["iter"] <= kk][-1]
                per_k.append(self._finalize(vv))
            for c in cs:
                st = self.S[c][bid]
                if c != cs[0]:
                    st["versions"] = copy.deepcopy(lead["versions"])
                st["pkg_by_k"] = copy.deepcopy(per_k)
                st["pkg"], st["removed_claims"] = copy.deepcopy(per_k[-1]["pkg"]), per_k[-1]["removed"]
                st["text_iters"] = max(v["iter"] for v in acc_vers)
                st["abstain"] = word_count(strip_cites(st["pkg"]["article"])) < 80
        # ---- filter-only ablation (verification without repair)
        for c, b, st in self.each(["A_norefine"]):
            f = self._finalize(st["versions"][0])
            st["pkg"], st["removed_claims"] = f["pkg"], f["removed"]
            st["pkg_by_k"] = [f]
            st["abstain"] = word_count(strip_cites(st["pkg"]["article"])) < 80

    def _finalize(self, ver: dict) -> dict:
        pk = copy.deepcopy(ver["pkg"])
        removed = []
        for v in ver["verdicts"]:
            if v["label"] != "supported":
                removed.append({"claim": v["claim"], "label": v["label"], "part": v["part"]})
                if v["part"] == "headline":
                    continue   # headlines are never deleted; flagged for editorial review instead
                pk[v["part"]] = replace_sentence(pk[v["part"]], v["claim"], None)
        if not strip_cites(pk["summary"]).strip():
            pk["summary"] = " ".join(split_sentences(strip_cites(pk["article"]))[:2])
        return {"pkg": pk, "removed": removed, "iter": ver["iter"]}

    # ------------------------------------------------------------------ phase 4: narration for C4-type configs + cross-modal text verification
    def phase_narration(self):
        a = self.a
        with self.timer("llm_narration"):
            jobs, keys = [], []
            groups = {}
            for c in self.cfgs:
                if c in PLAN_VER or c == "A_noret":
                    for b in self.briefs:
                        st = self.S[c][b["bid"]]
                        key = (b["bid"], stable_hash(pkg_text(st["pkg"]) + str(c == "A_noret")))
                        groups.setdefault(key, []).append(c)
            for (bid, _), cs in groups.items():
                st = self.S[cs[0]][bid]
                jobs.append(([self.S[c][bid] for c in cs], PR.narration_plan(st["z"], st["pkg"]["headline"], st["pkg"]["article"]))); keys.append((cs, bid))
            if "A_noshared" in self.cfgs:
                for b in self.briefs:
                    st = self.S["A_noshared"][b["bid"]]
                    jobs.append(([st], PR.narration_from_article(st["pkg"]["headline"], st["pkg"]["article"]))); keys.append((["A_noshared"], b["bid"]))
            outs = self.gen(jobs, 420, "narration_main")
            for (cs, bid), o in zip(keys, outs):
                sc = parse_narration(o, cs == ["A_noshared"])
                for c in cs:
                    st = self.S[c][bid]
                    st["narr_raw"], st["scenes"] = o, copy.deepcopy(sc)
        # ---- narration <-> article consistency verification (cross-modal textual consistency)
        nv = [c for c in self.cfgs if c in NARR_VERIFY]
        for rnd in range(2):
            with self.timer(f"narr_verify{rnd}"):
                jobs, own = [], []
                for c, b, st in self.each(nv):
                    if c == "A_nocal" and "C4" in self.cfgs:
                        continue
                    if rnd == 1 and c == "A_norefine":
                        continue
                    art_s = [strip_cites(s) for s in claims_of(st["pkg"]["article"], 3)] or [strip_cites(st["pkg"]["article"])]
                    # premises: the whole article (fits the 512-token NLI window for 250-350-word articles) + 3-sentence windows
                    win = [" ".join(art_s)] + [" ".join(art_s[i:i + 3]) for i in range(0, max(1, len(art_s)), 2)]
                    for k, scn in enumerate(st["scenes"]):
                        for s in split_sentences(scn["narration"]):
                            if word_count(s) >= 4:
                                tg = [st] + ([self.S["A_nocal"][b["bid"]]] if c == "C4" and "A_nocal" in self.cfgs else [])
                                jobs.append((tg, s, win)); own.append((c, b["bid"], k, s))
                res = self.verify(jobs, f"narration_vs_article_{rnd}")
                flagged = {}
                for (c, bid, k, s), r in zip(own, res):
                    st = self.S[c][bid]
                    st.setdefault("narr_verdicts", []).append(dict(r, scene=k, round=rnd))
                    if r["label"] != "supported":
                        flagged.setdefault((c, bid), []).append((k, s, r))
            if rnd == 1 or not flagged:
                self._narr_fallback(flagged)
                break
            # filter-only ablation: delete flagged narration sentences
            for (c, bid), fl in list(flagged.items()):
                if c == "A_norefine":
                    for k, s, r in fl:
                        sc = self.S[c][bid]["scenes"][k]
                        sc["narration"] = replace_sentence(sc["narration"], s, None)
                    self._narr_fallback({(c, bid): []})
                    del flagged[(c, bid)]
            with self.timer("llm_narr_repair"):
                jobs, keys = [], []
                for (c, bid), fl in flagged.items():
                    st = self.S[c][bid]
                    src = strip_cites(st["pkg"]["article"])
                    tg = [st] + ([self.S["A_nocal"][bid]] if c == "C4" and "A_nocal" in self.cfgs else [])
                    for k, s, r in fl:
                        jobs.append((tg, PR.repair(s, "this narration sentence is not supported by the article", src, "", "", "the article")))
                        keys.append((c, bid, k, s))
                outs = self.gen(jobs, 120, "narr_repair")
                for (c, bid, k, s), o in zip(keys, outs):
                    rep = strip_cites(o.strip().strip('"').split("\n")[0])
                    rep = None if (not rep or rep.upper().startswith("DELETE") or word_count(rep) < 3) else rep
                    sc = self.S[c][bid]["scenes"][k]
                    sc["narration"] = replace_sentence(sc["narration"], s, rep)
                    self.S[c][bid]["narr_repaired"] = self.S[c][bid].get("narr_repaired", 0) + 1
        for c, b, st in self.each(["A_nocal"]):
            if "C4" in self.cfgs:
                src = self.S["C4"][b["bid"]]
                st["scenes"] = copy.deepcopy(src["scenes"]); st["narr_verdicts"] = copy.deepcopy(src.get("narr_verdicts", []))

    def _narr_fallback(self, flagged):
        """After the last round, delete still-unsupported narration sentences; empty scenes fall back to a
        verified plan fact (or the first article sentence)."""
        for (c, bid), fl in flagged.items():
            st = self.S[c][bid]
            for k, s, r in fl:
                st["scenes"][k]["narration"] = replace_sentence(st["scenes"][k]["narration"], s, None)
        for c in self.cfgs:
            if c not in NARR_VERIFY:
                continue
            for b in self.briefs:
                st = self.S[c][b["bid"]]
                facts = {f["id"]: f["text"] for f in (st.get("z") or {}).get("facts", [])}
                arts = split_sentences(strip_cites(st["pkg"]["article"]))
                for k, sc in enumerate(st.get("scenes", [])):
                    if word_count(sc["narration"]) < 4:
                        foc = (st.get("z") or {}).get("scenes", [{}] * 3)[k].get("focus", []) if st.get("z") else []
                        fb = next((facts[f] for f in foc if f in facts), None) or (arts[min(k, len(arts) - 1)] if arts else st["request"])
                        sc["narration"], sc["fallback"] = strip_cites(fb), True

    # ------------------------------------------------------------------ phase 5: images
    def phase_images(self):
        from .vision import ImageGenerator, CLIPAligner
        a = self.a
        img_dir = lambda c: os.path.join(self.run_dir, c, "img")
        self.release()
        gen = ImageGenerator(a.img, batch=a.img_batch)
        clip = CLIPAligner()
        cal_ok = clip.load_null(os.path.join(P["index"], f"null_{a.img}.json"))
        if not cal_ok:
            log("WARNING: no null calibration found - calibrated scores fall back to raw cosine")
        cache = {}   # (prompt, seed) -> (path, emb)
        gpu_reset_peak()

        def run_gen(reqs):
            """reqs: list of (cfg, bid, prompt, seed, tag) -> fills cache; charges cost."""
            todo = [(p, s) for (_, _, p, s, _) in reqs if (gen.clip_truncate(p), s) not in cache]
            todo = list(dict.fromkeys(todo))
            t0 = time.time()
            for i in range(0, len(todo), 32):
                chunk = todo[i:i + 32]
                imgs, used = gen.generate([p for p, _ in chunk], [s for _, s in chunk])
                embs = clip.img_emb(imgs)
                for (p, s), im, u, e in zip(chunk, imgs, used, embs):
                    fn = f"{stable_hash(u + str(s), 12)}.png"
                    path = os.path.join(self.run_dir, "_img_cache", fn)
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    im.save(path)
                    cache[(u, s)] = {"path": path, "emb": e, "prompt": u, "seed": s,
                                     "q": float(clip.quality(e[None])[0]), "illus": float(clip.illustration_prob(e[None])[0])}
            per = (time.time() - t0) / max(1, len(todo))
            for (c, bid, p, s, tag) in reqs:
                add_cost(self.S[c][bid], "img_s", per); add_cost(self.S[c][bid], "n_images", 1)
            return [cache[(gen.clip_truncate(p), s)] for (_, _, p, s, _) in reqs]

        def tcos(texts):
            return clip.txt_emb(texts)

        def score(cand, c, st, elements, glob_text, raw=False):
            e = cand["emb"]
            res = {}
            if elements:
                te = tcos([f"an illustration showing {x}" for x in elements])
                sims = te @ e
                res["el_raw"] = sims.tolist()
                res["el_cal"] = clip.cal("el", sims).tolist() if not raw else sims.tolist()
                S_el = float(np.mean(res["el_cal"]))
            else:
                S_el = None
            g = float(tcos([glob_text])[0] @ e)
            res["glob_raw"] = g
            res["glob_cal"] = float(clip.cal("txt", [g])[0]) if not raw else g
            S = res["glob_cal"] if S_el is None else 0.5 * S_el + 0.5 * res["glob_cal"]
            Q = 0.5 * cand["q"] + 0.5 * cand["illus"]
            Cc = 1.0 if cand.get("round", 0) > 0 else 0.0
            res.update(S=S, Q=Q, C=Cc, J=W_IMG["s"] * S + W_IMG["q"] * Q - W_IMG["c"] * Cc)
            return res

        # -------------------- hero prompts
        for c, b, st in self.each(self.cfgs):
            if c == "C1":
                st["hero_prompt"] = b["request"].rstrip(".") + ", " + STYLE_SUFFIX
            elif c in ("C2", "A_noshared"):
                pass   # derived from the article in phase 1
            else:
                st["hero_prompt"] = plan_image_prompt(st["z"])
            for k, sc in enumerate(st["scenes"]):
                if c in ("C1", "C2", "A_noshared"):
                    vis = sc.get("visual") or st["hero_prompt"].split(",")[0]
                else:
                    vis = st["z"]["scenes"][k]["visual"]
                if a.scene_from_narration and c in NARR_VERIFY and sc.get("narration"):
                    # post hoc variant: condition each scene image on its final (verified/repaired) narration
                    vis = sc["narration"].rstrip(".") + ". " + vis
                sc["img_prompt"] = vis.rstrip(".") + ", " + STYLE_SUFFIX
        seeds = lambda bid, g: 1000 * (g + 1) + int(stable_hash(bid, 6), 16) % 997
        # -------------------- hero: initial candidates
        with self.timer("img_hero"):
            reqs = []
            for c, b, st in self.each(self.cfgs):
                n = 1 if c in IMG_SINGLE else a.n_cand
                for g in range(a.n_seeds):
                    for j in range(n):
                        reqs.append((c, b["bid"], st["hero_prompt"], seeds(b["bid"], g) + j, f"g{g}c{j}"))
            outs = run_gen(reqs)
            for (c, bid, p, s, tag), o in zip(reqs, outs):
                st = self.S[c][bid]
                g = int(tag[1:tag.index("c")])
                st.setdefault("hero", [{"seed_group": gg, "cands": []} for gg in range(a.n_seeds)])
                st["hero"][g]["cands"].append({"path": o["path"], "prompt": o["prompt"], "seed": s, "round": 0, "key": (o["prompt"], s)})
            # selection (+ element repair round for IMG_REPAIR configs)
            rep_reqs = []
            for c, b, st in self.each(self.cfgs):
                z = st.get("z") or {}
                els = z.get("visual", {}).get("elements", []) if c not in ("C1", "C2", "A_noshared") else []
                glob = (st["pkg"]["headline"] + ". " + strip_cites(st["pkg"]["summary"]))
                for H in st["hero"]:
                    for cd in H["cands"]:
                        o = cache[cd["key"]]
                        cd["q"], cd["illus"] = o["q"], o["illus"]
                        cd["score"] = score({**o, "round": 0}, c, st, els, glob, raw=(c == "A_nocal"))
                        cd["score_raw"] = score({**o, "round": 0}, c, st, els, glob, raw=True)
                    if c in IMG_SINGLE:
                        H["sel"] = 0
                    elif c == "C3SR":   # compute-matched BoN baseline: raw CLIP similarity to its own prompt
                        pe = tcos([H["cands"][0]["prompt"]])[0]
                        H["sel"] = int(np.argmax([float(cache[cd["key"]]["emb"] @ pe) for cd in H["cands"]]))
                    else:
                        H["sel"] = int(np.argmax([cd["score"]["J"] for cd in H["cands"]]))
                    best = H["cands"][H["sel"]]
                    if c in IMG_REPAIR and els:
                        miss = [e for e, v in zip(els, best["score"]["el_cal"]) if v < a.tau_el]
                        H["missing"] = miss
                        if miss:
                            rp = plan_image_prompt(z, front=miss)
                            for j in range(a.n_repair):
                                rep_reqs.append((c, b["bid"], rp, seeds(b["bid"], H["seed_group"]) + 100 + j, f"g{H['seed_group']}r{j}"))
            outs = run_gen(rep_reqs)
            for (c, bid, p, s, tag), o in zip(rep_reqs, outs):
                st = self.S[c][bid]
                g = int(tag[1:tag.index("r")])
                z = st["z"]
                glob = (st["pkg"]["headline"] + ". " + strip_cites(st["pkg"]["summary"]))
                cd = {"path": o["path"], "prompt": o["prompt"], "seed": s, "round": 1, "key": (o["prompt"], s), "q": o["q"], "illus": o["illus"]}
                cd["score"] = score({**o, "round": 1}, c, st, z["visual"]["elements"], glob)
                cd["score_raw"] = score({**o, "round": 1}, c, st, z["visual"]["elements"], glob, raw=True)
                st["hero"][g]["cands"].append(cd)
            for c, b, st in self.each(list(IMG_REPAIR)):
                for H in st["hero"]:
                    H["sel"] = int(np.argmax([cd["score"]["J"] for cd in H["cands"]]))
            # A_nocal re-uses C4's candidate pool (incl. repair candidates) with uncalibrated scores
            if "A_nocal" in self.cfgs and "C4" in self.cfgs:
                for b in self.briefs:
                    src, st = self.S["C4"][b["bid"]], self.S["A_nocal"][b["bid"]]
                    st["hero"] = copy.deepcopy(src["hero"])
                    for H in st["hero"]:
                        H["sel"] = int(np.argmax([cd["score_raw"]["J"] for cd in H["cands"]]))
                    st["cost"]["img_s"] = src["cost"].get("img_s", 0); st["cost"]["n_images"] = src["cost"].get("n_images", 0)
        # -------------------- scenes
        with self.timer("img_scenes"):
            reqs = []
            for c, b, st in self.each(self.cfgs):
                n = 1 if c in IMG_SINGLE else a.n_scene_cand
                for k, sc in enumerate(st["scenes"]):
                    for j in range(n):
                        reqs.append((c, b["bid"], sc["img_prompt"], seeds(b["bid"], 0) + 500 + 10 * k + j, f"s{k}c{j}"))
            outs = run_gen(reqs)
            for (c, bid, p, s, tag), o in zip(reqs, outs):
                k = int(tag[1:tag.index("c")])
                self.S[c][bid]["scenes"][k].setdefault("cands", []).append({"path": o["path"], "prompt": o["prompt"], "seed": s, "key": (o["prompt"], s)})
            for c, b, st in self.each(self.cfgs):
                for k, sc in enumerate(st["scenes"]):
                    if c in IMG_SINGLE:
                        sc["sel"] = 0
                        continue
                    nt = tcos([sc["narration"] or sc["img_prompt"], sc["img_prompt"]])
                    sims = []
                    for cd in sc["cands"]:
                        e = cache[cd["key"]]["emb"]
                        s_n, s_v = float(nt[0] @ e), float(nt[1] @ e)
                        if c == "C3SR":
                            cd["score"] = {"J": s_v}
                        elif c == "A_nocal":
                            cd["score"] = {"J": 0.5 * s_n + 0.5 * s_v}
                        else:
                            cd["score"] = {"J": 0.5 * float(clip.cal("scene", [s_n])[0]) + 0.5 * float(clip.cal("txt", [s_v])[0]),
                                           "n_raw": s_n, "v_raw": s_v}
                        sims.append(cd["score"]["J"])
                    sc["sel"] = int(np.argmax(sims))
        self.phase_mem["images"] = gpu_peak_gb()
        # copy selected images to per-config folders
        import shutil
        for c, b, st in self.each(self.cfgs):
            d = img_dir(c); os.makedirs(d, exist_ok=True)
            for H in st["hero"]:
                for cd in H["cands"]:
                    cd.pop("key", None)
                src = H["cands"][H["sel"]]["path"]
                dst = os.path.join(d, f"{b['bid']}_hero_g{H['seed_group']}.png")
                shutil.copyfile(src, dst); H["selected_path"] = dst
            for k, sc in enumerate(st["scenes"]):
                for cd in sc.get("cands", []):
                    cd.pop("key", None)
                src = sc["cands"][sc["sel"]]["path"]
                dst = os.path.join(d, f"{b['bid']}_scene{k}.png")
                shutil.copyfile(src, dst); sc["selected_path"] = dst
        st_gen = {"n_images": gen.n_images, "seconds": gen.seconds}
        if not cal_ok:
            st_gen["calibration"] = "missing"
        jdump(st_gen, os.path.join(self.run_dir, "image_gen_stats.json"))
        free_gpu(gen, clip)

    # ------------------------------------------------------------------ phase 6: narration audio + composition
    def phase_audio(self):
        from .audio import TTS, save_wav, assemble_video
        from PIL import Image
        a = self.a
        tts = TTS()
        with self.timer("tts"):
            done = {}
            for c, b, st in self.each(self.cfgs):
                d = os.path.join(self.run_dir, c, "audio")
                wavs = []
                for k, sc in enumerate(st["scenes"]):
                    key = sc["narration"]
                    t0 = time.time()
                    if key in done:
                        w = done[key]
                    else:
                        w = tts.synth(sc["narration"] or ".", seed=k); done[key] = w
                    add_cost(st, "tts_s", time.time() - t0)
                    p = os.path.join(d, f"{b['bid']}_scene{k}.wav")
                    save_wav(p, w, tts.sr); sc["audio_path"] = p; sc["audio_s"] = len(w) / tts.sr
                    wavs.append(w)
                st["narration_wav_s"] = float(sum(len(w) for w in wavs) / tts.sr)
                if c in ("C4", "C1") or b["bid"] in {x["bid"] for x in self.briefs[:a.n_video_showcase]}:
                    t0 = time.time()
                    imgs = [Image.open(sc["selected_path"]) for sc in st["scenes"]]
                    st["video"] = assemble_video(imgs, wavs, tts.sr, st["pkg"]["headline"], [sc["narration"] for sc in st["scenes"]],
                                                 os.path.join(self.run_dir, c, "video"), name=b["bid"])
                    add_cost(st, "compose_s", time.time() - t0)
        free_gpu(tts)

    # ------------------------------------------------------------------ save
    def save(self):
        for c in self.cfgs:
            d = os.path.join(self.run_dir, c)
            os.makedirs(d, exist_ok=True)
            rows = []
            idir = os.path.join(d, "items")
            if os.path.isdir(idir):  # drop items left by an earlier (killed or differently sized) run of the same name
                keep = {f"{b['bid']}.json" for b in self.briefs}
                for f in os.listdir(idir):
                    if f.endswith(".json") and f not in keep:
                        os.remove(os.path.join(idir, f))
            for b in self.briefs:
                st = self.S[c][b["bid"]]
                jdump(st, os.path.join(d, "items", f"{b['bid']}.json"))
                rows.append({"bid": b["bid"], "cat": b["cat"], **{f"cost_{k}": v for k, v in st.get("cost", {}).items()}})
            jl_write(rows, os.path.join(d, "costs.jsonl"))
        meta = {"args": vars(self.a), "timer": self.timer.t, "phase_mem_gb": self.phase_mem, "n_briefs": len(self.briefs),
                "bids": [b["bid"] for b in self.briefs],
                "llm_stats": getattr(self, "_llm_stats", None), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "complete": bool(getattr(self, "complete", False))}
        jdump(meta, os.path.join(self.run_dir, "run_meta.json"))

    def _ck_sig(self) -> dict:
        keys = ("split", "configs", "limit", "bids", "variant", "llm", "subset", "k", "kmax", "nli_m", "max_article_tokens", "seed")
        return {"sig": {k: getattr(self.a, k, None) for k in keys}, "sig_bids": [b["bid"] for b in self.briefs]}

    def _ck_matches(self, d: dict) -> bool:
        sig = self._ck_sig()
        ok = d.get("sig") == sig["sig"] and d.get("sig_bids") == sig["sig_bids"]
        if not ok:
            log("checkpoint ignored: it belongs to a different run configuration")
        return ok

    def run(self):
        seed_all(self.a.seed)
        mp = os.path.join(self.run_dir, "run_meta.json")
        if self.a.skip_if_complete and os.path.exists(mp) and jload(mp).get("complete"):
            log("run already complete - nothing to do:", self.a.run)
            return
        t0 = time.time()
        ck = os.path.join(self.run_dir, "state_text.json")
        if self.a.reuse_text:   # identical text pipeline (same LLM): only re-run the visual and audio stages
            src = jload(os.path.join(P["out"], self.a.reuse_text, "state_text.json"))["S"]
            keep = {b["bid"] for b in self.briefs}
            self.S = {c: {bid: v for bid, v in src[c].items() if bid in keep} for c in self.cfgs}
            for c in self.cfgs:
                for st in self.S[c].values():
                    for k in ("hero", "video", "narration_wav_s"):
                        st.pop(k, None)
                    for sc in st.get("scenes", []):
                        for k in ("cands", "sel", "selected_path", "audio_path", "audio_s", "img_prompt"):
                            sc.pop(k, None)
                    co = st.get("cost", {})
                    for k in ("img_s", "n_images", "tts_s", "compose_s"):
                        co.pop(k, None)
            log("reused text state from", self.a.reuse_text)
            self.save()
        elif self.a.resume and os.path.exists(ck) and self._ck_matches(jload(ck)):
            d = jload(ck)
            self.S, self.timer.t, self.phase_mem = d["S"], d["timer"], d["mem"]
            log("resumed text state from", ck)
        else:
            # text phases with a checkpoint after each phase, so that a crashed run resumes where it stopped
            ckp = os.path.join(self.run_dir, "state_text_partial.json")
            done = []
            if self.a.resume and os.path.exists(ckp) and self._ck_matches(jload(ckp)):
                d = jload(ckp)
                self.S, self.timer.t, self.phase_mem, done = d["S"], d["timer"], d["mem"], d["done"]
                log("resumed partial text state after phases", done)
            for name, fn in [("retrieval", self.phase_retrieval), ("text_baselines", self.phase_text_baselines),
                             ("verify_plans", self.phase_verify_plans), ("text_refine", self.phase_text_refine),
                             ("narration", self.phase_narration)]:
                if name in done:
                    continue
                fn()
                done.append(name)
                jdump({"S": self.S, "timer": self.timer.t, "mem": self.phase_mem, "done": done, **self._ck_sig()}, ckp, indent=None)
            self.release()
            jdump({"S": self.S, "timer": self.timer.t, "mem": self.phase_mem, **self._ck_sig()}, ck, indent=None)
            self.save()   # checkpoint text results before the image stage
        if not self.a.text_only:
            self.phase_images()
            self.phase_audio()
        self.timer.t["total"] = time.time() - t0
        self.complete = True
        self.save()
        log("RUN COMPLETE", self.a.run, f"{(time.time() - t0) / 60:.1f} min")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--configs", default=",".join(MAIN))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bids", default="")
    ap.add_argument("--variant", default="")
    ap.add_argument("--llm", default="qwen2.5-3b")
    ap.add_argument("--llm_batch", type=int, default=8)
    ap.add_argument("--llm_4bit", action="store_true")
    ap.add_argument("--llm_dtype", default="float16")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip_if_complete", action="store_true")
    ap.add_argument("--scene_from_narration", action="store_true", help="post hoc: scene prompts start with the final narration")
    ap.add_argument("--subset", default="")
    ap.add_argument("--reuse_text", default="")
    ap.add_argument("--text_only", action="store_true")
    ap.add_argument("--img", default="sd-turbo")
    ap.add_argument("--img_batch", type=int, default=4)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--kmax", type=int, default=2)
    ap.add_argument("--nli_m", type=int, default=3)
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--n_cand", type=int, default=4)
    ap.add_argument("--n_repair", type=int, default=2)
    ap.add_argument("--n_scene_cand", type=int, default=2)
    ap.add_argument("--tau_el", type=float, default=0.90)
    ap.add_argument("--max_article_tokens", type=int, default=720)
    ap.add_argument("--n_video_showcase", type=int, default=12)
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args(argv)


if __name__ == "__main__":
    Runner(get_args()).run()
