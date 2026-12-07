"""
Build the UniGen-Bench multimodal content-brief benchmark from post-cutoff BBC News articles
(RealTimeData/bbc_news_alltime, LatestEval; Li et al., AAAI 2024).

Outputs (data/benchmark/):
  articles.jsonl   selected target articles (dev/eval split, category, gold text)
  briefs.jsonl     content briefs x (assignment + production instructions) linked to sources
  corpus.jsonl     retrieval corpus of passages (targets + distractor articles)
  manifest.csv     provenance (link, date, section, split) for every article used
  stats.json       benchmark statistics
  robust_*.jsonl   perturbed variants for robustness experiments
"""
from __future__ import annotations
import os, re, json, random, argparse, collections
import pandas as pd
from .common import P, log, jl_write, jdump, split_sentences, word_count, stable_hash, numbers_in

REPO = "RealTimeData/bbc_news_alltime"
MONTHS_DEV = ["2025-04"]
MONTHS_EVAL = ["2025-05", "2025-06"]
CATS = ["science", "technology", "business", "sports", "education", "culture", "environment"]

ENV_KW = ["climate", "emission", "carbon", "pollution", "wildlife", "species", "biodiversity", "flood",
          "drought", "heatwave", "wildfire", "environment", "nature", "conservation", "renewable", "solar",
          "wind farm", "net zero", "plastic", "river", "sewage", "ocean", "forest", "weather", "glacier",
          "energy", "recycling", "habitat", "whale", "bird", "bee", "tree"]
KW = {
    "sports": ["football", "cricket", "tennis", "rugby", "premier league", "olympic", "athlete", "match",
               "championship", "cup final", "goal", "golf", "f1", "formula 1", "boxing", "cyclist", "wimbledon",
               "coach", "squad", "tournament", "season", "striker", "manager"],
    "technology": ["artificial intelligence", " ai ", "app ", "apple", "google", "microsoft", "meta ", "tiktok",
                   "cyber", "hack", "software", "smartphone", "chip", "robot", "online", "social media", "tech",
                   "data", "internet", "openai", "chatgpt", "algorithm"],
    "business": ["company", "shares", "profit", "economy", "inflation", "interest rate", "bank", "retail",
                 "sales", "jobs", "tariff", "trade", "investors", "market", "firm", "price", "ceo", "billion"],
    "education": ["school", "pupil", "teacher", "university", "student", "exam", "ofsted", "college",
                  "education", "tuition", "gcse", "a-level", "classroom", "nursery", "degree"],
    "culture": ["film", "music", "album", "festival", "theatre", "artist", "museum", "exhibition", "book",
                "novel", "singer", "actor", "tv ", "television", "concert", "award", "gallery", "eurovision",
                "band", "series", "drama", "comedy", "art "],
    "science": ["scientist", "research", "study", "space", "nasa", "telescope", "planet", "physics", "dna",
                "fossil", "discovery", "species", "medical", "patients", "health", "disease", "vaccine",
                "cancer", "nhs", "trial", "brain", "drug"],
    "environment": ENV_KW,
}


def section_to_cat(section: str, link: str, text: str) -> str | None:
    s = (section or "").lower()
    l = (link or "").lower()
    t = " " + (text or "").lower() + " "
    if "sport" in s or "/sport/" in l:
        return "sports"
    if "technolog" in s or "/technology" in l:
        return "technology"
    if "business" in s or "/business" in l:
        return "business"
    if "education" in s or "/education" in l or "family" in s:
        return "education"
    if any(k in s for k in ("entertainment", "arts", "culture")) or "/entertainment" in l:
        return "culture"
    if any(k in s for k in ("science", "environment", "climate")) or "/science" in l:
        return "environment" if sum(k in t for k in ENV_KW) >= 1 else "science"
    if "health" in s or "/health" in l:
        return "science"
    return None


def keyword_cat(text: str) -> str | None:
    t = " " + text.lower() + " "
    scores = {c: sum(k in t for k in kws) for c, kws in KW.items()}
    best = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    if ordered[0] >= 3 and ordered[0] - ordered[1] >= 2:
        return best
    return None


def download_months(months: list[str]) -> pd.DataFrame:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_files(REPO, repo_type="dataset")
    dfs = []
    for m in months:
        fs = [f for f in files if f.startswith(m + "/") and f.endswith(".parquet")]
        if not fs:
            log("WARNING no parquet for", m)
        for f in fs:
            lp = hf_hub_download(REPO, f, repo_type="dataset", local_dir=os.path.join(P["raw"], "bbc_news_alltime"))
            d = pd.read_parquet(lp)
            d["month"] = m
            dfs.append(d)
            log("loaded", f, len(d))
    df = pd.concat(dfs, ignore_index=True)
    return df


def clean_content(c: str) -> str:
    c = re.sub(r"\s+", " ", str(c or "")).strip()
    # remove embedded-media boilerplate scraped from BBC pages (video players, external-link notices)
    for pat in [r"This video can ?not be played\.?\s*", r"To play this video you need to enable JavaScript in your browser\.?\s*",
                r"The BBC is not responsible for the content of external sites\.?\s*", r"\bWatch:\s*"]:
        c = re.sub(pat, "", c, flags=re.I)
    c = re.sub(r"\s+", " ", c).strip()
    # remove trailing boilerplate frequently scraped from BBC pages
    for pat in [r"Follow BBC .*$", r"Get in touch.*$", r"Sign up for .*newsletter.*$", r"Listen to the best of BBC.*$",
                r"You can follow .* on (?:X|Twitter|Facebook|Instagram).*$"]:
        c = re.sub(pat, "", c, flags=re.I).strip()
    return c


def make_passages(aid: str, title: str, content: str, max_words: int = 90) -> list[dict]:
    sents = split_sentences(content)
    out, cur = [], []
    for s in sents:
        if cur and word_count(" ".join(cur + [s])) > max_words:
            out.append(" ".join(cur)); cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return [{"pid": f"{aid}_p{j:02d}", "aid": aid, "j": j, "title": title, "text": t} for j, t in enumerate(out)]


def perturb_numbers(text: str, rng: random.Random) -> tuple[str, list[tuple[str, str]]]:
    """Alter every standalone number (not years) to create a contradictory source passage."""
    changes = []

    def rep(m):
        s = m.group(0)
        raw = s.replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            return s
        if 1900 <= v <= 2100 and "." not in raw:
            return s
        nv = v * rng.choice([0.5, 1.6, 2.0, 3.0]) if v >= 4 else v + rng.choice([2, 3, 5])
        nv_s = (f"{nv:.1f}" if "." in raw else str(int(round(nv))))
        if nv_s == raw:
            nv_s = str(int(v) + 7)
        changes.append((raw, nv_s))
        return nv_s
    new = re.sub(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", rep, text)
    return new, changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_eval_per_cat", type=int, default=20)
    ap.add_argument("--n_dev_per_cat", type=int, default=4)
    ap.add_argument("--n_distractor_articles", type=int, default=1200)
    ap.add_argument("--n_robust", type=int, default=42)
    ap.add_argument("--seed", type=int, default=2025)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    df = download_months(MONTHS_DEV + MONTHS_EVAL)
    log("raw rows", len(df), "columns", list(df.columns))
    df["content"] = df["content"].map(clean_content)
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    for col in ("section", "link", "published_date", "authors"):
        if col not in df.columns:
            df[col] = ""
    df["section"] = df["section"].fillna("").astype(str)
    df["link"] = df["link"].fillna("").astype(str)
    df = df.reset_index(drop=True)
    df["wc"] = df["content"].map(word_count)
    df = df.drop_duplicates(subset=["title"]).drop_duplicates(subset=["content"])
    sec_counts = df["section"].value_counts().head(60).to_dict()
    bad = df["link"].str.contains(r"/live/|/videos?/|/av/|/sounds/|/iplayer/", regex=True) | \
        df["title"].str.contains(r"^(?:Watch|Live|In pictures|Quiz|Listen)\b|as it happened|week in pictures", case=False, regex=True)
    df = df[~bad]
    df["aid"] = df.apply(lambda r: "bbc_" + stable_hash(r["link"] + r["title"], 10), axis=1)
    df["cat"] = df.apply(lambda r: section_to_cat(r["section"], r["link"], r["title"] + " " + r["description"]), axis=1)
    kw = [keyword_cat(t + " " + d + " " + c[:600]) for t, d, c in zip(df["title"], df["description"], df["content"])]
    sec = list(df["cat"])
    df["cat_source"] = ["section" if c is not None and c == c else ("keyword" if k is not None else "none") for c, k in zip(sec, kw)]
    df["cat"] = [c if (c is not None and c == c) else k for c, k in zip(sec, kw)]
    ok = (df["wc"].between(250, 1400)) & (df["description"].map(word_count) >= 8) & df["cat"].map(lambda c: isinstance(c, str))
    cand = df[ok].copy()
    log("candidate targets per category:", cand.groupby(["month", "cat"]).size().to_dict())

    sel = []
    for split, months, n in (("dev", MONTHS_DEV, a.n_dev_per_cat), ("eval", MONTHS_EVAL, a.n_eval_per_cat)):
        pool = cand[cand["month"].isin(months)]
        for c in CATS:
            pc = pool[pool["cat"] == c]
            # prefer section-labelled articles
            pc = pc.sort_values("cat_source", key=lambda s: s.map({"section": 0, "keyword": 1}))
            idx = list(pc.index)
            sec_idx = [i for i in idx if pc.loc[i, "cat_source"] == "section"]
            kw_idx = [i for i in idx if pc.loc[i, "cat_source"] != "section"]
            rng.shuffle(sec_idx); rng.shuffle(kw_idx)
            take = (sec_idx + kw_idx)[:n]
            if len(take) < n:
                log(f"WARNING {split}/{c}: only {len(take)} available")
            for i in take:
                r = cand.loc[i]
                sel.append({"aid": r["aid"], "split": split, "cat": c, "cat_source": r["cat_source"],
                            "month": r["month"], "title": r["title"], "description": r["description"],
                            "content": r["content"], "section": r["section"], "link": r["link"],
                            "published_date": str(r.get("published_date", "")), "wc": int(r["wc"])})
    sel_ids = {s["aid"] for s in sel}
    log("selected targets", len(sel), collections.Counter((s["split"], s["cat"]) for s in sel))

    # distractor articles (same months, any section) to make retrieval realistic
    dpool = df[(~df["aid"].isin(sel_ids)) & df["wc"].between(120, 2000)]
    dsel = dpool.sample(n=min(a.n_distractor_articles, len(dpool)), random_state=a.seed)
    corpus = []
    for s in sel:
        corpus += make_passages(s["aid"], s["title"], s["content"])
    for _, r in dsel.iterrows():
        corpus += make_passages(r["aid"], r["title"], r["content"])
    log("corpus passages", len(corpus), "articles", len(sel) + len(dsel))

    briefs = []
    for s in sel:
        briefs.append({
            "bid": "B" + s["aid"][4:], "aid": s["aid"], "split": s["split"], "cat": s["cat"],
            "request": s["description"],
            "production": {"article_words": [250, 350], "headline": True, "summary_sentences": 2,
                           "illustration": "editorial illustration (not photographic)",
                           "narration_seconds": 45, "storyboard_scenes": 3},
            "gold_title": s["title"], "gold_description": s["description"],
            "gold_lead": " ".join(split_sentences(s["content"])[:5]),
            "published_date": s["published_date"],
        })

    os.makedirs(P["bench"], exist_ok=True)
    jl_write(sel, os.path.join(P["bench"], "articles.jsonl"))
    jl_write(briefs, os.path.join(P["bench"], "briefs.jsonl"))
    jl_write(corpus, os.path.join(P["bench"], "corpus.jsonl"))
    man = pd.DataFrame([{k: s[k] for k in ("aid", "split", "cat", "cat_source", "month", "published_date", "section", "link", "title", "wc")} for s in sel])
    man.to_csv(os.path.join(P["bench"], "manifest.csv"), index=False, encoding="utf-8")
    dman = dsel[["aid", "month", "section", "link", "title", "wc"]].copy(); dman["role"] = "distractor"
    dman.to_csv(os.path.join(P["bench"], "manifest_distractors.csv"), index=False, encoding="utf-8")

    # ---------------- robustness variants (eval subset, stratified by category)
    ev = [b for b in briefs if b["split"] == "eval"]
    by = collections.defaultdict(list)
    for b in ev:
        by[b["cat"]].append(b)
    rsub = []
    per = max(1, a.n_robust // len(CATS))
    for c in CATS:
        rsub += by[c][:per]
    rids = [b["bid"] for b in rsub]
    art = {s["aid"]: s for s in sel}
    variants = {"incomplete": [], "contradictory": [], "ambiguous": [], "limited": []}
    for b in rsub:
        gold_p = [p for p in corpus if p["aid"] == b["aid"]]
        # (i) incomplete sources: remove every second gold passage (50%) from the corpus for this brief
        drop = [p["pid"] for p in gold_p[1::2]]
        variants["incomplete"].append({"bid": b["bid"], "exclude_pids": drop})
        # (ii) contradictory sources: add a conflicting copy of the most number-rich gold passages
        rich = sorted(gold_p, key=lambda p: -len(numbers_in(p["text"])))[:2]
        adds = []
        for p in rich:
            nt, ch = perturb_numbers(p["text"], rng)
            if ch:
                adds.append({"pid": p["pid"] + "_conflict", "aid": b["aid"] + "_conflict", "j": p["j"], "title": p["title"],
                             "text": nt, "changes": ch})
        variants["contradictory"].append({"bid": b["bid"], "add_passages": adds})
        # (iii) ambiguous request: only the category and four title keywords
        kws = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", b["gold_title"]) if len(w) > 3][:4]
        variants["ambiguous"].append({"bid": b["bid"], "request": f"A {b['cat']} story about " + ", ".join(kws).lower() + "."})
        # (iv) limited context: retrieval depth 2
        variants["limited"].append({"bid": b["bid"], "k": 2})
    for k, v in variants.items():
        jl_write(v, os.path.join(P["bench"], f"robust_{k}.jsonl"))

    stats = {
        "source": REPO, "months_dev": MONTHS_DEV, "months_eval": MONTHS_EVAL,
        "raw_rows": int(len(df)), "top_sections": sec_counts,
        "n_targets": len(sel), "n_distractor_articles": int(len(dsel)), "n_passages": len(corpus),
        "by_split_cat": {f"{k[0]}|{k[1]}": v for k, v in collections.Counter((s["split"], s["cat"]) for s in sel).items()},
        "cat_source": dict(collections.Counter(s["cat_source"] for s in sel)),
        "target_words_mean": float(pd.Series([s["wc"] for s in sel]).mean()),
        "target_words_sd": float(pd.Series([s["wc"] for s in sel]).std()),
        "request_words_mean": float(pd.Series([word_count(b["request"]) for b in briefs]).mean()),
        "passages_per_target_mean": float(pd.Series([sum(1 for p in corpus if p["aid"] == s["aid"]) for s in sel]).mean()),
        "robust_subset": rids,
        "date_range": [min(s["published_date"] for s in sel), max(s["published_date"] for s in sel)],
    }
    jdump(stats, os.path.join(P["bench"], "stats.json"))
    log("DONE", json.dumps({k: stats[k] for k in ("n_targets", "n_passages", "by_split_cat")}, indent=0))


if __name__ == "__main__":
    main()
