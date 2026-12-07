"""Predefined, rule-based selection of qualitative and failure examples (no manual cherry-picking)."""
from __future__ import annotations
import os, re, argparse, textwrap
import numpy as np
import pandas as pd
from .common import MODELS, FAKE, P, jdump, jload, strip_cites


def nearest(df, col, target):
    d = df.dropna(subset=[col])
    return d.iloc[(d[col] - target).abs().argsort()].iloc[0]


DISPLAY_CFGS = ("C1", "C2", "C3", "C4")


def names_a_person(run: str, bid: str) -> bool:
    """True if any displayed image prompt (hero or scene, C1-C4) contains the name of a person entity of the brief.

    Persons are the entities typed 'person' in the C3/C4 plans; full names and surnames are matched as words.
    Such briefs are not used as displayed examples, to avoid showing synthetic likenesses of real people."""
    names = set()
    for c in ("C3", "C4"):
        p = os.path.join(P["out"], run, c, "items", f"{bid}.json")
        if os.path.exists(p):
            for e in (jload(p).get("z") or {}).get("entities", []) or []:
                if isinstance(e, dict) and str(e.get("type", "")).lower() == "person" and e.get("name"):
                    n = str(e["name"]).strip()
                    names.add(n.lower())
                    parts = [t for t in re.split(r"\s+", n) if len(t) > 2]
                    if len(parts) > 1:
                        names.add(parts[-1].lower())
    if not names:
        return False
    texts = []
    for c in DISPLAY_CFGS:
        p = os.path.join(P["out"], run, c, "items", f"{bid}.json")
        if not os.path.exists(p):
            continue
        it = jload(p)
        texts.append(it.get("hero_prompt") or "")
        for H in it.get("hero", []):
            texts += [cd.get("prompt", "") for cd in H.get("cands", [])]
        texts += [sc.get("img_prompt", "") for sc in it.get("scenes", [])]
    blob = " ".join(texts).lower()
    return any(re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", blob) for n in names)


def display_texts(run: str, bid: str) -> list[str]:
    """All text shown in a visual example: headlines and image prompts of C1-C4, and the C4 narration."""
    out = []
    for c in DISPLAY_CFGS:
        p = os.path.join(P["out"], run, c, "items", f"{bid}.json")
        if not os.path.exists(p):
            continue
        it = jload(p)
        out.append(it.get("pkg", {}).get("headline", ""))
        out.append(it.get("hero_prompt") or "")
        out += [sc.get("img_prompt", "") for sc in it.get("scenes", [])]
        if c == "C4":
            out += [sc.get("narration", "") for sc in it.get("scenes", [])]
    return [t for t in out if t]


def ner_person_briefs(run: str, bids: list[str]) -> set[str]:
    """Briefs whose displayed texts contain a person name according to the BERT-base-NER evaluator (PER, score >= 0.6).

    Display filter only: it decides which briefs may be shown as visual examples and affects no metric."""
    if FAKE:
        return set()
    from transformers import pipeline
    nerp = pipeline("ner", model=MODELS["ner"], aggregation_strategy="simple", device=0)
    hit = set()
    for b in bids:
        texts = display_texts(run, b)
        for r in nerp(texts, batch_size=16):
            if any(e["entity_group"] == "PER" and e["score"] >= 0.6 for e in r):
                hit.add(b)
                break
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(P["res"], a.run, "items.csv"))
    c4 = df[df.cfg == "C4"].copy()
    sel = {"rules": {}}
    ex_plan = {b for b in c4.bid.unique() if names_a_person(a.run, b)}
    ex_ner = ner_person_briefs(a.run, sorted(c4.bid.unique()))
    excl = sorted(ex_plan | ex_ner)
    sel["excluded_person_names"] = excl
    sel["rules"]["exclusion"] = ("briefs whose displayed texts (C1-C4 headlines and image prompts, C4 narration) name a person, "
                                 "according to the plan's person entities or the BERT-base-NER evaluator, are not used as visual examples "
                                 f"({len(excl)} of {c4.bid.nunique()} briefs; plan rule {len(ex_plan)}, NER {len(ex_ner)})")
    c4_all = c4
    c4 = c4[~c4.bid.isin(excl)].copy()
    # (1) qualitative comparison: per category (science, sports, culture) the brief whose C4 MCI is closest to the category median
    q = []
    for cat in ["science", "sports", "culture"]:
        d = c4[c4.cat == cat]
        if len(d):
            q.append(nearest(d, "MCI", d.MCI.median()).bid)
    sel["qualitative"] = q
    sel["rules"]["qualitative"] = "per category (science, sports, culture): brief whose C4 MCI is closest to the category median"
    # (2) storyboard example: brief closest to the overall C4 medians of support rate and MCI (sum of rank distances)
    d = c4.dropna(subset=["support_rate", "MCI"]).copy()
    d["dist"] = (d.support_rate.rank(pct=True) - 0.5).abs() + (d.MCI.rank(pct=True) - 0.5).abs()
    sel["storyboard"] = d.sort_values("dist").iloc[0].bid
    sel["rules"]["storyboard"] = "C4 brief closest to the median of both supported-claim rate and MCI"
    # (3) failure cases
    fails = {}
    fails["lowest_support"] = c4_all.sort_values("support_rate").iloc[0].bid
    fails["lowest_image_alignment"] = c4.sort_values("img_sig_gen_cal").iloc[0].bid if "img_sig_gen_cal" in c4 else None
    fails["highest_narration_wer"] = c4_all.sort_values("narr_wer", ascending=False).iloc[0].bid if "narr_wer" in c4_all else None
    fails["most_removed_claims"] = c4_all.sort_values("removed_claims", ascending=False).iloc[0].bid
    sel["failures"] = fails
    sel["rules"]["failures"] = ("C4 briefs with the minimum supported-claim rate, minimum illustration-article calibrated alignment "
                                "(among briefs without person names in image prompts), maximum narration WER, maximum number of removed claims")
    jdump(sel, os.path.join(P["res"], a.run, "selected_examples.json"))
    # failure dossier (text) for the supplementary material
    lines = ["# Failure-case dossier (rule-based selection)\n"]
    for k, bid in fails.items():
        if bid is None:
            continue
        it = jload(os.path.join(P["out"], a.run, "C4", "items", f"{bid}.json"))
        r = c4_all[c4_all.bid == bid].iloc[0]
        lines.append(f"\n## {k}: {bid} ({it['cat']})\n")
        lines.append(f"Request: {it['request']}\n")
        lines.append(f"Headline: {strip_cites(it['pkg']['headline'])}\n")
        lines.append(f"Supported-claim rate {r.support_rate:.2f}; MCI {r.get('MCI', np.nan):.2f}; removed claims {int(r.removed_claims)}; WER {r.get('narr_wer', np.nan):.2f}\n")
        if it.get("removed_claims"):
            lines.append("Removed (unsupported after refinement):\n")
            for rc in it["removed_claims"][:6]:
                lines.append(f"- [{rc['label']}] {strip_cites(rc['claim'])}\n")
        lines.append(f"Illustration prompt: {it['hero'][0]['cands'][it['hero'][0]['sel']]['prompt']}\n")
        miss = it['hero'][0].get('missing')
        if miss:
            lines.append(f"Elements below threshold before repair: {', '.join(miss)}\n")
    with open(os.path.join(P["res"], a.run, "failure_dossier.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(sel)


if __name__ == "__main__":
    main()
