"""Generate manuscript tables (Markdown pipe tables) directly from preserved result files."""
from __future__ import annotations
import os, json, argparse
import numpy as np
import pandas as pd
from .common import P, jload

MAIN = ["C1", "C2", "C3", "C3SR", "C4"]
NAME = {"C1": "C1 Independent", "C2": "C2 Sequential", "C3": "C3 Shared plan", "C3SR": "C3+SR Self-refine", "C4": "C4 UniGen-Media",
        "A_noret": "w/o retrieval", "A_noshared": "w/o shared conditioning", "A_nofact": "w/o factual verification",
        "A_noxmodal": "w/o cross-modal verification", "A_norefine": "w/o adaptive refinement", "A_nocal": "w/o calibration"}


def ci(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def cell(df, c, m, dec=3, with_ci=True):
    x = df[df.cfg == c][m].astype(float) if m in df else pd.Series(dtype=float)
    if x.notna().sum() == 0:
        return "–"
    mu = x.mean()
    if not with_ci:
        return f"{mu:.{dec}f}"
    lo, hi = ci(x.values)
    return f"{mu:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"


def table(df, cfgs, cols, with_ci=True):
    head = "| Configuration | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    rows = [head, sep]
    for c in cfgs:
        if c not in set(df.cfg):
            continue
        vals = [cell(df, c, m, dec, with_ci) for m, _, dec in cols]
        nm = NAME.get(c, c)
        rows.append(f"| {'**' + nm + '**' if c == 'C4' else nm} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--rob", default="rob_incomplete,rob_contradictory,rob_ambiguous,rob_limited")
    ap.add_argument("--gen", default="gen_granite,gen_sd15")
    a = ap.parse_args()
    d = os.path.join(P["res"], a.run)
    df = pd.read_csv(os.path.join(d, "items.csv"))
    out = {}
    out["T5_journalism"] = table(df, MAIN, [("support_rate", "Supported-claim rate ↑", 3), ("contradiction_rate", "Contradiction rate ↓", 3),
                                            ("numeric_precision", "Numeric precision ↑", 3), ("entity_precision", "Entity precision ↑", 3),
                                            ("citation_precision", "Citation precision ↑", 3), ("coverage_gold_lead", "Lead coverage ↑", 3)])
    out["T5b_journalism_secondary"] = table(df, MAIN, [("headline_rouge1", "Headline ROUGE-1", 3), ("headline_rougeL", "Headline ROUGE-L", 3),
                                                       ("headline_bertscore", "Headline BERTScore", 3), ("semantic_relevance", "Sem. relevance", 3),
                                                       ("flesch", "Flesch", 1), ("article_words", "Words", 0), ("abstain", "Abstention", 3)], with_ci=False)
    out["T6_visual"] = table(df, MAIN, [("img_sig_gold", "SigLIP (gold)", 3), ("img_sig_gen_cal", "Illustr.–article (cal.) ↑", 3),
                                        ("img_r1", "Retrieval R@1 ↑", 3), ("img_mrr", "MRR ↑", 3), ("img_blip_itm", "BLIP-ITM ↑", 3),
                                        ("img_clipscore", "CLIPScore ↑", 3), ("img_aesthetic", "Aesthetic", 2), ("img_illus", "Illustration style ↑", 3),
                                        ("img_seed_diversity", "Seed diversity", 3)], with_ci=False)
    out["T7_multimedia"] = table(df, MAIN, [("narr_fact_rate", "Narration factual ↑", 3), ("narr_consistency_rate", "Narration–article support ↑", 3),
                                            ("narr_article_cal", "Narration–article (cal.) ↑", 3), ("scene_align_acc", "Scene alignment acc. ↑", 3),
                                            ("scene_narr_cal", "Scene–narration (cal.) ↑", 3), ("narr_wer", "Narration WER ↓", 3), ("MCI", "MCI ↑", 3)])
    abl = ["C4", "A_noret", "A_noshared", "A_nofact", "A_noxmodal", "A_norefine", "A_nocal"]
    out["T8_ablation"] = table(df, abl, [("support_rate", "Supported-claim rate", 3), ("numeric_precision", "Numeric prec.", 3),
                                         ("img_sig_gen_cal", "Illustr.–article (cal.)", 3), ("narr_consistency_rate", "Narr.–article support", 3),
                                         ("MCI", "MCI", 3), ("latency_s", "GPU time (s)", 1)], with_ci=False)
    # efficiency
    eff_cols = [("latency_s", "GPU time per brief (s)", 1), ("cost_llm_s", "LLM (s)", 1), ("cost_nli_s", "NLI (s)", 1), ("cost_img_s", "Images (s)", 1),
                ("cost_tts_s", "TTS (s)", 1), ("cost_tok_out", "Output tokens", 0), ("cost_llm_calls", "LLM calls", 1),
                ("cost_n_images", "Images generated", 1), ("text_iters", "Text refinement rounds", 2)]
    out["T10_efficiency"] = table(df, MAIN + ["A_norefine"], eff_cols, with_ci=False)
    meta = jload(os.path.join(P["out"], a.run, "run_meta.json")) if os.path.exists(os.path.join(P["out"], a.run, "run_meta.json")) else {}
    out["_phase_mem_gb"] = json.dumps(meta.get("phase_mem_gb", {}))
    out["_timer"] = json.dumps({k: round(v, 1) for k, v in meta.get("timer", {}).items()})
    # statistics
    p = os.path.join(d, "stats_paired_baselines.csv")
    if os.path.exists(p):
        st = pd.read_csv(p)
        st = st[st.family == "primary"]
        rows = ["| Metric | Comparison | n | Δ mean (C4 − baseline) [95% CI] | Wilcoxon p (Holm) | r_rb | d_z |", "|---|---|---|---|---|---|---|"]
        for _, r in st.iterrows():
            ph = r.p_holm
            pstr = "–" if pd.isna(ph) else (f"{ph:.2e}" if ph < 0.001 else f"{ph:.3f}")
            rows.append(f"| {r.metric} | C4 vs {r.B} | {int(r.n)} | {r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {pstr} | {r.rank_biserial:+.2f} | {r.cohens_dz:+.2f} |")
        out["T11_stats"] = "\n".join(rows)
    g = os.path.join(d, "stats_gee_claims.csv")
    if os.path.exists(g) and os.path.getsize(g) > 2:
        ge = pd.read_csv(g)
        if len(ge):
            out["T11b_gee"] = "\n".join(["| Term | OR (vs C4) | 95% CI | p |", "|---|---|---|---|"] +
                                        [f"| {r.term} | {r.OR:.3f} | [{r.OR_low:.3f}, {r.OR_high:.3f}] | {r.p:.2e} |" for _, r in ge.iterrows()])
    m = os.path.join(d, "stats_mixedlm.csv")
    if os.path.exists(m) and os.path.getsize(m) > 2:
        mm = pd.read_csv(m)
        if len(mm):
            out["T11c_mixed"] = "\n".join(["| Outcome | Term | Coef. | 95% CI | p |", "|---|---|---|---|---|"] +
                                          [f"| {r.metric} | {r.term} | {r.coef:+.3f} | [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.p:.2e} |" for _, r in mm.iterrows()])
    # robustness (C3 vs C4 per condition, clean = main restricted to the robust subset)
    stats = jload(os.path.join(P["bench"], "stats.json"))
    sub = set(stats["robust_subset"])
    rob_rows = ["| Condition | Config | Supported-claim rate | Contradiction rate | Numeric prec. | MCI | Conflict numbers used | Abstention |", "|---|---|---|---|---|---|---|---|"]
    clean = df[df.bid.isin(sub)]
    conds = [("clean", clean)] + [(r.replace("rob_", ""), pd.read_csv(os.path.join(P["res"], r, "items.csv"))) for r in a.rob.split(",")
                                  if os.path.exists(os.path.join(P["res"], r, "items.csv"))]
    for name, x in conds:
        for c in ["C3", "C4"]:
            y = x[x.cfg == c]
            if not len(y):
                continue
            f = lambda m, dec=3: (f"{y[m].mean():.{dec}f}" if m in y and y[m].notna().any() else "–")
            rob_rows.append(f"| {name} | {c} | {f('support_rate')} | {f('contradiction_rate')} | {f('numeric_precision')} | {f('MCI')} | {f('conflict_numbers_used', 2)} | {f('abstain')} |")
    out["T9_robustness"] = "\n".join(rob_rows)
    gen_rows = ["| Setting | Config | Supported-claim rate | Numeric prec. | Illustr.–article (cal.) | Narr.–article support | MCI |", "|---|---|---|---|---|---|---|"]
    settings = [("Qwen2.5-3B + SD-Turbo", clean)] + [(r, pd.read_csv(os.path.join(P["res"], r, "items.csv"))) for r in a.gen.split(",")
                                                       if os.path.exists(os.path.join(P["res"], r, "items.csv"))]
    lab = {"gen_granite": "Granite-3.3-2B + SD-Turbo", "gen_sd15": "Qwen2.5-3B + SD v1.5"}
    for name, x in settings:
        for c in ["C1", "C2", "C3", "C4"]:
            y = x[x.cfg == c]
            if not len(y):
                continue
            f = lambda m: (f"{y[m].mean():.3f}" if m in y and y[m].notna().any() else "–")
            gen_rows.append(f"| {lab.get(name, name)} | {c} | {f('support_rate')} | {f('numeric_precision')} | {f('img_sig_gen_cal')} | {f('narr_consistency_rate')} | {f('MCI')} |")
    out["T12_generalization"] = "\n".join(gen_rows)
    with open(os.path.join(d, "manuscript_tables.md"), "w", encoding="utf-8") as fh:
        for k, v in out.items():
            fh.write(f"\n## {k}\n\n{v}\n")
    print("tables written:", list(out))


if __name__ == "__main__":
    main()
