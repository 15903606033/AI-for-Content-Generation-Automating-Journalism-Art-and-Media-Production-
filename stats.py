"""Statistical analysis: paired non-parametric tests with Holm correction, cluster bootstrap CIs, effect sizes,
Friedman omnibus tests, linear mixed-effects models (brief random intercept) and claim-level GEE."""
from __future__ import annotations
import os, json, argparse, warnings
import numpy as np
import pandas as pd
from scipy import stats as ss
from .common import P, log, jdump

warnings.filterwarnings("ignore")
PRIMARY = ["support_rate", "unsupported_rate", "contradiction_rate", "MCI", "img_sig_gen_cal", "narr_article_cal",
           "scene_narr_cal", "narr_consistency_rate", "numeric_precision", "entity_precision"]
SECONDARY = ["coverage_gold_lead", "citation_precision", "semantic_relevance", "headline_rouge1", "headline_bertscore",
             "img_sig_gold", "img_r1", "img_mrr", "img_blip_itm", "img_clipscore", "img_aesthetic", "img_illus",
             "scene_align_acc", "narr_wer", "narr_fact_rate", "article_words", "flesch", "latency_s", "cost_n_images",
             "cost_tok_out", "abstain"]
LOWER_BETTER = {"unsupported_rate", "contradiction_rate", "narr_wer", "latency_s", "cost_n_images", "cost_tok_out", "abstain"}


def boot_ci(x, n=10000, seed=0, fn=np.mean):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    b = fn(x[idx], axis=1)
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def paired(df, metric, a, b):
    """a - b on briefs present in both (complete pairs)."""
    x = df[df.cfg == a].set_index("bid")[metric]
    y = df[df.cfg == b].set_index("bid")[metric]
    j = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna()
    d = (j["a"] - j["b"]).values
    res = {"metric": metric, "A": a, "B": b, "n": len(d), "mean_A": float(j["a"].mean()) if len(j) else np.nan,
           "mean_B": float(j["b"].mean()) if len(j) else np.nan, "mean_diff": float(d.mean()) if len(d) else np.nan,
           "median_diff": float(np.median(d)) if len(d) else np.nan}
    res["ci_low"], res["ci_high"] = boot_ci(d)
    if len(d) >= 5 and np.any(d != 0):
        try:
            w = ss.wilcoxon(j["a"], j["b"], zero_method="wilcox", alternative="two-sided")
            res["wilcoxon_W"], res["p"] = float(w.statistic), float(w.pvalue)
        except Exception:
            res["wilcoxon_W"], res["p"] = np.nan, np.nan
        nz = d[d != 0]
        rk = ss.rankdata(np.abs(nz))
        res["rank_biserial"] = float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())
        res["cohens_dz"] = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan
        res["share_A_better"] = float(np.mean(d < 0) if metric in LOWER_BETTER else np.mean(d > 0))
    else:
        res.update(wilcoxon_W=np.nan, p=np.nan, rank_biserial=np.nan, cohens_dz=np.nan, share_A_better=np.nan)
    return res


def describe(df, metrics, cfgs):
    rows = []
    for c in cfgs:
        d = df[df.cfg == c]
        for m in metrics:
            if m not in d:
                continue
            x = d[m].astype(float)
            lo, hi = boot_ci(x.values)
            rows.append({"cfg": c, "metric": m, "n": int(x.notna().sum()), "mean": x.mean(), "sd": x.std(), "median": x.median(),
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default="C4")
    ap.add_argument("--baselines", default="C1,C2,C3,C3SR")
    ap.add_argument("--ablations", default="A_noret,A_noshared,A_nofact,A_noxmodal,A_norefine,A_nocal")
    a = ap.parse_args()
    d = os.path.join(P["res"], a.run)
    df = pd.read_csv(os.path.join(d, "items.csv"))
    cfgs = list(dict.fromkeys(df.cfg))
    metrics = [m for m in PRIMARY + SECONDARY if m in df.columns]
    describe(df, metrics, cfgs).to_csv(os.path.join(d, "stats_descriptive.csv"), index=False)
    out = {}
    for fam, others in (("baselines", a.baselines.split(",")), ("ablations", a.ablations.split(","))):
        others = [o for o in others if o in cfgs]
        if a.ref not in cfgs or not others:
            continue
        res = [paired(df, m, a.ref, o) for m in metrics for o in others]
        r = pd.DataFrame(res)
        prim = r.metric.isin(PRIMARY)
        r["p_holm"] = np.nan
        r.loc[prim, "p_holm"] = holm(r.loc[prim, "p"].values)
        r.loc[~prim, "p_holm"] = holm(r.loc[~prim, "p"].values)
        r["family"] = np.where(prim, "primary", "secondary")
        r.to_csv(os.path.join(d, f"stats_paired_{fam}.csv"), index=False)
        out[fam] = len(r)
    # Friedman omnibus over main configurations
    main_cfgs = [c for c in ["C1", "C2", "C3", "C3SR", a.ref] if c in cfgs]
    fr = []
    for m in metrics:
        piv = df[df.cfg.isin(main_cfgs)].pivot_table(index="bid", columns="cfg", values=m).dropna()
        if len(piv) >= 5 and piv.shape[1] >= 3:
            try:
                s = ss.friedmanchisquare(*[piv[c].values for c in piv.columns])
                fr.append({"metric": m, "n": len(piv), "k": piv.shape[1], "chi2": s.statistic, "p": s.pvalue,
                           "kendall_W": s.statistic / (len(piv) * (piv.shape[1] - 1))})
            except Exception:
                pass
    fr = pd.DataFrame(fr)
    if len(fr):
        fr["p_holm"] = holm(fr.p.values)
    fr.to_csv(os.path.join(d, "stats_friedman.csv"), index=False)
    # mixed-effects models (random intercept per brief; category fixed effect)
    mm = []
    try:
        import statsmodels.formula.api as smf
        sub = df[df.cfg.isin(main_cfgs)].copy()
        for m in ["support_rate", "MCI", "img_sig_gen_cal", "narr_article_cal", "narr_consistency_rate"]:
            if m not in sub:
                continue
            s2 = sub[["bid", "cfg", "cat", m]].dropna()
            if s2.bid.nunique() < 10:
                continue
            fit = smf.mixedlm(f"{m} ~ C(cfg, Treatment('{a.ref}')) + C(cat)", s2, groups=s2["bid"]).fit(reml=True)
            for k, v in fit.params.items():
                if "cfg" in k:
                    ci = fit.conf_int().loc[k]
                    mm.append({"metric": m, "term": k, "coef": v, "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues[k],
                               "group_var": float(fit.cov_re.iloc[0, 0]), "n_obs": int(fit.nobs)})
    except Exception as e:
        log("mixedlm failed", repr(e))
    pd.DataFrame(mm).to_csv(os.path.join(d, "stats_mixedlm.csv"), index=False)
    # claim-level GEE (claims nested in briefs)
    ge = []
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        cl = pd.read_csv(os.path.join(d, "claims.csv"))
        cl = cl[(cl.kind == "text") & cl.cfg.isin(main_cfgs)].copy()
        cl["sup"] = (cl.label == "supported").astype(int)
        if len(cl) > 50:
            fit = smf.gee(f"sup ~ C(cfg, Treatment('{a.ref}'))", groups="bid", data=cl, family=sm.families.Binomial(),
                          cov_struct=sm.cov_struct.Exchangeable()).fit()
            ci = fit.conf_int()
            for k, v in fit.params.items():
                if "cfg" in k:
                    ge.append({"term": k, "log_or": v, "OR": np.exp(v), "OR_low": np.exp(ci.loc[k, 0]), "OR_high": np.exp(ci.loc[k, 1]),
                               "p": fit.pvalues[k], "n_claims": len(cl), "n_briefs": cl.bid.nunique()})
    except Exception as e:
        log("GEE failed", repr(e))
    pd.DataFrame(ge).to_csv(os.path.join(d, "stats_gee_claims.csv"), index=False)
    # category breakdown
    cat = df.groupby(["cat", "cfg"])[[m for m in ["support_rate", "MCI", "img_sig_gen_cal", "narr_article_cal"] if m in df]].mean().reset_index()
    cat.to_csv(os.path.join(d, "stats_by_category.csv"), index=False)
    jdump(out, os.path.join(d, "stats_meta.json"))
    log("stats done", a.run)


if __name__ == "__main__":
    main()
