"""Publication figures from preserved results (results/<run>/*.csv).  Vector PDF/SVG + 300-dpi PNG."""
from __future__ import annotations
import os, sys, glob, json, argparse, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import P, jload, jl_read, strip_cites

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# validated categorical order (proposed method in slot 1); see dataviz reference palette
COL = {"C4": "#257de0", "C1": "#f47230", "C2": "#00b894", "C3": "#f2a600", "C3SR": "#ee7fac", "other": "#8a8a8a"}
LAB = {"C1": "C1 Independent", "C2": "C2 Sequential", "C3": "C3 Shared plan", "C3SR": "C3+SR Self-refine", "C4": "C4 UniGen-Media",
       "A_noret": "w/o retrieval", "A_noshared": "w/o shared conditioning", "A_nofact": "w/o factual verification",
       "A_noxmodal": "w/o cross-modal verification", "A_norefine": "w/o adaptive refinement", "A_nocal": "w/o calibration"}
SHORT = {"C1": "C1", "C2": "C2", "C3": "C3", "C3SR": "C3+SR", "C4": "C4"}
MAIN = ["C1", "C2", "C3", "C3SR", "C4"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "legend.frameon": False})


def save(fig, name):
    os.makedirs(P["fig"], exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(P["fig"], f"{name}.{ext}"), bbox_inches="tight")
    fig.savefig(os.path.join(P["fig"], f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def ci(x, n=5000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def bars(ax, df, metric, cfgs, title, ylab, fmt="{:.2f}", ylim=None):
    xs = np.arange(len(cfgs))
    for i, c in enumerate(cfgs):
        v = df[df.cfg == c][metric].astype(float)
        m = v.mean(); lo, hi = ci(v.values)
        ax.bar(i, m, width=0.62, color=COL.get(c, COL["other"]), edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.9, capsize=2.5, zorder=3)
        ax.text(i, hi + (ax.get_ylim()[1] if ylim is None else ylim[1]) * 0.0, fmt.format(m), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(xs, [SHORT.get(c, c) for c in cfgs])
    ax.set_title(title, loc="left"); ax.set_ylabel(ylab)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)


def fig_factual(df, claims, out="fig07_factual_reliability"):
    cfgs = [c for c in MAIN if c in set(df.cfg)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    cl = claims[(claims.kind == "text") & claims.cfg.isin(cfgs)]
    # per-brief shares first, then averaged (brief = unit)
    shares = cl.groupby(["cfg", "bid"]).label.value_counts(normalize=True).unstack(fill_value=0).groupby("cfg").mean()
    bottom = np.zeros(len(cfgs))
    shades = {"supported": "#257de0", "unsupported": "#b6d5f8", "contradicted": "#ec4647"}
    for lab in ["supported", "unsupported", "contradicted"]:
        vals = np.array([shares.loc[c, lab] if lab in shares.columns and c in shares.index else 0 for c in cfgs])
        ax.bar(range(len(cfgs)), vals, bottom=bottom, color=shades[lab], edgecolor="white", linewidth=1.0, label=lab, width=0.62)
        for i, v in enumerate(vals):
            if v > 0.06:
                ax.text(i, bottom[i] + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color="white" if lab != "unsupported" else INK)
        bottom += vals
    ax.set_xticks(range(len(cfgs)), [SHORT[c] for c in cfgs]); ax.set_ylim(0, 1.0)
    ax.set_title("(a) Claim labels (MiniCheck / BART-MNLI)", loc="left"); ax.set_ylabel("share of claims (per-brief mean)")
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    bars(axes[1], df, "numeric_precision", cfgs, "(b) Numeric precision", "share of numbers in sources", ylim=(0, 1.08))
    bars(axes[2], df, "entity_precision", cfgs, "(c) Entity precision", "share of entities in sources", ylim=(0, 1.08))
    fig.tight_layout(); save(fig, out)


def fig_consistency(df, out="fig06_crossmodal_consistency"):
    cfgs = [c for c in MAIN if c in set(df.cfg)]
    mets = [("img_sig_gen_cal", "(a) Illustration–article"), ("narr_article_cal", "(b) Narration–article"),
            ("scene_narr_cal", "(c) Scene–narration"), ("MCI", "(d) Multimodal Consistency Index")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, (m, t) in zip(axes, mets):
        if m in df:
            bars(ax, df, m, cfgs, t, "calibrated score (0.5 = chance)" if ax is axes[0] else "", ylim=(0.4, 1.05))
            ax.axhline(0.5, color=INK2, lw=0.7, ls=":")
    fig.tight_layout(); save(fig, out)


def fig_ablation(stats_abl, out="fig08_ablation"):
    keep = ["support_rate", "numeric_precision", "MCI", "img_sig_gen_cal", "narr_consistency_rate", "latency_s"]
    names = {"support_rate": "Supported-claim rate", "numeric_precision": "Numeric precision", "MCI": "MCI",
             "img_sig_gen_cal": "Illustration–article", "narr_consistency_rate": "Narration–article support", "latency_s": "Latency (s)"}
    r = stats_abl[stats_abl.metric.isin(keep)].copy()
    abls = list(dict.fromkeys(r.B))
    fig, axes = plt.subplots(1, len(keep), figsize=(7.2, 2.6), sharey=True)
    for ax, m in zip(axes, keep):
        s = r[r.metric == m].set_index("B").reindex(abls)
        d = -s.mean_diff.values  # ablation minus C4
        lo, hi = -s.ci_high.values, -s.ci_low.values
        y = np.arange(len(abls))
        ax.axvline(0, color=INK2, lw=0.7)
        ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="o", ms=4, color="#257de0", ecolor=INK2, lw=0.9, capsize=2)
        ax.set_title(names[m], fontsize=7.2, loc="left")
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.5)
    axes[0].set_yticks(np.arange(len(abls)), [LAB.get(a, a) for a in abls]); axes[0].invert_yaxis()
    fig.supxlabel("difference: ablation − C4 (mean, 95% bootstrap CI)", fontsize=7.5, color=INK)
    fig.tight_layout(); save(fig, out)


def fig_sensitivity(df_main, lam, krows, out="fig09_sensitivity"):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    c4 = df_main[df_main.cfg == "C4"]
    ks = [k for k in range(4) if f"kver{k}_support_rate" in c4]
    if ks:
        m = [c4[f"kver{k}_support_rate"].mean() for k in ks]
        cis = [ci(c4[f"kver{k}_support_rate"].values) for k in ks]
        ax.plot(ks, m, "-o", color="#257de0", lw=2, ms=5)
        ax.fill_between(ks, [c[0] for c in cis], [c[1] for c in cis], color="#257de0", alpha=0.15, lw=0)
        ax.set_xticks(ks); ax.set_xlabel("maximum refinement rounds K_max"); ax.set_ylabel("supported-claim rate")
    ax.set_title("(a) Refinement budget", loc="left"); ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax = axes[1]
    if krows is not None and len(krows):
        for c, g in krows.groupby("cfg"):
            g = g.sort_values("k")
            ax.plot(g.k, g.support_rate, "-o", color=COL.get(c, COL["other"]), lw=2, ms=4, label=SHORT.get(c, c))
        ax.set_xlabel("retrieval depth k"); ax.set_ylabel("supported-claim rate"); ax.legend(fontsize=6.5)
    ax.set_title("(b) Retrieval depth", loc="left"); ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax = axes[2]
    if lam is not None and len(lam):
        sub = lam[lam.lambda_c == 0.05].pivot_table(index="lambda_q", columns="lambda_s", values="sig_gold_cal")
        im = ax.imshow(sub.values, cmap="Blues", aspect="auto", origin="lower")
        ax.set_xticks(range(sub.shape[1]), [f"{v:g}" for v in sub.columns]); ax.set_yticks(range(sub.shape[0]), [f"{v:g}" for v in sub.index])
        ax.set_xlabel("λ_s (alignment weight)"); ax.set_ylabel("λ_q (quality weight)")
        for i in range(sub.shape[0]):
            for j in range(sub.shape[1]):
                ax.text(j, i, f"{sub.values[i, j]:.3f}", ha="center", va="center", fontsize=5.4, color="white" if sub.values[i, j] > np.nanmean(sub.values) else INK)
        ax.spines[:].set_visible(False)
    ax.set_title("(c) Selection weights (SigLIP-gold, cal.)", loc="left")
    fig.tight_layout(); save(fig, out)


def fig_tradeoff(df, out="fig10_quality_efficiency"):
    cfgs = [c for c in list(LAB) if c in set(df.cfg)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, m, yl in ((axes[0], "support_rate", "supported-claim rate"), (axes[1], "MCI", "Multimodal Consistency Index")):
        for c in cfgs:
            d = df[df.cfg == c]
            x, y = d.latency_s.mean(), d[m].mean()
            main = c in MAIN
            ax.scatter(x, y, s=46 if main else 26, color=COL.get(c, COL["other"]), edgecolor="white", linewidth=1.5, zorder=3, marker="o" if main else "s")
            ax.annotate(SHORT.get(c, LAB.get(c, c).replace("w/o ", "−")), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.2, color=INK)
        ax.set_xlabel("end-to-end GPU time per brief (s)"); ax.set_ylabel(yl)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_title("(a) Factual reliability vs. cost", loc="left"); axes[1].set_title("(b) Consistency vs. cost", loc="left")
    fig.tight_layout(); save(fig, out)


def fig_qualitative(run, bids, out="fig04_qualitative"):
    from PIL import Image
    cfgs = ["C1", "C2", "C3", "C4"]
    briefs = {b["bid"]: b for b in jl_read(os.path.join(P["bench"], "briefs.jsonl"))}
    fig, axes = plt.subplots(len(bids), len(cfgs) + 1, figsize=(7.2, 1.75 * len(bids)),
                             gridspec_kw={"width_ratios": [1.5] + [1] * len(cfgs)})
    for r, bid in enumerate(bids):
        ax = axes[r, 0]; ax.axis("off")
        ax.text(0, 1, "\n".join(textwrap.wrap("Brief: " + briefs[bid]["request"], 34)[:7]), va="top", fontsize=6, color=INK)
        for j, c in enumerate(cfgs):
            ax = axes[r, j + 1]; ax.axis("off")
            it = jload(os.path.join(P["out"], run, c, "items", f"{bid}.json"))
            ax.imshow(Image.open(it["hero"][0]["selected_path"]).convert("RGB"))
            if r == 0:
                ax.set_title(SHORT[c], fontsize=7.5)
            ax.text(0.0, -0.04, "\n".join(textwrap.wrap(strip_cites(it["pkg"]["headline"]), 30)[:2]), transform=ax.transAxes, va="top", fontsize=5.4, color=INK2)
    fig.tight_layout(h_pad=1.6); save(fig, out)


def fig_storyboard(run, bid, cfg="C4", out="fig05_multimedia_example"):
    from PIL import Image
    it = jload(os.path.join(P["out"], run, cfg, "items", f"{bid}.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    for k, (ax, sc) in enumerate(zip(axes, it["scenes"])):
        ax.imshow(Image.open(sc["selected_path"]).convert("RGB")); ax.axis("off")
        ax.set_title(f"Scene {k + 1}  ({sc.get('audio_s', 0):.1f} s)", fontsize=7.5)
        ax.text(0, -0.04, "\n".join(textwrap.wrap(sc["narration"], 46)[:5]), transform=ax.transAxes, va="top", fontsize=6, color=INK)
    fig.suptitle(strip_cites(it["pkg"]["headline"]), fontsize=8.5, fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig, out)


def fig_calibration(img="sd-turbo", out="figS1_calibration"):
    p = os.path.join(P["res"], f"calibration_{img}.json")
    if not os.path.exists(p):
        return
    d = jload(p)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    edges = np.linspace(0, 0.45, 41)
    for ax, k, t in zip(axes, ["el", "txt", "scene"], ["image–element", "image–summary", "scene–narration"]):
        h0, h1 = np.array(d["hist"][k]["null"], float), np.array(d["hist"][k]["pos"], float)
        w = edges[1] - edges[0]
        ax.bar(edges[:-1], h0 / max(h0.sum(), 1), width=w, align="edge", color="#b6d5f8", label="mismatched (null)", edgecolor="white", lw=0.3)
        ax.bar(edges[:-1], h1 / max(h1.sum(), 1), width=w, align="edge", color="#257de0", alpha=0.85, label="matched", edgecolor="white", lw=0.3)
        q = d["stats"][k]["null_q95"]
        ax.axvline(q, color=INK, ls="--", lw=0.8)
        ax.set_title(f"{t} (AUC {d['stats'][k]['auc_raw']:.2f})", loc="left", fontsize=7.5)
        ax.set_xlabel("raw CLIP cosine similarity")
    axes[0].set_ylabel("density"); axes[0].legend(fontsize=6)
    fig.tight_layout(); save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--qual_bids", default="")
    ap.add_argument("--story_bid", default="")
    ap.add_argument("--kruns", default="")
    a = ap.parse_args()
    d = os.path.join(P["res"], a.run)
    df = pd.read_csv(os.path.join(d, "items.csv"))
    claims = pd.read_csv(os.path.join(d, "claims.csv"))
    fig_factual(df, claims)
    fig_consistency(df)
    if os.path.exists(os.path.join(d, "stats_paired_ablations.csv")):
        fig_ablation(pd.read_csv(os.path.join(d, "stats_paired_ablations.csv")))
    lam = pd.read_csv(os.path.join(d, "sensitivity_lambda_image.csv")) if os.path.exists(os.path.join(d, "sensitivity_lambda_image.csv")) else None
    krows = None
    if a.kruns:
        rows = []
        for spec in a.kruns.split(","):
            run, k = spec.split(":")
            p = os.path.join(P["res"], run, "items.csv")
            if os.path.exists(p):
                x = pd.read_csv(p)
                for c, g in x.groupby("cfg"):
                    rows.append({"cfg": c, "k": int(k), "support_rate": g.support_rate.mean()})
        sub = df[df.cfg.isin(["C4"])]
        rows.append({"cfg": "C4", "k": 6, "support_rate": sub.support_rate.mean()})
        krows = pd.DataFrame(rows)
    fig_sensitivity(df, lam, krows)
    fig_tradeoff(df)
    fig_calibration()
    if a.qual_bids:
        fig_qualitative(a.run, a.qual_bids.split(","))
    if a.story_bid:
        fig_storyboard(a.run, a.story_bid)
    print("figures written")


if __name__ == "__main__":
    main()
