"""Selection-weight sensitivity: re-select hero illustrations from the cached candidate pools of C4 under a grid of
(lambda_s, lambda_q, lambda_c) and score every selection with the independent SigLIP evaluator (no regeneration)."""
from __future__ import annotations
import os, glob, argparse, itertools
import numpy as np
import pandas as pd
from .common import P, log, jload, jl_read, strip_cites, free_gpu
from .evaluate import SigLIP, pct_null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cfg", default="C4")
    a = ap.parse_args()
    from PIL import Image
    items = [jload(f) for f in sorted(glob.glob(os.path.join(P["out"], a.run, a.cfg, "items", "*.json")))]
    briefs = {b["bid"]: b for b in jl_read(os.path.join(P["bench"], "briefs.jsonl"))}
    sg = SigLIP()
    G = sg.txt([briefs[it["bid"]]["gold_title"] + ". " + briefs[it["bid"]]["gold_description"] for it in items])
    paths = sorted({cd["path"] for it in items for H in it["hero"] for cd in H["cands"]})
    E = {}
    for i in range(0, len(paths), 64):
        ch = paths[i:i + 64]
        em = sg.img([Image.open(p).convert("RGB") for p in ch])
        E.update({p: e for p, e in zip(ch, em)})
    free_gpu(sg)
    # null for calibration: candidates of brief i vs gold texts of other briefs
    allE = np.stack([E[p] for p in paths])
    null = np.sort((allE @ G.T).ravel())
    rows = []
    grid_s = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    grid_q = [0.0, 0.15, 0.3, 0.6, 1.0]
    grid_c = [0.0, 0.05, 0.2]
    for ls, lq, lc in itertools.product(grid_s, grid_q, grid_c):
        sel_sig, sel_cov, sel_rep = [], [], []
        for i, it in enumerate(items):
            for H in it["hero"]:
                J = [ls * cd["score"]["S"] + lq * cd["score"]["Q"] - lc * cd["score"]["C"] for cd in H["cands"]]
                k = int(np.argmax(J))
                cd = H["cands"][k]
                s = float(E[cd["path"]] @ G[i])
                sel_sig.append(np.searchsorted(null, s) / len(null))
                el = cd["score"].get("el_cal")
                sel_cov.append(np.mean(np.array(el) >= 0.9) if el else np.nan)
                sel_rep.append(cd.get("round", 0) > 0)
        rows.append({"lambda_s": ls, "lambda_q": lq, "lambda_c": lc, "sig_gold_cal": float(np.mean(sel_sig)),
                     "element_coverage": float(np.nanmean(sel_cov)), "share_repair_selected": float(np.mean(sel_rep))})
    # oracle and random references
    orc, rnd = [], []
    rng = np.random.default_rng(0)
    for i, it in enumerate(items):
        for H in it["hero"]:
            v = [np.searchsorted(null, float(E[cd["path"]] @ G[i])) / len(null) for cd in H["cands"]]
            orc.append(max(v)); rnd.append(v[rng.integers(0, len(v))])
    # element-threshold sensitivity (tau_el), simulated on the cached pools with the default weights (1, 0.3, 0.05).
    # Repair candidates exist only for seed groups that triggered at the run's tau (0.90), so thresholds <= 0.90 can be
    # simulated exactly; for higher thresholds only the trigger rate is reported.
    W = (1.0, 0.3, 0.05)
    Jf = lambda cd: W[0] * cd["score"]["S"] + W[1] * cd["score"]["Q"] - W[2] * cd["score"]["C"]
    trows = []
    for tau in [0.70, 0.80, 0.85, 0.90, 0.95]:
        trig, sig, cov90, covt, rep, simulable = [], [], [], [], [], True
        for i, it in enumerate(items):
            for H in it["hero"]:
                c0 = [cd for cd in H["cands"] if cd.get("round", 0) == 0]
                b0 = max(c0, key=Jf)
                el = b0["score"].get("el_cal") or []
                t = bool(el) and min(el) < tau
                has_rep = any(cd.get("round", 0) > 0 for cd in H["cands"])
                if t and not has_rep:
                    simulable = False
                sel = max(H["cands"], key=Jf) if (t and has_rep) else b0
                trig.append(t)
                sig.append(np.searchsorted(null, float(E[sel["path"]] @ G[i])) / len(null))
                es = np.array(sel["score"].get("el_cal") or [np.nan])
                cov90.append(np.mean(es >= 0.9)); covt.append(np.mean(es >= tau))
                rep.append(sel.get("round", 0) > 0)
        trows.append({"tau_el": tau, "trigger_rate": float(np.mean(trig)), "extra_images_per_group": 2 * float(np.mean(trig)),
                      "simulable": simulable,
                      "sig_gold_cal": float(np.mean(sig)) if simulable else np.nan,
                      "element_coverage_at_0.90": float(np.nanmean(cov90)) if simulable else np.nan,
                      "element_coverage_at_tau": float(np.nanmean(covt)) if simulable else np.nan,
                      "share_repair_selected": float(np.mean(rep)) if simulable else np.nan})
    df = pd.DataFrame(rows)
    out = os.path.join(P["res"], a.run)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(trows).to_csv(os.path.join(out, "sensitivity_tau_el.csv"), index=False)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "sensitivity_lambda_image.csv"), index=False)
    pd.DataFrame([{"oracle_sig_gold_cal": float(np.mean(orc)), "random_sig_gold_cal": float(np.mean(rnd)), "n_selections": len(orc)}]).to_csv(
        os.path.join(out, "sensitivity_lambda_refs.csv"), index=False)
    log("lambda sensitivity done", len(df))


if __name__ == "__main__":
    main()
