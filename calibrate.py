"""Fit the in-loop null distributions (mismatched image-text pairs on the development split)."""
from __future__ import annotations
import os, glob, argparse, random
import numpy as np
from .common import P, log, jload, jdump, jl_read, strip_cites


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dev_calib")
    ap.add_argument("--cfg", default="C3")
    ap.add_argument("--img", default="sd-turbo")
    ap.add_argument("--max_pairs", type=int, default=60000)
    a = ap.parse_args()
    from PIL import Image
    from .vision import CLIPAligner
    rng = random.Random(0)
    items = [jload(f) for f in sorted(glob.glob(os.path.join(P["out"], a.run, a.cfg, "items", "*.json")))]
    # keep only briefs of the current benchmark build (and of the run, when it records them)
    valid = {b["bid"] for b in jl_read(os.path.join(P["bench"], "briefs.jsonl"))}
    mp = os.path.join(P["out"], a.run, "run_meta.json")
    if os.path.exists(mp) and jload(mp).get("bids"):
        valid &= set(jload(mp)["bids"])
    items = [it for it in items if it["bid"] in valid]
    log("items", len(items))
    clip = CLIPAligner()
    H, E, G, SC, N = [], [], [], [], []
    for i, it in enumerate(items):
        paths = [cd["path"] for h in it["hero"] for cd in h["cands"]]
        H.append(clip.img_emb([Image.open(p).convert("RGB") for p in paths]))
        els = it.get("z", {}).get("visual", {}).get("elements", [])
        E.append(clip.txt_emb([f"an illustration showing {e}" for e in els]) if els else np.zeros((0, H[-1].shape[1])))
        G.append(clip.txt_emb([it["pkg"]["headline"] + ". " + strip_cites(it["pkg"]["summary"])])[0])
        SC.append(clip.img_emb([Image.open(s["selected_path"]).convert("RGB") for s in it["scenes"]]))
        N.append(clip.txt_emb([s["narration"] or "." for s in it["scenes"]]))
    nul = {"el": [], "txt": [], "scene": []}
    pos = {"el": [], "txt": [], "scene": []}
    n = len(items)
    for i in range(n):
        for j in range(n):
            if i == j:
                if len(E[i]):
                    pos["el"] += (H[i] @ E[i].T).ravel().tolist()
                pos["txt"] += (H[i] @ G[i]).tolist()
                pos["scene"] += np.diag(SC[i] @ N[i].T).tolist()
                continue
            if len(E[j]):
                nul["el"] += (H[i] @ E[j].T).ravel().tolist()
            nul["txt"] += (H[i] @ G[j]).tolist()
            nul["scene"] += (SC[i] @ N[j].T).ravel().tolist()
    for k in nul:
        if len(nul[k]) > a.max_pairs:
            nul[k] = rng.sample(nul[k], a.max_pairs)
        clip.fit_null(k, np.array(nul[k]))
    os.makedirs(P["index"], exist_ok=True)
    clip.save_null(os.path.join(P["index"], f"null_{a.img}.json"))
    rep = {}
    for k in nul:
        pc = clip.cal(k, pos[k])
        rep[k] = {"n_null": len(nul[k]), "n_pos": len(pos[k]), "null_mean": float(np.mean(nul[k])), "null_sd": float(np.std(nul[k])),
                  "null_q95": float(np.quantile(nul[k], 0.95)), "pos_mean": float(np.mean(pos[k])), "auc_raw": auc(pos[k], nul[k]),
                  "pos_cal_mean": float(np.mean(pc)), "pos_frac_above_0.90": float(np.mean(pc >= 0.90)),
                  "pos_frac_above_0.95": float(np.mean(pc >= 0.95))}
    jdump({"run": a.run, "cfg": a.cfg, "img": a.img, "n_items": n, "stats": rep,
           "hist": {k: {"null": np.histogram(nul[k], bins=40, range=(0, 0.45))[0].tolist(),
                        "pos": np.histogram(pos[k], bins=40, range=(0, 0.45))[0].tolist()} for k in nul}},
          os.path.join(P["res"], f"calibration_{a.img}.json"))
    log("calibration saved", {k: (round(v["null_q95"], 4), round(v["auc_raw"], 3)) for k, v in rep.items()})


if __name__ == "__main__":
    main()
