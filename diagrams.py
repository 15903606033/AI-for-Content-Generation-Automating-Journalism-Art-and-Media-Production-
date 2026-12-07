"""Schematic figures (architecture, shared semantic representation, verification-guided refinement).
Rendered with matplotlib as vector PDF/SVG and 300-dpi PNG."""
from __future__ import annotations
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2 = "#191919", "#666666"
C = {"in": "#cce3fd", "rep": "#9dc8f7", "gen": "#efefef", "ver": "#fde2cf", "ref": "#d4f3ea", "out": "#e8e1fb"}
EDGE = {"in": "#2370cd", "rep": "#1757ac", "gen": "#666666", "ver": "#f47230", "ref": "#00a888", "out": "#6a4ce2"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "svg.fonttype": "none", "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, body="", kind="gen", fs=7.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=C[kind], ec=EDGE[kind], lw=1.1))
    ax.text(x + w / 2, y + h - 0.018, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
    if body:
        nl = title.count("\n")
        ax.text(x + w / 2, y + h - 0.055 - 0.035 * nl, body, ha="center", va="top", fontsize=fs - 1.1, color=INK2, linespacing=1.3)


def arrow(ax, p, q, color=INK2, style="-|>", ls="-", rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.set_xlim(-0.01, 1.05); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.01, 0.80, 0.18, 0.16, "Content request x", "editor's assignment\n+ production spec", "in")
    box(ax, 0.01, 0.58, 0.18, 0.17, "Source corpus", "verified news passages\n(post-cutoff BBC,\nApr-Jun 2025)", "in")
    box(ax, 0.23, 0.64, 0.20, 0.26, "Hybrid retrieval", "BM25 + dense (bge)\nreciprocal rank fusion\n-> evidence D (top-k)", "rep")
    box(ax, 0.47, 0.60, 0.24, 0.36, "Shared semantic\nrepresentation z*", "topic · angle · entities\natomic facts F* (with ids)\nvisual spec V\nstoryboard scenes S\nfacts NLI-verified against D", "rep")
    box(ax, 0.76, 0.84, 0.24, 0.13, "Journalism", "LLM: headline, summary,\ncited article T ~ p(T | z*, D)", "gen")
    box(ax, 0.76, 0.67, 0.24, 0.13, "Editorial art", "diffusion: I ~ p(I | z*, T)\nN candidates per seed", "gen")
    box(ax, 0.76, 0.50, 0.24, 0.13, "Media", "narration script + TTS\nscene illustrations", "gen")
    box(ax, 0.23, 0.25, 0.48, 0.27, "Verification", "claim-level factual check F(T, D): NLI + numbers + names\n"
        "null-calibrated alignment S(I, z*), S(scene, narration)\n"
        "narration ↔ article consistency · quality Q · cost C", "ver")
    box(ax, 0.76, 0.22, 0.24, 0.23, "Adaptive refinement", "targeted sentence repair\nelement-aware re-prompting\nJ-guided candidate selection\nstop at K_max; abstain on\nresidual unsupported claims", "ref")
    box(ax, 0.23, 0.02, 0.77, 0.15, "Verified multimodal package  M = g(T, I, A)",
        "article · headline · summary · illustration · narration audio\nstoryboard · MP4 with AI-disclosure label · verification audit log", "out")
    arrow(ax, (0.19, 0.88), (0.23, 0.80)); arrow(ax, (0.19, 0.665), (0.23, 0.72))
    arrow(ax, (0.43, 0.77), (0.47, 0.77))
    for y in (0.905, 0.735, 0.565):
        arrow(ax, (0.71, 0.78), (0.76, y))
    arrow(ax, (0.88, 0.50), (0.64, 0.52), rad=-0.12)
    arrow(ax, (0.59, 0.60), (0.53, 0.52), color=EDGE["rep"], ls=":")
    ax.text(0.545, 0.565, "z* conditions all checks", fontsize=6.2, color=EDGE["rep"], ha="right")
    arrow(ax, (0.71, 0.36), (0.76, 0.36), color=EDGE["ver"])
    arrow(ax, (1.012, 0.40), (1.012, 0.86), color=EDGE["ref"], ls="--")
    ax.text(1.022, 0.63, "regenerate flagged parts", rotation=90, ha="left", va="center", fontsize=6.2, color=EDGE["ref"])
    arrow(ax, (0.88, 0.22), (0.80, 0.17), color=EDGE["out"])
    save(fig, out, "fig01_architecture")


def fig_semantic(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.01, 0.58, 0.17, 0.36, "Inputs", "request x\nevidence D\n= (d_1, ..., d_k)", "in")
    box(ax, 0.21, 0.58, 0.20, 0.36, "Plan extraction", "z = f_θ(x, D)\nLLM → JSON schema\ntolerant parsing,\ndeterministic fallback", "rep")
    box(ax, 0.44, 0.58, 0.21, 0.36, "Fact verification", "for each f_j in F:\nsupport(f_j, D) ≥ τ_e\nand numbers ⊂ D;\ncontradicted → conflict log", "ver")
    box(ax, 0.68, 0.36, 0.31, 0.60, "Verified plan z*", "z* = (τ, α, E, F*, V, S)\n\nτ topic,  α news angle\nE entities (name, role)\nF* verified atomic facts\nwith evidence pointers\nV visual spec: subject,\nelements e_1..e_m, setting, mood\nS storyboard: 3 scenes,\nfocus ⊂ F*, scene visual", "rep")
    arrow(ax, (0.18, 0.76), (0.21, 0.76)); arrow(ax, (0.41, 0.76), (0.44, 0.76)); arrow(ax, (0.65, 0.76), (0.68, 0.76))
    tg = [("Article", "prompt: angle,\nF* and D", 0.01), ("Illustration", "prompt: V,\nelements first", 0.18), ("Narration", "prompt: S, F*,\narticle T", 0.35), ("Alignment", "targets: elements,\nscene texts", 0.52)]
    for t, bdy, x in tg:
        box(ax, x, 0.04, 0.15, 0.24, t, bdy, "ver" if t.startswith("Align") else "gen", 6.8)
        arrow(ax, (0.68, 0.42), (x + 0.075, 0.28), color=EDGE["rep"], rad=0.08)
    save(fig, out, "fig02_semantic_representation")


def fig_refinement(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.01, 0.64, 0.19, 0.30, "Draft (r = 0)", "article T⁽⁰⁾\nN image candidates\nnarration", "gen")
    box(ax, 0.26, 0.64, 0.22, 0.30, "Verify", "claims → supported /\nunsupported / contradicted\nelements: s̃ = F₀(cos)", "ver")
    box(ax, 0.53, 0.64, 0.19, 0.30, "Score", "J = λ_f F + λ_s S\n+ λ_q Q − λ_c C", "ver")
    box(ax, 0.78, 0.64, 0.21, 0.30, "Stop?", "no flags, or\nJ⁽ʳ⁾ < J⁽ʳ⁻¹⁾ (reject),\nor r = K_max", "out")
    box(ax, 0.26, 0.06, 0.46, 0.40, "Targeted repair (flagged parts only)",
        "text: rewrite the flagged sentence from the\nreason + evidence; DELETE if unsupportable\n\nimage: missing elements (s̃ < τ_el) moved to\nthe prompt front, re-sampled with new seeds\n\nnarration: rewrite against the final article", "ref")
    box(ax, 0.78, 0.06, 0.21, 0.40, "Finalize", "delete residual\nunsupported claims\n(abstention log);\nselect argmax J", "out")
    arrow(ax, (0.20, 0.79), (0.26, 0.79)); arrow(ax, (0.48, 0.79), (0.53, 0.79)); arrow(ax, (0.72, 0.79), (0.78, 0.79))
    arrow(ax, (0.80, 0.64), (0.65, 0.46), rad=0.15, color=EDGE["ref"]); ax.text(0.745, 0.545, "continue", fontsize=6.5, color=EDGE["ref"], ha="left")
    arrow(ax, (0.26, 0.26), (0.30, 0.64), rad=-0.5, color=EDGE["ref"]); ax.text(0.13, 0.45, "r ← r + 1", fontsize=6.5, color=EDGE["ref"])
    arrow(ax, (0.92, 0.64), (0.92, 0.46), color=EDGE["out"]); ax.text(0.93, 0.54, "stop", fontsize=6.5, color=EDGE["out"])
    save(fig, out, "fig03_refinement_loop")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "figures"
    fig_architecture(out); fig_semantic(out); fig_refinement(out)
    print("diagrams written to", out)
