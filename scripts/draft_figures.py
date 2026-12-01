"""Results figures of the paper draft, from saved validation results.

    uv run python scripts/draft_figures.py [--results data/runs] [-o paper/figures]

Reads only the signal-test files under <results>/<filter>/signal/validation/
(noise.csv, injections.csv, episodes.csv); nothing is filtered or scored here.
Writes five PDFs and figures_provenance.json (argv, commit, input hashes).
Exits nonzero if a figure cannot be drawn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from gnssdl.bench.signal import episode_summary

PERIOD = "validation"
INK, INK_2, GRID = "#1f1f1e", "#6b6a66", "#e6e5e0"
# Family colours (checked with the dataviz palette validator, all pairs) and
# marker shapes, so that a family is never identified by colour alone.
FAMILIES = {
    "inclusive": ("target included", "#4a3aa7", "s"),
    "far": ("far stack", "#2a78d6", "D"),
    "nearest": ("nearest stations", "#eb6834", "o"),
    "learned": ("learned", "#1baf7a", "^"),
}
# code name -> (family, display name as in the paper's main.tex)
FILTERS = {
    "c1": ("inclusive", "network mean"),
    "m2self": ("inclusive", "robust median with target"),
    "fs": ("far", "far stack"),
    "m1": ("nearest", "weighted mean (16)"),
    "m1k64": ("nearest", "weighted mean (64)"),
    "m1k256": ("nearest", "weighted mean (256)"),
    "m2": ("nearest", "robust median"),
    "m3a": ("nearest", "ridge, per station"),
    "m3b": ("nearest", "ridge, pooled"),
    "m4a": ("nearest", "band ridge, per station"),
    "m4b": ("nearest", "band ridge, pooled"),
    "m3k": ("learned", "learned kernel (16)"),
    "m3k256": ("learned", "learned kernel (256)"),
    "m5": ("learned", "local attention"),
    "m5aug": ("learned", "local attention, planted"),
    "m6r16": ("learned", "neighbor attention (16)"),
    "m6r16aug": ("learned", "neighbor attention (16), planted"),
    "m6r64": ("learned", "neighbor attention (64)"),
    "m6r64aug": ("learned", "neighbor attention (64), planted"),
    "m6r256": ("learned", "neighbor attention (256)"),
    "m6r256aug": ("learned", "neighbor attention (256), planted"),
    "m6": ("learned", "network attention"),
    "m6aug": ("learned", "network attention, planted"),
    "m6r": ("learned", "network attention on far stack"),
    "m6raug": ("learned", "network attention on far stack, planted"),
}
STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 8.5, "axes.titlesize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42,
}


def family(base: str) -> str:
    return "inclusive" if base.startswith("c3") else FILTERS[base][0]


def name(base: str) -> str:
    if base.startswith("c3"):
        return f"regional pPCA ({base[4]} region{'s' * (base[4] != '1')}, {base[6]} comp.)"
    return FILTERS[base][1]


def load(root: Path, kind: str, used: list[Path]) -> pd.DataFrame:
    files = sorted(root.glob(f"*/signal/{PERIOD}/{kind}.csv"))
    if not files:
        raise SystemExit(f"no {kind}.csv under {root}")
    used.extend(files)
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    parts = df.model.astype(str).str.extract(r"^(?P<base>.*?)(?:-s(?P<seed>\d+))?$")
    df["base"] = parts.base
    df["seed"] = parts.seed.fillna(0).astype(int)
    df["R"] = df.radius_km.fillna(0.0)
    known = df.base.isin(FILTERS) | df.base.str.startswith("c3")
    return df[known].copy()


def family_legend(fig, extra=(), **kw):
    handles = [Line2D([], [], ls="", marker=m, color=c, ms=6, label=lab) for lab, c, m in FAMILIES.values()]
    fig.legend(handles=handles + list(extra), **kw)


def fig_tradeoff(noise, inj, out: Path) -> Path:
    """Noise removed against retention of 100-km transients, R = 0, seed 0."""
    nz = noise[(noise.R == 0) & (noise.seed == 0)].set_index("base").noise_removed * 100
    kept = inj[(inj.R == 0) & (inj.seed == 0) & (inj.footprint_km == 100)].groupby("base").rho.median()
    both = pd.concat([nz.rename("x"), kept.rename("y")], axis=1).dropna()
    fx, fy = both.loc["fs"]
    labels = {"fs": (-7, 6), "c1": (7, 5), "m1": (0, -12), "m1k256": (7, 3), "m3a": (-7, -3),
              "m3k256": (7, -3), "m5": (-7, -4), "m5aug": (8, -3), "m2self": (-7, 6)}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.3, 4.3))
        x1 = max(both.x.max() + 1.2, fx + 2.5)
        ax.axvspan(fx + 1.0, x1, ymin=0, ymax=1, color=GRID, alpha=0.55, lw=0)
        ax.axhspan(-0.05, fy - 0.05, color="white", lw=0)
        ax.plot([fx + 1.0, fx + 1.0, x1], [1.08, fy - 0.05, fy - 0.05], color=INK_2, lw=0.8, ls=":")
        ax.text(x1 - 0.05, 1.03, "better than the far stack\nunder the success criterion", ha="right", va="top",
                fontsize=7.5, color=INK_2)
        for base, (x, y) in both.iterrows():
            _, col, mk = FAMILIES[family(base)]
            ax.plot(x, y, mk, color=col, ms=6.5, mec="white", mew=0.8, zorder=3)
            if base in labels:
                dx, dy = labels[base]
                ax.annotate(name(base), (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7,
                            ha="left" if dx > 0 else ("right" if dx < 0 else "center"), color=INK)
        ax.set_xlim(both.x.min() - 0.8, x1)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel("noise removed (%)")
        ax.set_ylabel("fraction kept of 100-km planted transients")
        family_legend(fig, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        path = out / "fig_tradeoff.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def fig_widths(inj, out: Path) -> Path:
    """Retention against transient width at R = 0, seed 0, one panel per family."""
    d = inj[(inj.R == 0) & (inj.seed == 0)]
    kept = d.groupby(["base", "footprint_km"]).rho.median().unstack()
    widths = list(kept.columns)
    panels = [("inclusive", ["c1", "c3-k1p1", "c3-k8p3"]),
              ("nearest", ["m1", "m1k256", "m3a"]),
              ("learned", ["m3k256", "m5", "m5aug"])]
    styles = [("-", "o"), ("--", "s"), (":", "^")]
    xs = np.arange(len(widths))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
        for k, (ax, (fam, bases)) in enumerate(zip(axes, panels)):
            title, col, _ = FAMILIES[fam]
            ax.plot(xs, kept.loc["fs"], "-", color=INK_2, lw=1.0, marker="D", ms=4, label="far stack")
            for base, (ls, mk) in zip(bases, styles):
                ax.plot(xs, kept.loc[base], ls, color=col, marker=mk, ms=5, mec="white", mew=0.6, label=name(base))
            ax.set_xticks(xs, [f"{w:g}" for w in widths])
            ax.set_xlabel("transient width (km)")
            ax.set_title(f"({'abc'[k]}) {title}", loc="left")
            ax.set_ylim(-0.05, 1.08)
            ax.legend(loc="lower left", fontsize=6.8, handlelength=2.6)
        axes[0].set_ylabel("fraction kept of planted transients")
        fig.tight_layout()
        path = out / "fig_widths.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def fig_radius(noise, inj, out: Path) -> Path:
    """Noise removed and retention of 100-km transients against the exclusion radius, seed 0."""
    bases = ["fs", "m1", "m3k256", "m5", "m5aug"]
    styles = {"fs": "-", "m1": "-", "m3k256": "-", "m5": "--", "m5aug": ":"}
    radii = [0, 10, 25, 50, 100, 200, 400]
    nz = noise[noise.seed == 0].groupby(["base", "R"]).noise_removed.first() * 100
    kept = inj[(inj.seed == 0) & (inj.footprint_km == 100)].groupby(["base", "R"]).rho.median()
    xs = np.arange(len(radii))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
        for ax, series, ylab, tag in ((axes[0], nz, "noise removed (%)", "a"),
                                      (axes[1], kept, "fraction kept of 100-km planted transients", "b")):
            for base in bases:
                _, col, mk = FAMILIES[family(base)]
                ys = [series.get((base, float(r)), np.nan) for r in radii]
                ax.plot(xs, ys, styles[base], color=col, marker=mk, ms=5, mec="white", mew=0.6, label=name(base))
            ax.set_xticks(xs, [str(r) for r in radii])
            ax.set_xlabel("exclusion radius $R$ (km)")
            ax.set_ylabel(ylab)
            ax.set_title(f"({tag})", loc="left")
        axes[1].set_ylim(-0.05, 1.08)
        axes[0].set_ylim(bottom=0)
        handles, labs = axes[0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), handlelength=2.8)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        path = out / "fig_radius.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def fig_seeds(noise, inj, out: Path) -> Path:
    """The three training seeds of each learned filter at R = 0."""
    learned = [b for b, (fam, _) in FILTERS.items() if fam == "learned"]
    nz = noise[noise.R == 0].set_index(["base", "seed"]).noise_removed * 100
    kept = inj[(inj.R == 0) & (inj.footprint_km == 100)].groupby(["base", "seed"]).rho.median()
    col = FAMILIES["learned"][1]
    fcol = FAMILIES["far"][1]
    ys = np.arange(len(learned))[::-1]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.0), sharey=True)
        fig.subplots_adjust(left=0.34)
        for ax, series, xlab, tag in ((axes[0], nz, "noise removed (%)", "a"),
                                      (axes[1], kept, "fraction kept of 100-km planted transients", "b")):
            ref = series["fs", 0]
            ax.axvline(ref, color=fcol, lw=1.2)
            for y, base in zip(ys, learned):
                v = [series.get((base, s), np.nan) for s in (0, 1, 2)]
                ax.plot([np.nanmin(v), np.nanmax(v)], [y, y], color=col, lw=1.2, alpha=0.5)
                ax.plot(v, [y] * 3, "^", color=col, ms=5.5, mec="white", mew=0.6)
            ax.set_xlabel(xlab)
            ax.set_title(f"({tag})", loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(ys, [name(b) for b in learned])
        axes[0].tick_params(axis="y", labelsize=7.5, colors=INK)
        fig.legend(handles=[Line2D([], [], ls="", marker="^", color=col, label="one training seed"),
                            Line2D([], [], color=fcol, label="far stack")],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        path = out / "fig_seeds.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def fig_episodes(eps, out: Path) -> Path:
    """Slow-slip displacement kept, median over the counted episodes, R = 0, seed 0."""
    d = eps[(eps.R == 0) & (eps.seed == 0)]
    rows = []
    for base, g in d.groupby("base"):
        s = episode_summary(g)
        s = s[s.timing == "gnss"]
        if len(s) and np.isfinite(s.retained.iloc[0]):
            rows.append((base, float(s.retained.iloc[0])))
    t = pd.DataFrame(rows, columns=["base", "kept"])
    c3 = t[t.base.str.startswith("c3")]
    t = t[~t.base.str.startswith("c3")].sort_values("kept")
    order = {f: i for i, f in enumerate(FAMILIES)}
    t["fam"] = t.base.map(family)
    t = t.sort_values(["fam", "kept"], key=lambda s: s.map(order) if s.name == "fam" else s, ascending=[False, True])
    labels = list(t.base.map(name)) + ["regional pPCA (range of nine settings)"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.6, 5.2))
        for y, r in enumerate(t.itertuples()):
            _, col, mk = FAMILIES[r.fam]
            ax.plot([0, r.kept], [y, y], color=col, lw=1.0, alpha=0.35)
            ax.plot(r.kept, y, mk, color=col, ms=6, mec="white", mew=0.7)
        y = len(t)
        _, col, mk = FAMILIES["inclusive"]
        ax.plot([c3.kept.min(), c3.kept.max()], [y, y], color=col, lw=2.0, alpha=0.6)
        ax.plot([c3.kept.min(), c3.kept.max()], [y, y], mk, color=col, ms=6, mec="white", mew=0.7)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK)
        ax.grid(axis="y", visible=False)
        ax.axvline(1.0, color=INK_2, lw=0.8, ls=":")
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("fraction kept of the slow-slip displacement")
        family_legend(fig, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        path = out / "fig_episodes.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="Results figures of the paper draft")
    ap.add_argument("--results", type=Path, default=Path("data/runs"))
    ap.add_argument("-o", "--out", type=Path, default=Path("paper/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    used: list[Path] = []
    noise = load(args.results, "noise", used)
    inj = load(args.results, "injections", used)
    eps = load(args.results, "episodes", used)
    made = [fig_tradeoff(noise, inj, args.out), fig_widths(inj, args.out), fig_radius(noise, inj, args.out),
            fig_seeds(noise, inj, args.out), fig_episodes(eps, args.out)]
    if not all(p.exists() and p.stat().st_size for p in made):
        print("a figure was not written", file=sys.stderr)
        return 1
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    prov = {"argv": sys.argv, "period": PERIOD, "commit": commit, "dirty": dirty,
            "versions": {"python": sys.version.split()[0], "matplotlib": matplotlib.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__},
            "figures": [p.name for p in made],
            "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in used}}
    (args.out / "figures_provenance.json").write_text(json.dumps(prov, indent=1))
    for p in made:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
