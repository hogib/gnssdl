"""LaTeX table rows for the internal report, from the validation results (read-only).

Run from the repository root:
    uv run python notes/internal/work/tables.py [queue logs...] > notes/internal/work/tables.txt
Each table is printed under a line `%% <label>`; the rows are pasted into notes/internal/report.tex.
Reads data/runs/*/scores and data/runs/*/signal/validation only; never the test split.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from gnssdl.bench import signal as bsig  # noqa: E402

ROOT = Path("data/runs")
NAMES = {"m0": "m0 (unfiltered)", "c1": "C1", "m2self": "M2-self", "fs": "Far stack", "d1": "D1 (400 km)",
         "m1": "M1", "m1k64": "M1, 64", "m1k256": "M1, 256", "m2": "M2", "m3a": "M3a", "m3b": "M3b",
         "m4a": "M4a", "m4b": "M4b", "m3k": "M3k", "m3k256": "M3k, 256", "m5": "M5", "m5aug": "M5-aug"}
C3 = [f"c3-k{k}p{p}" for k in (1, 4, 8) for p in (1, 2, 3)]
INCL = ["c1", *C3, "m2self"]
DIST = ["fs", "d1"]
NEAR = ["m1", "m1k64", "m1k256", "m2", "m3a", "m3b", "m4a", "m4b"]
LEARNED = ["m3k", "m3k256", "m5", "m5aug", "m6r16", "m6r16aug", "m6r64", "m6r64aug", "m6r256", "m6r256aug",
           "m6", "m6aug", "m6r", "m6raug"]
GROUPS = [("Target-inclusive", INCL), ("Distance-excluded", DIST),
          ("Leave-one-out over nearest neighbours", NEAR), ("Learned, mean of three seeds", LEARNED)]
RADII = [0, 10, 25, 50, 100, 200, 400, 600]


def name(b):
    return NAMES.get(b, b[:-3] + "-aug" if b.endswith("aug") else b)


def split_label(lbl):
    m = re.match(r"^(.*)-s(\d+)$", lbl)
    return (m.group(1), int(m.group(2))) if m else (lbl, 0)


def load(kind):
    frames = [f for f in (pd.read_csv(p) for p in sorted(ROOT.glob(f"*/signal/validation/{kind}.csv"))) if len(f)]
    df = pd.concat(frames, ignore_index=True)
    df[["base", "seed"]] = df.model.apply(lambda s: pd.Series(split_label(s)))
    df["R"] = df.radius_km.fillna(-1.0)
    return df


def f3(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def signed(x):
    r = round(x, 3)
    return "0.000" if r == 0 else (f"+{r:.3f}" if r > 0 else f"$-${-r:.3f}")


def head(label):
    print(f"\n%% {label}")


def own_r(b):
    """The radius a filter is listed at in the R = 0 tables."""
    return 400.0 if b == "d1" else (-1.0 if b in ("m0", "c1", *C3) else 0.0)


sc = pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("*/scores/*.csv"))], ignore_index=True)
sc = sc[sc.split == "validation"].copy()
sc[["base", "seed"]] = sc.model.apply(lambda s: pd.Series(split_label(s)))
sc["R"] = sc.radius_km.fillna(-1.0)
fast = sc.pivot_table(index=["base", "seed", "R"], columns="pattern", values="nrmse_fast")
inj, sea, off, eps, noi = (load(k) for k in ("injections", "seasonal", "offsets", "episodes", "noise"))

# one row of every measure per (filter, seed, radius)
rows = {}
for key, g in inj.groupby(["base", "seed", "R"]):
    row = {"kept": g.rho.median(), "spurious": g.spurious_max.median(), "sta": g.spurious_stations.median(),
           "n": len(g)}
    for L, gg in g.groupby("footprint_km"):
        row[f"L{L:g}"] = gg.rho.median()
    rows[key] = row
for key, g in sea.groupby(["base", "seed", "R"]):
    rows.setdefault(key, {}).update(sea_h=g.rho_h.median(), sea_u=g.rho_u.median(), sea_all=g.rho_all.median())
for key, g in off.groupby(["base", "seed", "R"]):
    rows.setdefault(key, {})["offset"] = g.kept.median()
for key, g in eps.groupby(["base", "seed", "R"]):
    rows.setdefault(key, {})["episodes"] = bsig.episode_summary(g).retained.iloc[0]
for key, g in noi.groupby(["base", "seed", "R"]):
    rows.setdefault(key, {})["noise"] = g.noise_removed.iloc[0]
for key, r in fast.iterrows():
    rows.setdefault(key, {}).update({k: r[k] for k in ("scatter", "block", "station") if k in r})
allm = pd.DataFrame.from_dict(rows, orient="index")
allm.index.names = ["base", "seed", "R"]
mean = allm.groupby(level=["base", "R"]).mean()          # over seeds (one seed for the reference filters)
spread = allm.groupby(level=["base", "R"]).agg(lambda s: s.max() - s.min())
nseed = allm.groupby(level=["base", "R"]).size()


def at(table, b, r, col):
    try:
        return float(table.loc[(b, float(r)), col])
    except KeyError:
        return float("nan")


head("tab:results")
cols = ["scatter", "noise", "L10", "L25", "L50", "L100", "spurious"]
print("m0 (unfiltered) & " + " & ".join(f3(at(mean, "m0", -1, c)) for c in cols) + " & -- \\\\")
for title, group in GROUPS:
    print(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for b in group:
        r = own_r(b)
        print(f"{name(b)} & " + " & ".join(f3(at(mean, b, r, c)) for c in cols) + f" & {at(mean, b, r, 'sta'):.0f} \\\\")

head("tab:results-real")
cols = ["sea_h", "sea_u", "sea_all", "offset", "episodes"]
print("m0 (unfiltered) & " + " & ".join(f3(at(mean, "m0", -1, c)) for c in cols) + " \\\\")
for title, group in GROUPS:
    print(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for b in group:
        print(f"{name(b)} & " + " & ".join(f3(at(mean, b, own_r(b), c)) for c in cols) + " \\\\")

head("tab:amplitude")
z = inj[(inj.seed == 0) & (inj.R <= 0)]
amp = z.pivot_table(index="base", columns="amplitude_mm", values="rho", aggfunc="median")
dur = z.pivot_table(index="base", columns="duration_days", values="rho", aggfunc="median")
for b in ["fs", "c1", "m1", "m1k256", "m2", "m3a", "m3k256", *LEARNED[2:]]:
    print(f"{name(b)} & " + " & ".join(f3(v, 2) for v in [*amp.loc[b], *dur.loc[b]]) + " \\\\")
print("% amplitudes", list(amp.columns), "durations", list(dur.columns))

head("tab:seeds")
cols = ["scatter", "block", "station", "noise", "kept", "L25", "L100", "spurious", "sea_all", "episodes"]
for title, table in (("Mean over seeds", mean), ("Spread over seeds", spread)):
    print(f"\\multicolumn{{11}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for b in LEARNED:
        print(f"{name(b)} & " + " & ".join(f3(at(table, b, 0, c)) for c in cols) + " \\\\")

BLOCKS = [("Mask error", "scatter"), ("Noise removed", "noise"), ("Kept, $L = 25$~km", "L25"),
          ("Kept, $L = 100$~km", "L100"), ("Largest spurious change", "spurious")]
for label, group, radii in (("tab:radius", ["fs", *NEAR], RADII), ("tab:radius-learned", LEARNED, RADII[:-1])):
    head(label)
    for title, col in BLOCKS:
        print(f"\\multicolumn{{{len(radii) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for b in group:
            print(f"{name(b)} & " + " & ".join(f3(at(mean, b, r, col)) for r in radii) + " \\\\")

head("seed spread of the learned filters at every radius (largest over filters; which filter)")
for col in ("scatter", "noise", "kept", "L25", "L100", "spurious", "sea_all", "episodes"):
    cells = []
    for r in RADII[:-1]:
        s = spread.loc[[(b, float(r)) for b in LEARNED if (b, float(r)) in spread.index], col].dropna()
        cells.append(f"R{r}: {s.max():.3f} ({s.idxmax()[0]})" if len(s) else f"R{r}: --")
    print(f"% {col}: " + "; ".join(cells))
print("% seeds per learned filter and radius:", sorted(set(nseed.loc[LEARNED].tolist())))
print("% transients per run: min", int(allm.n.min()), "max", int(allm.n.max()))

head("tab:episodes")
z = eps[(eps.model == "fs") & (eps.R == 0)]
tab = bsig.episode_table(z).merge(z.groupby("episode").obs_mm.median().reset_index(), on="episode")
print("% columns of episode_table:", list(tab.columns))
print("% " + tab.round(3).to_string(index=False).replace("\n", "\n% "))
sel = ["fs", "c1", "m1", "m1k256", "m3a", "m3k256", "m5aug", "m6r256aug"]
z = eps[(eps.seed == 0) & (eps.R <= 0) & eps.base.isin(sel)].groupby(["base", "episode"])[["num", "den"]].sum()
per = (z.num / z.den).unstack(0)[sel]
for ep, r in per.iterrows():
    print(f"{ep} & " + " & ".join(f3(v, 2) for v in r) + " \\\\")
print("Summary & " + " & ".join(f3(at(allm.xs(0, level="seed"), b, own_r(b), "episodes")) for b in sel) + " \\\\")

head("tab:training")
pat = re.compile(r"^end train_(\S+)_s(\d)_R(\d+) exit (\d+) \S+ \S+ done \(best (step|epoch) (\d+)/(\d+), "
                 r"val ([\d.]+), (.*)\)")
rec = {}
for path in sys.argv[1:]:
    for line in Path(path).read_text().splitlines():
        m = pat.match(line)
        if m:  # a later log replaces an earlier line of the same run
            rec[(m[1], int(m[2]), int(m[3]))] = {"exit": int(m[4]), "unit": m[5], "best": int(m[6]),
                                                 "of": int(m[7]), "val": float(m[8]), "checks": m[9]}
if rec:
    rec = pd.DataFrame.from_dict(rec, orient="index")
    rec.index.names = ["model", "seed", "R"]
    for b in LEARNED:
        r0 = [rec.loc[(b, s, 0)] for s in (0, 1, 2)]
        print(f"{name(b)} & " + " & ".join(f"{int(x.best):,}" for x in r0) + " & "
              + " & ".join(f"{x.val:.4f}" for x in r0) + " \\\\")
    print(f"% training runs {len(rec)}; exits {rec.exit.value_counts().to_dict()}; checks {rec.checks.value_counts().to_dict()}")
    print("% runs per seed:", rec.groupby(level="seed").size().to_dict())
    for b in ("m3k", "m3k256"):
        x = rec.loc[b]
        print(f"% {b}: best epoch at R=0 {x.xs(0, level='R').best.tolist()}; at other radii "
              f"{x[x.index.get_level_values('R') != 0].best.min()}-{x[x.index.get_level_values('R') != 0].best.max()}")
    att = rec.loc[[b for b in LEARNED if not b.startswith("m3k")]]
    a0 = att.xs(0, level="R").best
    print(f"% attention networks: best step at R=0 {a0.min()}-{a0.max()}; at every radius {att.best.min()}-{att.best.max()}")
    print(f"% validation criterion at R=0: {rec.xs(0, level='R').val.min():.3f}-{rec.xs(0, level='R').val.max():.3f}")

head("tab:criterion")
v = pd.read_csv(ROOT / "verdict_validation.csv")
v[["base", "seed"]] = v.model.apply(lambda s: pd.Series(split_label(s)))
v["R"] = v.radius_km.fillna(-1.0)
short = {"noise gain bought with signal": "bought with signal"}
for title, group in GROUPS:
    print(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title.replace('mean of three seeds', 'seed 0')}}}}} \\\\")
    for b in group:
        x = v[(v.base == b) & (v.seed == 0) & (v.R == own_r(b))].iloc[0]
        print(f"{name(b)} & {x.noise_removed:.3f} & {signed(x['diff'])} [{signed(x.ci_low)}, {signed(x.ci_high)}] & "
              f"{x.kept_100:.3f} & {x.spurious_100:.3f} & {short.get(x.verdict, x.verdict)} \\\\")
print("% verdicts:", v.verdict.value_counts().to_dict(), "rows", len(v))
bought = v[v.verdict == "noise gain bought with signal"]
print("% bought with signal:", [(m, r) for m, r in zip(bought.model, bought.R)])
small = v[(v.ci_low > 0) & ~v.gain_ok & (v.verdict != "reference")]
print("% interval above zero but gain below the minimum:", [(m, r, round(d, 4)) for m, r, d in zip(small.model, small.R, small["diff"])])
ref = v[v.verdict == "reference"].iloc[0]
print(f"% reference: noise {ref.noise_removed:.3f}, kept {ref.kept_100:.3f}, spurious {ref.spurious_100:.3f}")
lv = v[v.base.isin(LEARNED)]
print("% learned rows:", len(lv), "| gain_ok:", int(lv.gain_ok.sum()), "| noise_higher:", int(lv.noise_higher.sum()),
      "| kept_ok:", int(lv.kept_ok.sum()), "| kept_ok and spurious_ok:", int((lv.kept_ok & lv.spurious_ok).sum()))
print("% learned rows with kept_ok, by filter and radius (seeds):")
k = lv[lv.kept_ok].groupby(["base", "R"]).agg(seeds=("seed", "count"), diff_max=("diff", "max"),
                                             spurious_ok=("spurious_ok", "sum"))
print("% " + k.round(3).to_string().replace("\n", "\n% "))

head("ranges of the learned seed means at every radius, with the far stack (text of the radius, seasonal, offset and episode sections)")
att = [b for b in LEARNED if not b.startswith("m3k")]
for col in ("scatter", "noise", "kept", "L25", "L100", "spurious", "sea_all", "offset", "episodes"):
    for label, group in (("learned", LEARNED), ("attention", att), ("attention -aug", [b for b in att if b.endswith("aug")]),
                         ("attention plain", [b for b in att if not b.endswith("aug")])):
        cells = []
        for r in RADII[:-1]:
            s = pd.Series({b: at(mean, b, r, col) for b in group}).dropna()
            cells.append(f"R{r}: {s.min():.3f}-{s.max():.3f} ({s.idxmin()}, {s.idxmax()})" if len(s) else f"R{r}: --")
        print(f"% {col}, {label}: " + "; ".join(cells))
    print(f"% {col}, far stack: " + "; ".join(f"R{r}: {at(mean, 'fs', r, col):.3f}" for r in RADII))
lo = allm.loc[LEARNED]
print(f"% offset, learned, every seed: R=0 {lo.xs(0.0, level='R').offset.min():.3f}-{lo.xs(0.0, level='R').offset.max():.3f}; "
      f"every radius {lo.offset.min():.3f}-{lo.offset.max():.3f}")
