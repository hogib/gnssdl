"""Every results number of the paper, from a results folder.

    uv run python scripts/paper_numbers.py [--results data/runs] [--period validation] [-o paper/generated]

Reads only saved result files under <results> (scores, signal/<period>/*.csv,
verdict_<period>.csv); nothing is filtered or scored here. Writes

    numbers.tex        one \\setnum{key}{value} per number; the text prints it with \\N{key}
    tab_criterion.tex  the rows of the success-criterion table
    claims.txt         every statement of the text that the numbers could falsify: TRUE or FALSE
    numbers_provenance.json   argv, commit, versions, input hashes

After new results: run this, run scripts/draft_figures.py, read claims.txt.
A FALSE line names a sentence that must be rewritten by hand. Exits 1 if a
number cannot be computed, 2 if a claim is false (the files are still written).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gnssdl.bench import signal as bsig

C3 = [f"c3-k{k}p{p}" for k in (1, 4, 8) for p in (1, 2, 3)]
NEAR16 = ["m1", "m2", "m3a", "m3b", "m4a", "m4b"]          # classical, 16 nearest stations
NEAR = ["m1", "m1k64", "m1k256", "m2", "m3a", "m3b", "m4a", "m4b"]
LEARNED = ["m3k", "m3k256", "m5", "m5aug", "m6r16", "m6r16aug", "m6r64", "m6r64aug", "m6r256", "m6r256aug",
           "m6", "m6aug", "m6r", "m6raug"]
ATT = [b for b in LEARNED if not b.startswith("m3k")]
ATT_PLAIN = [b for b in ATT if not b.endswith("aug")]
ATT_AUG = [b for b in ATT if b.endswith("aug")]
ALL = ["c1", *C3, "m2self", "fs", "d1", *NEAR, *LEARNED]   # the 35 configurations
RADII = [0, 10, 25, 50, 100, 200, 400]
# display names: the macros of the paper's main.tex
TEX = {"fs": r"\fFS", "c1": r"\fCone", "m2self": r"\fMtwoself", "d1": r"\fDone", "m1": r"\fMone{} (16)",
       "m1k64": r"\fMone{} (64)", "m1k256": r"\fMone{} (256)", "m2": r"\fMtwo", "m3a": r"\fMthreea",
       "m3b": r"\fMthreeb", "m4a": r"\fMfoura", "m4b": r"\fMfourb", "m3k": r"\fMthreek{} (16)",
       "m3k256": r"\fMthreek{} (256)", "m5": r"\fMfive", "m5aug": r"\fMfive\planted",
       "m6r16": r"\fMsixN{} (16)", "m6r16aug": r"\fMsixN{} (16)\planted", "m6r64": r"\fMsixN{} (64)",
       "m6r64aug": r"\fMsixN{} (64)\planted", "m6r256": r"\fMsixN{} (256)",
       "m6r256aug": r"\fMsixN{} (256)\planted", "m6": r"\fMsix", "m6aug": r"\fMsix\planted",
       "m6r": r"\fMsixr", "m6raug": r"\fMsixr\planted"}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def tex_name(base: str) -> str:
    if base.startswith("c3"):
        k, p = int(base[4]), int(base[6])
        return rf"\fCthree, {k} region{'s' if k > 1 else ''}, {p} comp."
    return TEX[base]


def own_r(base: str) -> float:
    """The radius a filter is listed at in the R = 0 results."""
    return 400.0 if base == "d1" else (-1.0 if base in ("m0", "c1", *C3) else 0.0)


def split_label(label: str) -> tuple[str, int]:
    m = re.match(r"^(.*)-s(\d+)$", label)
    return (m.group(1), int(m.group(2))) if m else (label, 0)


class Results:
    """The saved results of one period as tables indexed by (base, seed, R)."""

    def __init__(self, root: Path, period: str):
        self.root, self.period, self.used = root, period, []
        self.inj, self.sea, self.off, self.eps, self.noi = (self._signal(k) for k in
                                                           ("injections", "seasonal", "offsets", "episodes", "noise"))
        files = sorted(root.glob("*/scores/*.csv"))
        self.used += files
        sc = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        self.sc = self._label(sc[sc.split == period].copy())
        path = root / f"verdict_{period}.csv"
        self.used.append(path)
        self.verdict = self._label(pd.read_csv(path))
        self.configs = {}
        for p in sorted(root.glob("*/scores/*.json")):
            self.used.append(p)
            self.configs[p.stem] = {(-1.0 if c.get("radius_km") is None else float(c["radius_km"])): c
                                    for c in json.loads(p.read_text())}
        rows: dict = {}
        for key, g in self.inj.groupby(["base", "seed", "R"]):
            row = {"kept": g.rho.median(), "spurious": g.spurious_max.median(), "n": len(g)}
            for width, gg in g.groupby("footprint_km"):
                row[f"L{width:g}"] = gg.rho.median()
                row[f"sp{width:g}"] = gg.spurious_max.median()
            for amp, gg in g.groupby("amplitude_mm"):
                row[f"A{amp:g}"] = gg.rho.median()
            rows[key] = row
        for key, g in self.sea.groupby(["base", "seed", "R"]):
            rows.setdefault(key, {}).update(seasonal=g.rho_all.median(), sea_n=len(g))
        for key, g in self.off.groupby(["base", "seed", "R"]):
            rows.setdefault(key, {})["offset"] = g.kept.median()
        for key, g in self.eps.groupby(["base", "seed", "R"]):
            s = bsig.episode_summary(g)
            s = s[s.timing == ("gnss" if period == "validation" else "tremor")]
            if len(s):
                rows.setdefault(key, {})["episodes"] = float(s.retained.iloc[0])
        for key, g in self.noi.groupby(["base", "seed", "R"]):
            rows.setdefault(key, {}).update(noise=g.noise_removed.iloc[0], noise_n=g.stations.iloc[0])
        fast = self.sc.pivot_table(index=["base", "seed", "R"], columns="pattern", values="nrmse_fast")
        for key, r in fast.iterrows():
            rows.setdefault(key, {}).update({k: r[k] for k in ("scatter", "block", "station") if k in r})
        self.all = pd.DataFrame.from_dict(rows, orient="index")
        self.all.index.names = ["base", "seed", "R"]
        by = self.all.groupby(level=["base", "R"])
        self.mean, self.spread = by.mean(), by.agg(lambda s: s.max() - s.min())

    @staticmethod
    def _label(df: pd.DataFrame) -> pd.DataFrame:
        parts = df.model.astype(str).map(split_label)
        df["base"], df["seed"] = parts.str[0], parts.str[1]
        df["R"] = df.radius_km.fillna(-1.0)
        return df

    def _signal(self, kind: str) -> pd.DataFrame:
        files = sorted(self.root.glob(f"*/signal/{self.period}/{kind}.csv"))
        if not files:
            raise SystemExit(f"no {kind}.csv of the {self.period} period under {self.root}")
        self.used += files
        return self._label(pd.concat([f for f in (pd.read_csv(p) for p in files) if len(f)], ignore_index=True))

    def v(self, base: str, col: str, r: float | None = None, seed: int | str = 0) -> float:
        """One value: seed 0 by default, or seed="mean" / "spread" over the seeds."""
        r = own_r(base) if r is None else float(r)
        table = {"mean": self.mean, "spread": self.spread}.get(str(seed))
        x = self.all.loc[(base, seed, r), col] if table is None else table.loc[(base, r), col]
        if not np.isfinite(x):
            raise KeyError(f"{base} R={r:g} {col} ({seed}) is not a number")
        return float(x)

    def has(self, base: str, r: float, col: str = "L100") -> bool:
        return (base, float(r)) in self.mean.index and np.isfinite(self.mean.loc[(base, float(r)), col])


def build(res: Results) -> tuple[dict[str, str], list[tuple[str, bool]], str]:
    num: dict[str, str] = {}
    claims: list[tuple[str, bool]] = []
    v = res.v

    def put(key: str, text) -> None:
        if not re.fullmatch(r"[a-z0-9-]+", key) or key in num:
            raise SystemExit(f"bad or repeated key {key!r}")
        num[key] = str(text)

    def pct(x: float) -> str:               # a fraction as a percentage with one decimal
        return f"{100 * x:.1f}"

    def f(x: float, nd: int = 2) -> str:
        return f"{x:.{nd}f}"

    def rng(values, fmt=f) -> str:          # "a--b" of the formatted extremes
        return f"{fmt(min(values))}--{fmt(max(values))}"

    def claim(text: str, ok) -> None:
        claims.append((text, bool(ok)))

    def word(n: int) -> str:
        return WORDS[n] if 0 <= n < len(WORDS) else str(n)

    noise0 = {b: v(b, "noise") for b in ALL}
    kept0 = {b: v(b, "L100") for b in ALL}
    fsn, fsk = noise0["fs"], kept0["fs"]

    # ---- station and mask counts (Table 1), planted transients, seasonal amplitudes
    put("n-scored-noise", int(v("fs", "noise_n")))
    put("n-scored-seasonal", int(v("fs", "sea_n")))
    m0 = res.sc[(res.sc.base == "m0")].set_index("pattern")
    put("mask-cells", " / ".join(f"{int(m0.loc[p, 'cells']):,}" for p in ("scatter", "block", "station")))
    put("m0-mask-error", f(float(m0.loc["scatter", "nrmse_fast"]), 3))
    dropped = sorted(d["sta"] for d in res.configs["m1"][0.0]["scoring_qc_dropped"])
    put("qc-dropped-count", word(len(dropped)))
    put("qc-dropped-names", ", ".join(dropped[:-1]) + " and " + dropped[-1] if len(dropped) > 1 else dropped[0])
    n_inj = res.all.n.dropna()
    put("planted-with-station", f"{int(n_inj.min())}--{int(n_inj.max())}" if n_inj.min() != n_inj.max()
        else str(int(n_inj.min())))
    z = res.inj[(res.inj.model == "fs") & (res.inj.R == 0)]
    put("planted-stations-by-width", ", ".join(f"{x:g}" for x in z.groupby("footprint_km").stations.median().iloc[:-1])
        + f" and {z.groupby('footprint_km').stations.median().iloc[-1]:g}")
    s0 = res.sea[res.sea.model == "m0"]
    put("seasonal-amplitudes", f"{s0.annual_e_mm.median():.2f}, {s0.annual_n_mm.median():.2f} and "
                               f"{s0.annual_u_mm.median():.2f}")

    # ---- slow-slip episodes: the list scored (far stack, R = 0)
    z = res.eps[(res.eps.model == "fs") & (res.eps.R == 0)]
    table = bsig.episode_table(z)
    summary = bsig.episode_summary(z).iloc[0]
    put("episodes-scored", word(int(len(table))))
    put("episodes-enough-stations", word(int((table.stations >= 10).sum())).capitalize())
    put("episodes-counted", word(int(summary.episodes)))
    put("episodes-counted-num", int(summary.episodes))
    put("episode-station-rows", f"{int(summary.stations):,}")

    # ---- tuned settings of the classical filters at R = 0
    def length(label: str) -> str:
        x = float(res.configs[label][0.0]["length_km"])
        return "infinity" if np.isinf(x) else f"{x:g}~km"

    for label, key in (("m1", "m1-length"), ("m1k64", "m1k64-length"), ("m1k256", "m1k256-length"),
                       ("m2", "m2-length")):
        put(key, length(label))
    put("m2-k", f"{float(res.configs['m2'][0.0]['k']):g}")
    flat = []
    for label in ("m1", "m1k64", "m1k256"):
        curve = {float(k): x for k, x in res.configs[label][0.0]["validation_curve"].items()}
        best = min(curve.values())
        flat.append(max(x - best for k, x in curve.items() if k >= 50))
    put("m1-length-flatness", f(max(flat), 3))
    claim("5.3: the tuned length scale of the weighted mean over 16 neighbors is infinite (a sentence explains "
          "what that means)", np.isinf(float(res.configs["m1"][0.0]["length_km"])))
    claim("03 filters: the weighted mean's validation criterion is within "
          f"{num['m1-length-flatness']} of its best value for every length scale of 50 km or more", max(flat) < 0.01)

    # ---- 4.1 noise removed against signal kept
    put("fs-noise", pct(fsn))
    put("fs-kept", f(fsk, 3))
    put("fs-kept-short", f(fsk))
    put("c1-noise", pct(noise0["c1"]))
    put("c1-kept", f(kept0["c1"], 3))
    top = max(ALL, key=lambda b: noise0[b])
    put("c3k8p3-noise", pct(noise0["c3-k8p3"]))
    put("c3k8p3-kept", f(kept0["c3-k8p3"]))
    claim("4.1: the regional pPCA with eight regions and three components removes the most noise of any filter",
          top == "c3-k8p3")
    put("m2self-noise", pct(noise0["m2self"]))
    put("m2self-kept", f(kept0["m2self"]))
    loo = [b for b in ALL if b not in ("c1", "m2self", *C3)]
    put("m3k256-noise", pct(noise0["m3k256"]))
    put("m3k256-kept", f(kept0["m3k256"]))
    claim("4.1: among the leave-one-out filters the learned kernel over 256 neighbors removes the most noise",
          max(loo, key=lambda b: noise0[b]) == "m3k256")
    put("near16-noise-range", rng([noise0[b] for b in NEAR16], pct))
    put("near16-kept-range", rng([kept0[b] for b in NEAR16]))
    put("near16-kept-min", f(min(kept0[b] for b in NEAR16)))
    claim("4.1: every classical filter over the 16 nearest stations removes less noise than the far stack",
          all(noise0[b] < fsn for b in NEAR16))
    claim("4.1: the filters that remove the most noise keep the least signal (the three with most noise removed "
          "keep less than half of what the far stack keeps)",
          all(kept0[b] < 0.5 * fsk for b in sorted(ALL, key=lambda b: noise0[b])[-3:]))
    plain = [v(b, "L100", seed="mean") for b in ATT_PLAIN]
    aug = [v(b, "L100", seed="mean") for b in ATT_AUG]
    put("att-plain-kept-range", rng(plain))
    put("att-aug-kept-range", rng(aug))
    claim("4.1: the attention filters trained with planted transients still keep less than the far stack "
          "(seed means)", max(aug) < fsk)
    att_noise = [v(b, "noise", seed="mean") - fsn for b in ATT]
    claim("4.1: the attention filters remove about as much noise as the far stack (seed means from "
          f"{100 * min(att_noise):+.1f} to {100 * max(att_noise):+.1f} percentage points; within 1.5)",
          max(abs(x) for x in att_noise) < 0.015)

    # ---- 4.2 transient width
    for width in (10, 25, 50):
        put(f"fs-kept-l{width}", f(v("fs", f"L{width}"), 3))
    put("c1-fs-width-diff", f(max(abs(v("c1", f"L{w}") - v("fs", f"L{w}")) for w in (10, 25, 50, 100)), 3))
    put("m1-kept-l25", f(v("m1", "L25")))
    put("m1-kept", f(kept0["m1"]))
    for b in ("m1", "m1k64", "m1k256"):
        put(f"{b}-kept-long", f(kept0[b], 3))
    claim("4.2: the weighted mean keeps more of 100-km transients with more neighbors",
          kept0["m1"] < kept0["m1k64"] < kept0["m1k256"])
    for k, key in ((1, "one"), (4, "four"), (8, "eight")):
        put(f"c3-{key}-kept-range", rng([kept0[f"c3-k{k}p{p}"] for p in (1, 2, 3)]))
    claim("4.2: the regional pPCA keeps less as its regions get smaller",
          min(kept0[f"c3-k1p{p}"] for p in (1, 2, 3)) > max(kept0[f"c3-k4p{p}"] for p in (1, 2, 3))
          and min(kept0[f"c3-k4p{p}"] for p in (1, 2, 3)) > max(kept0[f"c3-k8p{p}"] for p in (1, 2, 3)))
    put("fs-spurious-all", f(v("fs", "spurious"), 3))
    att_sp = [v(b, "spurious", seed="mean") for b in ATT]
    put("att-spurious-all-range", rng(att_sp))
    claim("4.2: every attention filter creates more spurious signal than the far stack over all planted "
          "transients (seed means)", min(att_sp) > v("fs", "spurious"))
    att_sp100 = {b: v(b, "sp100", seed="mean") for b in ATT_AUG}
    put("att-aug-spurious-100-below-fs", word(sum(x < v("fs", "sp100") for x in att_sp100.values())))
    for b in ("m5", "m5aug"):
        put(f"{b}-kept-a2", f(v(b, "A2")))
        put(f"{b}-kept-a10", f(v(b, "A10")))
    claim("4.2: the local attention filters keep more of larger transients",
          v("m5", "A10") > v("m5", "A2") and v("m5aug", "A10") > v("m5aug", "A2"))
    # Exact for a linear filter; the medians still differ a little because each amplitude is
    # planted at its own centres, so the check allows 0.02 (the attention filters differ by 0.15).
    claim("4.2: for the far stack the fraction kept does not depend on the amplitude (medians "
          f"{v('fs', 'A2'):.3f} at 2 mm and {v('fs', 'A10'):.3f} at 10 mm, within 0.02)",
          abs(v("fs", "A10") - v("fs", "A2")) < 0.02)

    # ---- 4.3 exclusion radius
    put("fs-kept-r100", f(v("fs", "L100", 100), 3))
    put("fs-kept-r400", f(v("fs", "L100", 400), 3))
    put("fs-noise-r100", pct(v("fs", "noise", 100)))
    put("fs-noise-r400", pct(v("fs", "noise", 400)))
    put("fs-noise-price-r400", pct(fsn - v("fs", "noise", 400)))
    claim("4.3: a larger exclusion radius buys signal at the cost of noise removed (far stack)",
          v("fs", "L100", 400) > v("fs", "L100", 100) > fsk and v("fs", "noise", 400) < v("fs", "noise", 100) < fsn)
    below = all(res.mean.loc[(b, float(r)), "L100"] < v("fs", "L100", r)
                for b in LEARNED for r in RADII[:-1] if res.has(b, r))
    claim("4.3: no learned filter keeps as much of 100-km transients as the far stack at the same radius, "
          "up to 200 km (seed means)", below)
    put("learned-kept-r400-min", f(min(res.mean.loc[(b, 400.0), "L100"] for b in LEARNED if res.has(b, 400)), 3))
    put("m3k256-noise-gain", pct(noise0["m3k256"] - fsn))
    put("m3k256-noise-gain-r400", pct(v("m3k256", "noise", 400) - v("fs", "noise", 400)))
    claim("4.3: the learned kernel over 256 neighbors removes more noise than the far stack at every radius",
          all(v("m3k256", "noise", r) > v("fs", "noise", r) for r in RADII))

    # ---- 4.4 training seeds
    put("seed-spread-noise", pct(max(v(b, "noise", seed="spread") for b in LEARNED)))
    put("seed-spread-mask", f(max(v(b, "scatter", seed="spread") for b in LEARNED), 3))
    put("seed-spread-kept", f(max(v(b, "L100", seed="spread") for b in LEARNED)))
    seeds = res.all.xs(0.0, level="R").L100
    claim("4.4: for every attention filter the three seeds of the planted version keep more of 100-km transients "
          "than the three seeds of the plain version",
          all(seeds[b + "aug"].min() > seeds[b].max() for b in ATT_PLAIN))
    claim("4.4: no seed of any learned filter keeps as much of 100-km transients as the far stack",
          max(seeds[b].max() for b in LEARNED) < fsk)
    claim("4.4: the seed changes the fraction kept far more than the noise measures (kept spread at least ten "
          "times the noise spread)",
          max(v(b, "L100", seed="spread") for b in LEARNED) > 10 * max(v(b, "noise", seed="spread") for b in LEARNED))
    put("aug-kept-gain", f(float(np.mean([v(b + "aug", "L100", seed="mean") - v(b, "L100", seed="mean")
                                           for b in ATT_PLAIN])), 1))
    gains = [v(b + "aug", "L100", seed="mean") - v(b, "L100", seed="mean") for b in ATT_PLAIN]
    claim(f"5 discussion: planted training raises the fraction kept by about {num['aug-kept-gain']} for every "
          "attention filter (each gain within 0.1 of that)",
          all(abs(g - float(num["aug-kept-gain"])) <= 0.1 for g in gains))
    put("aug-noise-cost", pct(max(v(b, "noise", seed=s) - v(b + "aug", "noise", seed=s)
                                  for b in ATT_PLAIN for s in (0, 1, 2))))      # largest over filters and seeds

    # ---- 4.5 real signals
    eps0 = {b: v(b, "episodes") for b in ALL if b not in LEARNED}
    eps_learned = [v(b, "episodes", seed="mean") for b in LEARNED]
    put("fs-episodes", f(eps0["fs"]))
    put("near-episodes-range", rng([eps0[b] for b in NEAR]))
    put("learned-episodes-range", rng(eps_learned))
    put("c3k1p1-episodes", f(eps0["c3-k1p1"]))
    put("c3k8p3-episodes", f(eps0["c3-k8p3"]))
    everything = pd.DataFrame({"kept": pd.Series(kept0), "eps": pd.Series({b: v(b, "episodes") for b in ALL})})
    rho = float(everything.kept.rank().corr(everything.eps.rank()))
    put("episodes-kept-spearman", f(rho))
    claim(f"4.5: the slow-slip episodes rank the filters as the planted transients do (Spearman {rho:.2f} over "
          "the 35 configurations, at least 0.8)", rho >= 0.8)
    claim("4.5: the far stack keeps more of the slow-slip displacement than every nearest-neighbor and learned "
          "filter", eps0["fs"] > max(*[eps0[b] for b in NEAR], *eps_learned))
    sea = [v(b, "seasonal", seed="mean") for b in ALL]      # seed means for the learned filters
    put("seasonal-min", f(min(sea)))
    put("seasonal-max", f(max(sea)))
    put("fs-seasonal", f(v("fs", "seasonal"), 3))
    put("fs-seasonal-r400", f(v("fs", "seasonal", 400)))
    put("c1-seasonal", f(v("c1", "seasonal"), 3))
    claim("4.5: every filter removes most of the seasonal cycle (keeps less than half)", max(sea) < 0.5)
    off = {b: v(b, "offset") for b in ALL}
    put("offset-larger-count", sum(x > 1 for x in off.values()))
    put("fs-offset", f(off["fs"]))
    rows = res.off[(res.off.model == "fs") & (res.off.R == 0)]
    put("offset-count", word(len(rows)))
    put("offset-mm", f(float(rows.offset_mm.iloc[0])))
    claim("4.5 and methods: the period holds exactly one real offset (the sentences are written for one)",
          len(rows) == 1)

    # ---- 4.6 success criterion
    vd = res.verdict
    others = vd[vd.verdict != "reference"]
    put("verdict-rows", len(others))
    put("verdict-better", int((vd.verdict == "better").sum()))
    claim("4.6 and abstract: no filter is better than the far stack under the success criterion, at any radius "
          "or seed", (vd.verdict == "better").sum() == 0)
    bought = others[others.verdict == "noise gain bought with signal"]
    put("verdict-bought", len(bought))
    put("verdict-bought-m3k256", word(int((bought.base == "m3k256").sum())))
    put("verdict-bought-c3", word(int(bought.base.str.startswith("c3").sum())))
    claim("4.6: the combinations reported as bought with signal are the learned kernel over 256 neighbors, "
          "settings of the regional pPCA and the robust median with target, and nothing else",
          set(bought.base.map(lambda b: "c3" if b.startswith("c3") else b)) == {"m3k256", "c3", "m2self"})
    small = others[(others.ci_low > 0) & ~others.gain_ok]
    put("verdict-small-gain", word(len(small)))
    put("c1-noise-gain", f(noise0["c1"] - fsn, 3))
    claim("4.6: the network mean gains less than 0.01 with an interval that excludes zero", "c1" in set(small.base))
    lv = others[others.base.isin(LEARNED)]
    put("verdict-learned-rows", len(lv))
    put("verdict-learned-kept-ok", int(lv.kept_ok.sum()))
    put("verdict-learned-kept-ok-min-radius", f"{lv[lv.kept_ok].R.min():g}" if lv.kept_ok.any() else "--")
    ok0 = lv[lv.kept_ok & (lv.R == 0)]
    put("verdict-learned-kept-ok-r0", word(len(ok0)).capitalize())
    claim("4.6: none of the learned combinations that meet the retention condition removes more noise than the "
          "far stack at a radius of zero with an interval that excludes zero", not (lv[lv.kept_ok].ci_low > 0).any())
    claim("4.6: the learned combinations that meet the retention condition at a radius of zero are two or more, "
          "all attention filters trained with planted transients (the sentence is written for that)",
          len(ok0) >= 2 and ok0.base.isin(ATT_AUG).all())
    seed_spread = max(v(b, "noise", seed="spread") for b in LEARNED)
    claim("3 protocol: the largest spread of noise removed between the seeds of one filter at R = 0 is still below "
          f"the minimum gain of 0.01 (spread {seed_spread:.4f}; the constant was set on earlier results)",
          seed_spread < 0.01)

    # ---- discussion and conclusions
    lo, hi = min(eps0[b] for b in NEAR), max(eps0[b] for b in NEAR)
    claim("5 discussion: the nearest-neighbor filters keep between a quarter and six tenths of the "
          f"slow-slip displacement ({lo:.2f} to {hi:.2f})", 0.2 <= lo <= 0.3 and 0.55 <= hi <= 0.65)
    share = 1 - v("c1", "seasonal")
    claim(f"4.5 and discussion: about nine tenths of the seasonal cycle is shared by the network ({share:.2f})",
          0.85 <= share <= 0.95)
    claim("abstract and conclusions: the smallest fraction kept of a 100-km transient among all filters is that "
          f"of the 16-nearest classical filters ({num['near16-kept-min']})",
          min(kept0.values()) >= min(kept0[b] for b in NEAR16) - 0.005)

    # ---- the criterion table: R = 0, seed 0, filters with noise removed at least the far stack's
    own = np.array([b in ALL and r == own_r(b) for b, r in zip(vd.base, vd.R)])
    v0 = vd[(vd.seed == 0) & own]
    v0 = v0[(v0.base != "d1")].sort_values("noise_removed", ascending=False)
    ref = v0[v0.base == "fs"].iloc[0]

    def signed(x: float) -> str:
        r = round(x, 3)
        return "0.000" if r == 0 else (f"+{r:.3f}" if r > 0 else f"$-${-r:.3f}")

    short = {"noise gain bought with signal": "bought with signal"}
    lines = [rf"\fFS & {ref.noise_removed:.3f} & -- & {ref.kept_100:.3f} & {ref.spurious_100:.3f} & reference \\",
             r"\midrule"]
    for x in v0[(v0.base != "fs") & (v0.noise_removed.round(3) >= round(ref.noise_removed, 3))].itertuples():
        lines.append(f"{tex_name(x.base)} & {x.noise_removed:.3f} & {signed(x.diff)} [{signed(x.ci_low)}, "
                     f"{signed(x.ci_high)}] & {x.kept_100:.3f} & {x.spurious_100:.3f} & "
                     rf"{short.get(x.verdict, x.verdict)} \\")
    return num, claims, "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Every results number of the paper, from a results folder")
    ap.add_argument("--results", type=Path, default=Path("data/runs"))
    ap.add_argument("--period", choices=["validation", "test"], default="validation")
    ap.add_argument("-o", "--out", type=Path, default=Path("paper/generated"))
    args = ap.parse_args()
    if args.period != "validation":
        from gnssdl.bench.freeze import require
        require(args.period)
    res = Results(args.results, args.period)
    try:
        num, claims, table = build(res)
    except KeyError as err:
        print(f"a number could not be computed: {err}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.period == "validation" else f"_{args.period}"
    prefix = "" if args.period == "validation" else f"{args.period}-"
    head = (f"%% Written by scripts/paper_numbers.py of gnssdl from {args.results} ({args.period} period). "
            "Do not edit: run the script again.\n")
    (args.out / f"numbers{suffix}.tex").write_text(
        head + "".join(f"\\setnum{{{prefix}{k}}}{{{x}}}\n" for k, x in num.items()))
    (args.out / f"tab_criterion{suffix}.tex").write_text(head + table)
    false = [text for text, ok in claims if not ok]
    (args.out / f"claims{suffix}.txt").write_text(
        f"Statements of the text checked against {args.results} ({args.period} period).\n"
        f"{len(claims) - len(false)} true, {len(false)} FALSE.\n\n"
        + "".join(f"{'TRUE ' if ok else 'FALSE'}  {text}\n" for text, ok in claims))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    prov = {"argv": sys.argv, "period": args.period, "commit": commit, "dirty": dirty,
            "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__},
            "numbers": len(num), "claims_false": false,
            "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(res.used))}}
    (args.out / f"numbers_provenance{suffix}.json").write_text(json.dumps(prov, indent=1))
    print(f"{len(num)} numbers, {len(claims)} claims checked, {len(false)} false -> {args.out}")
    for text in false:
        print(f"FALSE  {text}")
    return 2 if false else 0


if __name__ == "__main__":
    raise SystemExit(main())
