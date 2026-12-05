# 00 — Benchmark contract

Everything every model shares. A model that needs to deviate from this
document is not comparable and must say so in its own doc.

## 0. Signal and nuisance

The benchmark's target is fixed here so that "good filtering" has one
meaning.

- Signal (to be kept): tectonic and other aseismic transients — slow slip,
  creep events, afterslip and other postseismic deformation, volcanic and
  magmatic deformation, and coseismic offsets.
- Nuisance (to be removed): common-mode error from processing (orbits,
  clocks, reference frame) and environmental loading (atmospheric,
  hydrological, non-tidal ocean), plus station-specific noise.

Loading is a real geophysical signal and the object of other studies; here
it is nuisance because it is not the target. A filter that removes shared
loading is doing its job. Daily loading products (Li et al. 2025, e.g. GFZ
or EOST) can be used to measure how much of the removed common mode is
loading.

## 1. The data cube

Built once by `gnssdl build` (module `gnssdl.dataset`), stored as
`data/cube/california.npz`.

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `r` | S × T × 3 | float32 | Residual displacement in mm (E, N, U). NaN where missing. |
| `sigma` | S × T × 3 | float32 | NGL formal 1σ in mm. NaN where missing. |
| `avail` | S × T | bool | Observation exists and passed outlier screening. |
| `sta` | S | str | 4-char station ids, sorted. |
| `lat`, `lon` | S | float64 | Degrees, lon in −180..180. |
| `days` | T | datetime64[D] | Daily grid, 2008-01-01 … last NGL epoch. |
| `radii` | NR | float32 | Exclusion radii R in km: 0, 10, 25, 50, 100, 200, 400 (§1.2). |
| `nbr_idx` | NR × S × K | int32 | For each R, indices of the K = 16 nearest stations with R < d ≤ R + 300 km, nearest first; −1 pads. |
| `nbr_dist` | NR × S × K | float32 | Great-circle distance, km. |
| `nbr_az` | NR × S × K | float32 | Azimuth from station to neighbour, radians. |
| `split_day` | T | int8 | 0 train, 1 validation, 2 test. |
| `split_sta` | S | int8 | 0 normal, 1 held-out station. |
| `exclude` | S × T | bool | Cells barred from training (Ridgecrest window). |

S ≈ 1,381, T ≈ 6,900; the cube is ~80 MB per float array.

### 1.1 How `r` is made

Per station and component, `gnssdl.model.departure` fits
constant + rate + annual + semi-annual + Heaviside steps by least squares,
and `r` is the series minus constant, rate and the removable steps.

- Seasonal cycle (changed 2026-11-05): the annual and semi-annual terms are
  estimated so that the rate is not biased by a partial cycle, but they are
  added back, like the earthquake offsets. `r` therefore carries each
  station's seasonal cycle, and what a filter does to it is measured
  directly (§5.6). Before 2026-11-05 the fitted harmonic was removed; every
  result produced before that date is from that processing and is
  superseded by the rebuild. The fitted coefficients are still stored in
  the cube (`seasonal`, S × 3 × 4) for reference.
- The fit uses training days only (`split_day == 0`, not `exclude`). A
  station with fewer than 365 training epochs is fitted on its first 730
  available days instead and is forced into `split_sta = 1`, so its baseline
  never touches data a model is scored on as "seen".
- Equipment steps (NGL `steps.txt` type 1) are estimated and removed
  everywhere, including after the training period (local ±30-day jump
  estimate, as in `departure`).
- Earthquake steps (type 2) are not removed. They are spatially coherent and
  the models should learn to predict them from neighbours.
- Screening: a value more than 5 robust σ (1.4826 × MAD of a 61-day running
  window) from the running median is set to missing.
- Fallback fit (stations with < 365 training epochs): the first 730 days or
  the first 365 epochs of the record, whichever reaches further.
- Station QC: a second fit removes earthquake steps too, so real coseismic
  offsets don't count. A station is dropped if its robust scale on the fit
  epochs exceeds 10 mm horizontal or 30 mm vertical. This removes
  non-tectonic site motion: groundwater subsidence (Central Valley), unstable
  monuments, landslides, volcanic sources. The dropped list, with scales and
  coordinates, is written to the cube's `.json` summary for review.
- Twins: stations closer than 1 km are one site; only the one with the most
  station-days is kept, so no model can copy a co-located antenna and no
  "unseen" station has a twin in training.

Known limitation (accepted): two preprocessing steps look at a station's
surrounding days in every period, including days that later become hidden
evaluation cells. These are the local jump estimate for equipment changes
after the training period (±30 days) and outlier screening (61-day running
median). Neither uses another station or any label, and the effect on a
visible cell is at most a small constant shift (an equipment jump estimate)
or the removal of a spike. The cube is built once, before masks exist, so
this is not reproduced per mask. Results should mention it.

### 1.2 Exclusion radius

Neighbours closer than R to the target are never used to predict it. R is an
experimental variable, not a hyper-parameter: every model is run and scored
at each R in `radii` = {0, 10, 25, 50, 100, 200, 400} km. R = 400 km
reproduces the fixed distance of Bachelot et al. (2025).

- Why: shared network noise is coherent over hundreds of km, while a
  transient of footprint L reaches stations only out to roughly L. Excluding
  near neighbours should keep more transient signal at the cost of removing
  less noise. The trade-off as a function of R is one of the main results.
- Large R also mimics a sparse network: California at R = 50–100 km
  resembles Türkiye's NGL network (median nearest neighbour ~62 km). This
  makes the sweep the first step of any transfer study.
- Neighbours are searched up to 300 km beyond R (700 km at R = 400); every
  station keeps 16 neighbours at every radius in the current cube. Every
  score table still reports, per R, the median neighbour count and the
  fraction of predictions that fell back (see each model doc), since a
  sparser network may run short.

### 1.3 Temporal context

Which days a prediction for target i at day t may use:

| Mode | Neighbours' data | Target's own unhidden data |
|---|---|---|
| `same-day` | day t only | none |
| `causal` | days ≤ t | days < t (only if own-history is on) |
| `two-sided` | whole window | whole window (only if own-history is on) |

Own-history is a separate on/off switch. With it on, a model can carry a
transient's onset from the target's visible days into the hidden ones, which
moves signal from the residual into the prediction (absorption through time
rather than space). It is therefore off for every signal-preservation test
(§5) and for producing cleaned series (§2.1). It may be on only for the
gap-filling scores (`scatter`, `block`), and results always state which
setting was used.

M1–M3 are `same-day` by construction. M4 is `two-sided` (non-causal
filters). M5 is run in all three modes, with and without own-history. The
`causal` mode is the one the later continual detector needs.

### 1.4 Splits

| Name | Days |
|---|---|
| train | 2008-01-01 – 2019-12-31 |
| validation | 2020-01-01 – 2021-12-31 |
| test | 2022-01-01 – freeze date, or end |
| prospective | after the freeze date (`gnssdl build --freeze-date`) |

Decisions use the validation years only: hyper-parameters, design choices,
model selection and any change to the scoring rules. The test years were
looked at while the scoring rules were being revised (October 2026), so they
are no longer untouched; they remain for reporting. The final, untouched
evaluation is prospective: freeze the method on a date, rebuild the cube
later with `--freeze-date` so that days recorded afterwards become split 3,
and score them once. `gnssdl bench report` defaults to validation and
prints a reminder when another split is shown.

Method freeze: 2026-10-11 (commit `32055dc`; its git tag `freeze-2026-10-11`
was deleted on 2026-11-13, so that no tag suggests a freeze in force) froze the data
processing, models, training, hyper-parameters and scoring rules, with
results reported on the test years. LIFTED 2026-10-30: a post-freeze deep
model (M6) was added, the scoring was extended (velocity repeatability,
spurious extent, seasonal kept) and the test years had already been
looked at, so the freeze no longer protects anything. From 2026-10-30 the
whole California data set, all years and all stations, is DEVELOPMENT data:
the split names above are kept for the harness and the tables, but no claim
rests on the test years being untouched. The held-out evaluation is a
different network, chosen and processed once the method is settled, on
which every filter is scored once with the settings chosen on California.
The `--freeze-date` build option and split 3 remain available for a
prospective test on California as a secondary check.

Freeze record, enforced in code from 2026-11-12 (`gnssdl.bench.freeze`):
the author declares a freeze by committing a file `FREEZE` at the
repository root with the line `tag: <git tag>` and creating that tag on the
frozen commit. Every command that can read the test or prospective period
(`bench signal`, `compare`, `verdict`, `intervals` with `--period`,
`bench report --split`, `bench run --period all`, `figures --period`)
refuses it unless the file exists, the tag exists and `src/` is unchanged
since the tag. There is no override. The tag of the lifted freeze was
deleted on 2026-11-13.

METHOD FREEZE of 2026-12-05, declared by the author on the Pacific
Northwest network: tag `freeze-2026-12-05`, named in the `FREEZE` file of
the tagged commit. Frozen with it: `src/`, this contract (the test run is
§1.7), the test manifest `experiments/pnw_test.toml`, and what
`FREEZE.json` records by SHA-256 (the cube and masks of 2026-11-05, the NGL
steps file, the episode lists, 270 checkpoints, the tuned settings of six
classical filters, and the 170 validation result files of the run of 1 to 4
December 2026, which the paper reports). The record was written on the
computation machine, which holds the cube the runs use. The validation
results are final from this point; the test years (2022-01-01 to
2026-10-24) had not been scored or examined by any filter on this network
when the freeze was declared.

- Held-out stations: 10% of stations, chosen by farthest-point sampling over
  station coordinates with seed 0, so they are spread out rather than
  clustered.
- Ridgecrest exclusion: stations within 150 km of (35.77 N, 117.60 W), days
  2019-07-01 – 2020-06-30, have `exclude = True`. No model trains on them.
  They are scored separately (section 5.3).

### 1.5 Training data for learned models

Scoring uses the real residuals `r`, earthquake offsets included. Learned
models (M3 onward) train on something quieter (`gnssdl.bench.train`):

- quiet residuals: `r` minus the earthquake offsets estimated in the
  training-period fit (stored in the cube as `qstep_sta`, `qstep_day`,
  `qstep_amp`);
- training cells: training days, available, outside the Ridgecrest
  exclusion and outside ±30 days of listed M ≥ 6 earthquakes, on stations
  that are not held out;
- per-station normalisation by the robust noise scale.

Why: with offsets of tens to hundreds of centimetres in the training years
(El Mayor-Cucapah, 2010), a squared-error loss would be dominated by a few
stations, and weights that reproduce shared offsets are weights that absorb
signal. Training on quiet data teaches the models the noise, not the signal.

### 1.6 Study network: Pacific Northwest (2026-11-05)

Chosen on 2026-11-05, first as the different network of §1.4 and, later the
same day, as THE study network: the author withdrew California from the
study altogether (clean-room restart with the seasonal cycle kept, §1.1),
examined the Turkish national network (312 NGL stations in 35.5–42.5 N,
25.5–45 E; dense only 2009–Oct 2015, Sep–Dec 2020 and Sep 2022–Apr 2023,
median spacing 63 km; coverage in `data/manifests/turkiye_coverage.csv`)
and set it aside, and chose the PNW for its density and continuity. The
California results, cubes, checkpoints and figures were deleted on both
machines. Everything below that speaks of "scored once at the California
settings" or "transfer of California weights" is superseded: the PNW is
developed on like California was, with the §1.4 split (training 2008–2019,
validation 2020–2021, test 2022 onward, untouched until the author freezes
the method), validation-only decisions, and the full filter set. The
realistic event library (§5.5) is not used for now (author, 2026-11-05):
planted Gaussian transients are the signal test; real offsets and the
slow-slip episodes are secondary checks. The paragraphs below are kept as
the record of the held-out plan and of the data facts.

- Box: 42.5–49.5 N, 125.5–116.0 W (Oregon, Washington, southern British
  Columbia, northern Idaho), stations with at least 1,095 daily solutions in
  DataHoldings: 540 stations, median nearest neighbour 6.2 km (quartiles
  2.1–15.0; California 9.5 km). Manifest `data/manifests/pnw.csv`, series
  fetched 2026-11-05 (download date to be stated with every result).
- Real coverage, from the series themselves (`data/manifests/pnw_coverage.csv`):
  first epoch median 2008-04, last epoch median 2026-10; 10% of stations end
  before mid-2019; median 92% of each station's span has a solution; 98
  stations have a gap longer than a year. Stations with at least 300 days in
  a year: 231 in 2008, 318 in 2013, 356 in 2019, 354–387 in 2020–2024. By the
  California rules (365 training epochs, present in 2020–21 and 2022+) 386
  stations; 20 appear only from 2020 and 27 only from 2022, and the cube's
  fallback fit holds those out.
- Cube: same build, same cube radii 0–400 km and 300-km neighbour cap, same
  screening and step handling, own directory `data/cube/pnw/` (the masks
  file sits beside the cube, so a cube in `data/cube/` would overwrite the
  California masks). Held-out stations and the Ridgecrest exclusion are
  kept by the harness; no PNW station is within 150 km of Ridgecrest, so the
  `ridgecrest` mask pattern is empty there.
  Trial build on 2026-11-05 (nothing scored): 472 of 540 stations kept
  (5 without a baseline, 16 by build QC, 47 co-located twins), 6,865 days
  2008-01-01 to 2026-10-17, coverage 69.4% (California 75.4%), 77 held-out
  stations of which 35 forced by a short training record, median
  neighbours within the 300-km cap 244 at R = 0 and 132 at R = 400 km, no
  station with fewer than 4 at any radius.
- Scoring QC: as §4, from each station's own data and the steps file, on
  the days up to the end of the period scored. No station is dropped by hand.
- What is scored, once: every filter of Table 1 of the report at the
  California settings, at R = 0 and 25 km (and the far stack at every R),
  reconstruction error with bootstrap intervals against the far stack,
  noise removed, planted transients (20 centres per cell), real earthquake
  offsets from the steps file, velocity repeatability and seasonal
  retention. The CFM event library (§5.5) is Southern California only and
  is not run on the PNW.
- Days scored: 2020-01-01 to the end of the cube, pooled; the split names
  stay for the harness. Nothing on the PNW is tuned, selected or looked at
  before the single scoring run; the coverage summary above is the only
  thing read from it so far, and it was read before any filter ran.
- Learned filters (decided 2026-11-05): both. (a) Retrain on the PNW
  training years (2008–2019) with the California hyper-parameters, steps
  and seeds; this is the headline, the method applied to a new network.
  (b) Apply the California weights unchanged; this is the transfer table.
  Checkpoints of (a) live under the PNW results root, never in
  `data/runs/`.
- Real signal (decided 2026-11-05, sources confirmed by the author the same day):
  Cascadia episodic tremor and slip (northern Cascadia roughly every 14
  months, 2–5 mm over 2–4 weeks) as the PNW counterpart of Ridgecrest
  (§5.3): fraction of the observed displacement over a listed episode kept
  at scored stations within the episode's extent, from a published
  catalogue of episode dates and extents, cited as reported. Sources found
  on 2026-11-05 (full notes in `research_notes/cascadia_sse_catalogues.md`,
  DOIs verified through Crossref); use decided:
  - 2008–2017: Michel, Gualandi and Avouac, Pure Appl. Geophys. 176
    (2019), doi:10.1007/s00024-018-1991-x (64 GNSS-derived SSEs, 352
    stations, 2007.0–2017.6) and Nature 574 (2019),
    doi:10.1038/s41586-019-1673-6 (revised 40-event table, Extended Data
    Table 1, with minimum and maximum start and end times). Transcribed
    2026-11-05 into `src/gnssdl/regions/pnw/cascadia_gnss_catalogue.csv`:
    each event's widest window (maximum-duration start and end, decimal
    years converted to dates); latitude extent = 5th–95th percentile of the
    moment rate in the paper's Source Data Fig. 2 (latitude × time) over
    that window; events whose windows overlap are merged into one episode
    (a before/after displacement cannot separate them), giving 24 episodes.
  - 2017–2022: Costantino et al., Commun. Earth Environ. 4, 435 (2023),
    doi:10.1038/s43247-023-01107-7 (78 SSEs 2007–2022 detected on NGL daily
    series). The catalogue file exists only in the authors' GitLab
    repository, which could not be reached on 2026-11-05 (no mirror on
    Zenodo, figshare, GitHub or HAL). CLOSED 2026-12-01: the catalogue was
    not obtained and is not used. No episode is listed between 2017-08 and
    2022-01, so the validation years themselves hold no scored episode;
    the validation run scores the catalogued episodes of the training
    years, which are excluded from all fitting (below and §1.7).
  - 2022–2026: no published per-event GNSS catalogue; episode windows from
    the PNSN tremor catalogue (Wech, J. Geophys. Res. 126, 2021,
    doi:10.1029/2021JB022523; export tremor_events-2010-2025.csv from the
    CRESCENT transient-detection benchmark, Zenodo
    doi:10.5281/zenodo.21891950, CC BY 4.0, covering 2009-12-23 to
    2026-01-18). Clustering, fixed 2026-11-05 (`gnssdl.bench.episodes`): a
    (0.5° latitude bin, day) cell is active with ≥ 20 epicentres; active
    cells in adjacent bins within 3 days form one episode; an episode keeps
    ≥ 7 days and ≥ 1,500 epicentres; its extent is the 5th–95th percentile
    of its epicentres' latitude. From 2022-01-01 this gives 31 episodes, 26
    reaching the box; the three largest northern ones match the PNSN Tremor
    Log dates (2022-03-20 to 04-07, 2023-04-05 to 04-30, 2024-08-08 to
    09-05) to within a few days. Run on 2010–2021 as a check, the same rule
    recovers the catalogued ETS episodes.
  The list is `src/gnssdl/regions/pnw/cascadia_sse.csv` (tracked, 55
  episodes), written by `gnssdl bench episodes --tremor <export>` together
  with the tremor band (`cascadia_tremor_band.csv`: median tremor longitude
  per 0.25° latitude bin), and scored by `gnssdl bench signal MODEL
  --episodes` (`episode_retention` in `gnssdl.bench.signal`, output
  `episodes.csv`, one row per episode and station; `episode_table` gives
  one row per episode and `episode_summary` one per timing group).
  Measure (revised 2026-11-12; the definition of 2026-11-05 is in the
  history of this file): a station's displacement d over an episode is its
  mean horizontal position over the 10 days after the episode end minus
  that over the 10 days before its start (at least 5 available days in
  each window). The windows lie 40 to 144 days apart, so d also contains
  the motion the whole network shares over them. Far reference: the
  component-wise median of d over the scored stations more than 300 km
  (east–west) from the tremor band axis, at any latitude; an episode with
  fewer than 10 such stations is not scored. Slow-slip estimate, on the
  unfiltered residuals only: s = d − reference, at the scored stations
  within the episode's along-strike latitude range and within 150 km
  (east–west) of the axis. Fraction kept per episode = Σ ⟨kept, s⟩ /
  Σ ⟨s, s⟩ over these stations, with `kept` the displacement of the cleaned
  series and no reference subtracted from it (the pooled form of the
  planted-transient retention, §5.3). Noise floor per episode = median
  size of s over the far stations. An episode is counted if it has at
  least 10 scored band stations and their median size of s is at least
  twice the floor; the others are listed as weak and left out of the
  summary, which is the median over the counted episodes.
  Reason for the revision (checked 2026-11-12 on training and validation
  days): under the first definition the observed displacement was mostly
  network-wide motion. Stations more than 300 km from the band showed a
  displacement of similar size and direction to the band stations in most
  episodes, and the plain network mean, which removes that motion, scored
  0.18. Properties, stated so that the numbers are read correctly: the
  unfiltered series does not score 1, because it still holds the reference
  motion, which projects on s by chance (its row is a diagnostic); a
  filter that removes exactly the reference scores 1; s is not ground
  truth, it holds each station's own noise (the floor) and any difference
  in seasonal motion between band and far stations over the window; the
  far stations all lie east of the band, so an east–west gradient in the
  shared motion counts as slip. The episode list and the three constants
  (300 km, 10 far stations, twice the floor) are fixed
  before the run. Episodes whose window comes from tremor alone (2022
  onward) are reported as a separate group beside the GNSS-catalogued
  ones, so the result stands without them if that timing is questioned.
  OPEN (2026-11-05): the GNSS-catalogued episodes (2007–2017) fall in the
  PNW training years. A filter retrained on the PNW will have trained on
  them, unlike Ridgecrest, which is excluded from training (§1.4). Either
  the episode windows (stations in the episode's latitude range and band,
  days from 10 days before the start to 10 days after the end) are added to
  `exclude` when the PNW cube is built, or the 2007–2017 group is reported
  as in-sample retention for retrained filters and held-out only for the
  transferred ones. CLOSED: exclusion was chosen and is in the cube built
  on 2026-11-05 (`episodes.exclusion_mask`, GNSS-catalogued episodes only;
  13.5% of the available training station-days at 251 stations). No
  filter is fitted or trained on a catalogued episode.
- Success criterion (revised by the author 2026-11-12; the version of
  2026-11-05, with reconstruction error as the primary measure and learned
  filters only, is in the history of this file): a filter is reported as
  better than the far stack at R = 0 on the PNW only if its noise removed
  is higher by at least 0.01 with a bootstrap interval excluding zero AND
  its 100-km
  retention is not lower than the far stack's by more than 0.05 AND its
  100-km spurious signal is not higher by more than 0.05. A filter that
  fails either signal condition is reported as a noise gain bought with
  signal, whatever its noise removed. The best filter for the region, and
  its settings (R, N), is the one with the highest noise removed among
  those that pass; differences whose interval includes zero are reported
  as indistinguishable. The rule applies to every filter, the
  target-inclusive ones included. Seasonal kept, real offsets and
  slow-slip episodes are reported and are not part of the rule.
  Minimum gain (added by the author 2026-11-13, on validation results, the
  test period untouched): without it any gain with an interval excluding
  zero passed, however small. Two results showed why that is not enough.
  C1, the network mean with the target included, passed by 0.002, which
  is 1/472, the share of the target's own value it adds back, with an
  interval of no width. And the three training seeds of one filter fell
  on different verdicts, with gains of 0.0045 to 0.0055 and intervals
  ending within 0.001 of zero. The largest spread of noise removed
  between seeds of one filter is 0.005; the minimum is twice that. A gain
  below it is reported as not better.
  As implemented (2026-11-12): `bench signal` saves, beside the noise
  removed, its sums per station and 30-day block (`noise_blocks.csv`);
  `gnssdl bench verdict` reads these and `injections.csv` for every filter,
  bootstraps the difference in noise removed from the far stack at R = 0
  over stations and blocks (1,000 resamples, 95% interval) and writes the
  verdicts to `verdict_<period>.csv`; `gnssdl bench intervals` gives a 95%
  bootstrap interval for every measure of every filter (noise removed and
  leave-one-out error over stations and blocks, kept and spurious over
  planted transients, seasonal kept over stations). Each row of
  `injections.csv` records the planted transient in full (centre, start
  day, direction, width, amplitude, duration), so the file is also the
  catalogue of planted signals.
- Harness: checkpoints follow `--results` (changed 2026-11-05), so a PNW
  run with `--results data/runs_pnw` neither loads nor overwrites the
  California checkpoints in `data/runs/`.

### 1.7 The test run (protocol of 2026-12-01, in force from the freeze)

This section says what is run on the test years, once, after the freeze of
§1.4. It is written before the freeze so that nothing about the test run is
decided after a test number has been seen. Where it differs from an older
paragraph of §1.6 ("scored once at R = 0 and 25 km", "days from 2020 pooled",
"transfer of California weights", velocity repeatability), this section
holds. Points 4 (no paired comparisons) and 8 (the confirmatory result)
were proposed by the drafter and accepted by the author on 2026-12-01.

1. What is frozen. The freeze commit holds `src/` (checked by
   `gnssdl.bench.freeze`), this contract, the test manifest
   `experiments/pnw_test.toml` and a record `FREEZE.json` written by
   `scripts/freeze_record.py`: the SHA-256 of the cube, the masks, the NGL
   steps file, the episode list and the tremor band, and of every tuned
   configuration and checkpoint under the results folder of the last
   validation run. The cube is the one built on the server on 2026-11-05
   (472 stations, 6,872 days to 2026-10-24); it is not rebuilt and no later
   day is added. The test period is 2022-01-01 to 2026-10-24 (1,758 days).
   The prospective split is empty.
2. No fitting on test days. Every filter runs with the settings and the
   checkpoints of the validation run. The test manifest reuses every
   checkpoint (`reuse = true`); a classical filter's tuning is recomputed
   from the validation days by the same deterministic rule and must
   reproduce the frozen configuration. `scripts/freeze_record.py --check`
   compares the results folder with `FREEZE.json` before and after the run.
3. The grid is the validation grid: the same 35 filter configurations, every
   radius each one runs at, three training seeds of every learned filter,
   20 centres per cell of planted transients.
4. Measures, each as defined for validation and computed on the test days:
   mask error on the three masks, noise removed, planted transients (kept
   and spurious; onsets on test days, same generator seed, so the planted
   set is fixed before the run), seasonal kept, real offsets, slow-slip
   episodes, then the verdict and interval tables. NOT run: velocity
   repeatability (§5.2), the event library (§5.5), Ridgecrest (§5.3).
   Paired comparisons of retention (`bench compare`) are run only for the
   pairs listed here before the freeze. The list is empty (author,
   2026-12-01): none is run.
5. Scoring QC on test reads each station's own days up to the end of the
   test period (§4). The stations it leaves out are whatever the rule
   gives; none is added or removed by hand. The count is reported.
6. Slow-slip episodes on test are a different set from validation. No
   GNSS catalogue covers 2022 onward, so the test episodes are the
   tremor-timed ones of §1.6 (31 from 2022-03-20 to 2026-01-18, 26 reaching
   the box; the tremor export ends on 2026-01-18, so later episodes are
   not listed). The measure, the far reference and the three constants are
   unchanged. The paper reports this group as tremor-timed and does not
   pool it with the catalogued group. How many are counted under the
   twice-the-floor rule is not known before the run.
7. Real offsets on test: the selection rule of §5 unchanged; the number of
   offsets is whatever the steps file gives and is reported with the result.
8. The confirmatory result (author, 2026-12-01): the one pre-stated test of the paper's
   claim is the verdict table at R = 0 on the test years, with the success
   criterion of §1.6 and its constants unchanged (gain of at least 0.01
   with an interval excluding zero, 100-km kept within 0.05, 100-km
   spurious within 0.05), the far stack as reference, and training seed 0
   as the headline row of each learned filter. The validation finding ("no
   filter is better than the far stack") is CONFIRMED if no filter is
   reported as better at R = 0, seed 0, and NOT CONFIRMED if one is; that
   filter is then reported as better on test and not on validation. The
   other seeds, the other radii and every other measure are reported
   beside it as description, with no threshold: in particular the Spearman
   rank correlation, over the 35 configurations at R = 0, between
   validation and test values of 100-km kept and of noise removed, and
   between 100-km kept and episodes kept on test.
9. Reporting. Validation and test numbers are both printed, side by side
   where a table allows, and labelled. No number is chosen between them and
   no validation number is removed because the test disagrees.
10. One run. The queue is run once. A job that fails for a technical
    reason (out of memory, a restart) is run again unchanged, which the
    queue does by itself, and the failure is in its log. If a defect in
    `src/` is found after the freeze, fixing it lifts the freeze: the fix
    gets a new tag, the paper says so, and any test number produced before
    the fix is reported as such, not replaced silently.
11. After the run: `gnssdl bench status --period test` must list every
    filter, seed and radius of the grid as scored; the test results folder
    is hashed into the record of the run (`scripts/freeze_record.py
    --after`).

## 2. Model interface

`gnssdl.bench.base`:

```python
class Reconstructor(Protocol):
    name: str

    def fit(self, cube: Cube) -> None:
        """Learn from train days (and validation days for early stopping /
        hyper-parameter choice only). Must ignore held-out stations,
        test days and excluded cells."""

    def predict(self, cube: Cube, hide: np.ndarray) -> np.ndarray:
        """hide: S×T bool (or S×T×3) cells the model must not see.
        Return S×T×3 float32 predictions, finite wherever `hide` is True
        and the truth exists. Values elsewhere are ignored."""

    # Run settings, set by the harness before fit/predict:
    radius_km: float      # exclusion radius R (§1.2); selects nbr_idx[R]
    context: str          # "same-day" | "causal" | "two-sided" (§1.3)
    own_history: bool     # §1.3
```

A model that doesn't support a setting (e.g. M1 with `causal`) raises
instead of silently ignoring it.

`predict` receives the full cube; the harness, not the model, is
responsible for masking: before calling `predict` it sets `r`, `sigma` and
`avail` to NaN/False on hidden cells in a copy. A model that reads a hidden
value is a bug the tests must catch (section 6).

### 2.1 Producing cleaned series (leave-one-out)

The cleaned series of station i is r_i − r̂_i, where r̂_i is predicted with
station i hidden for the whole period, neighbours within R excluded, and
own-history off. A prediction made with the target visible is meaningless as
a common-mode estimate: a flexible model can copy the input, leaving a zero
residual. Every transient or Ridgecrest result is computed this way, and
`gnssdl.bench.signal.clean` is the only code path that produces cleaned
series. For models that never read the target (`never_reads_target`,
verified by the radius leak check), one prediction on the unhidden cube is a
leave-one-out cleaning of every station at once.

Exception: reference filters. A labelled reference filter
(`reference_filter`, e.g. M2-self) reads the target on purpose, to measure
what a published filter of that kind removes. It goes through the same
`clean` function, is refused by `gnssdl bench run`, and is reported only on
signal kept (§5.1, §5.3) and noise removed (§5.4), always under its own
name.

Every trained model saves `data/runs/<name>/checkpoints/` with its parameters and a
`config.json` holding every hyper-parameter and the git commit.

### 2.2 Neighbour rule (decided by the author 2026-11-12)

A filter over the N nearest stations reads up to N of them: the stations
beyond R and within the cube's search range (300 km beyond R). Where the
network is too sparse it reads fewer, and results are reported with the
numbers actually read. `gnssdl bench neighbours` writes, per cube radius
and N = 16, 64, 256 (`neighbours.csv`): the scored stations with fewer than
N neighbours, the median number read, and the median and 90th percentile
of the distance to the farthest neighbour read. A combination of R and N is
flagged, not dropped, when more than half the scored stations have fewer
than N. A station with fewer than 4 neighbours beyond R is not scored at
that radius, for any filter (`scored_at` in `gnssdl.bench.run`, applied in
`bench run`, `bench signal` and `bench compare`), so every filter is scored
on the same stations at a given radius. At a radius without neighbour
lists (the far stack at 600 km) no station is excluded by this rule. On
the PNW cube no station has fewer than 4 neighbours at any radius, so the
rule excludes nothing there; N = 256 is flagged at 0, 10, 200 and 400 km.

## 3. Masks

### Training masks

Generated on the fly by each trainable model, never reused. The three
patterns below are the minimum; a model doc may add more.

### Evaluation masks

Generated once by `gnssdl bench masks` with seed 20260101, saved in
`data/cube/masks.npz`, shared by all models.

| Pattern | Definition | Applies to |
|---|---|---|
| `scatter` | 10% of available station-days, uniformly | seen stations, val and test days |
| `block` | One 30-day block per station per year, start uniform | seen stations, val and test days |
| `station` | All days of every held-out station | held-out stations, val and test days |
| `ridgecrest` | All excluded cells | Ridgecrest window |

All three components of a station-day are hidden together.

## 4. Scoring

All scores use hidden cells where the truth exists, per pattern, per
component, per split (`gnssdl.bench.score`).

Per station first, then the median. Each station with at least 20 hidden
cells gets its own scores; the headline is the median over stations, with
the interquartile range. Pooling all cells at once lets a handful of
stations with large earthquake offsets dominate (it did in the first run),
so pooled numbers are kept only as secondary `pooled_*` columns.

Fast and slow parts. For each station, the error on its hidden cells, in
time order, is split into

- slow: 61-day running median of the error (trend drift since the training
  period, earthquake offsets, slow transients);
- fast: error minus slow (day-to-day and week-to-week scatter).

`nrmse_fast` is the primary score (RMS of fast / s_i, with s_i the
station's robust training-period scale); it is also the tuning criterion,
computed leave-one-out over all validation days (see Tuning criterion below).
`nrmse_slow` and `nrmse_total` are reported. Signal a model should leave
alone lands mostly in the slow part and is judged by the §5 tests, not
rewarded or penalised here. M0's fast score is below 1 (about 0.7) because
the split also removes some of each station's own noise; compare models
against M0, not against 1.

Left out of scoring:

- cells within ±30 days of an M ≥ 6 earthquake listed in NGL's steps file
  for that station (fast and slow parts only);
- stations with site trouble after the training period (scoring QC): a more
  than 3× increase in day-to-day scatter relative to the training years, or
  a jump of more than 50 mm horizontal / 100 mm vertical between
  consecutive 30-day medians with no listed step within 45 days. The QC uses
  only each station's own data and the steps file, so it is the same for
  every model; the list is stored with each result.
  Days read (revised by the author 2026-11-18): the QC of a period reads
  the days after the training years up to the end of that period and none
  after it. A validation run reads validation days only; a test run reads
  validation and test days; when several periods are scored in one run,
  each is scored on the stations its own QC keeps, and tuning always uses
  the validation list (`scoring_qc(through=...)`, `Network.ctx_for(period)`).
  Until 2026-11-18 one list was made from every day after the training
  years and used for every period, so validation results depended on
  test-year days: on the Pacific Northwest cube it left out eight stations,
  six of them (BCNN, MGRB, P688, IDFB, CPCO, SEPR) for jumps first seen in
  2022 to 2025. The validation list is now CLHQ and BLYN. Results computed
  before this date used the eight-station list and are to be recomputed
  before the freeze.

`cmr` (common-mode reduction, 1 − var(r − r̂) / var(r)) is reported in the
pooled columns for comparison with published numbers, not ranked.

Tuning criterion. Models that never read the target are tuned on the
leave-one-out fast score over every available validation day of the seen,
scored stations (`tuning_cells` in `gnssdl.bench.run`); one prediction on
the unhidden cube is leave-one-out for every station, so nothing needs
hiding. This replaced tuning on the validation `scatter` cells, whose
sparse sampling (about 1 day in 10) made the fast/slow split unreliable.
Models that cannot produce leave-one-out predictions in one pass fall back
to the `scatter` cells.

Uncertainty (`gnssdl bench compare A B`, module `gnssdl.bench.stats`):

- noise: each station's leave-one-out fast error is summarised per 30-day
  block; 1,000 resamples of blocks (the same blocks for every station) and
  of stations give a 95% interval for the difference in median score;
- signal: injections are resampled, paired by id, for the difference in
  median ρ per footprint.

A difference whose interval includes 0 is reported as not
distinguishable. Trainable models are run with 5 seeds; report mean and
spread.

## 5. Signal-preservation tests

These decide the ranking together with `nrmse`.

### 5.1 Injected transients

`gnssdl bench signal MODEL` (module `gnssdl.bench.signal`) adds synthetic
signals s to `r` in one period: validation by default, for decisions
(`--period test` or `prospective` for reporting). The validation years hold
only two 300-day slots, so design runs may use fewer injections per cell
(`--centres 20`). Phase 1 uses Gaussian footprints:

  s_i(t) = A · exp(−d_i² / 2L²) · g(t) · û

where d_i is the distance to a centre placed at a random scored station, û a
random horizontal unit vector, and g a raised-cosine rise over D days, a
60-day hold at 1 and a raised-cosine fall over D days. The fall keeps each
transient inside its own time slot, so no permanent offset can contaminate
later injections at the same stations. s is zero beyond 3L.

Grid: A ∈ {2, 5, 10} mm, L ∈ {10, 25, 50, 100} km, D ∈ {10, 30, 90} days,
50 centres per cell (1,800 injections). These are deliberately idealised:
every station inside the footprint moves the same way. Realistic,
fault-consistent signals are the event library (§5.5).

Many transients share one model pass. The period is cut into 300-day slots.
A transient affects a station's cleaned series if the station is inside its
footprint (d ≤ 3L) or has a neighbour there, at the filter's exclusion
radius; filters that use every station are affected everywhere. Within a
slot, two transients share a run only if no station is affected by both, so
packing is exact and adapts to the radius (larger radii pack fewer per run).

ρ is paired with an uninjected run of the same model, leave-one-out as in
§2.1:

  Δ = (r + s − P(r + s)) − (r − P(r)),    ρ = ⟨Δ, s⟩ / ⟨s, s⟩

over the horizontal components, the transient's days and the scored stations
within 2L of the centre. Pairing removes the noise term ⟨r − P(r), s⟩; for a
linear model ρ = ⟨s − P(s), s⟩ / ⟨s, s⟩ exactly. ρ ≈ 1 means the transient
survives; ρ ≈ 0 means the model absorbed it. Report ρ over (L, R) for each D
and amplitude. The expected pattern is that ρ rises towards 1 as R exceeds L.

Spurious signal: at scored stations outside the footprint that the
transient still affects through their neighbours, nothing was planted, so
any change is created by the filter. Each injection records the largest and
the median peak horizontal change at those stations, as a fraction of the
planted amplitude A (`spurious_max`, `spurious_median`). Retention is also
reported per amplitude, which tests whether a filter treats small and large
signals differently.

Extent (added as a summary 2026-10-30, from the stored columns): the peak
alone hides how many stations are affected, which differs by two orders of
magnitude between filters (a few dozen for nearest-neighbour filters, most
of the network for the far stack and C1, whose ghost is the network mean of
the transient at every station outside it). Report `spurious_stations` and
the sum over affected stations of the peak change in units of A
(`spurious_stations × spurious_median`, or the per-station values) next to
`spurious_max`.

### 5.2 Velocity repeatability

MIDAS-style velocity of (r − r̂) on 2022–2023 vs 2024–2025, per station.
Smaller differences mean less long-period distortion.

As implemented (2026-10-12, after the freeze; a measure defined before it):
`gnssdl bench signal MODEL --velocity --period test` (module
`gnssdl.bench.signal`, `velocity_repeatability`).

- Velocity: the median of the slopes of all pairs of days exactly 365 days
  apart within each two-year window. The median is taken again after
  dropping slopes more than 2σ (1.4826 × MAD) from it (Blewitt et al. 2016).
- Pairs are skipped if they span a catalogued earthquake step or touch a
  day left out of scoring (±30 days of M ≥ 6). Equipment steps are not
  skipped, because they are already removed from r (§1.1).
- At least 100 pairs per window are needed. The output is per scored
  station: both velocities and their difference Δv (second minus first),
  E/N/U.
- Most stations without a result have an earthquake step catalogued inside
  a window: NGL lists a possible step at every station within range of each
  earthquake. A step mid-window leaves too few pairs.
- Reading: a smaller |Δv| means a more repeatable velocity. A filter that
  absorbs a real change in velocity (e.g. postseismic or hydrological) also
  lowers |Δv|, so this measure, like scatter, rewards removing shared
  long-period signal. It is reported next to the signal tests, not instead
  of them.
- Imprint (checked 2026-10-30): for a network-wide filter the subtracted
  series P(r) is nearly the same at every station, so its own Δv is imprinted
  with opposite sign on every cleaned series. The stations with an
  earthquake step in a window are left out of the per-station scoring but
  still enter P(r); on the test years their north-coast postseismic motion
  gives the network mean a north Δv of 1.9 mm/yr (median scored station
  0.4), which is why |Δv| north worsens for the far stack and D1. Compare Δv
  of P(r) with Δv of r before reading a filter's |Δv| as noise.

### 5.3 Ridgecrest (California only; not computed on the PNW)

Withdrawn with the California network (§1.6): no PNW station lies within
80 km of Ridgecrest, and `bench signal` no longer computes it. The PNW
real-signal counterpart is the slow-slip episode measure (§1.6). As defined
for California, it was the fraction of the observed postseismic displacement (days 7–365 after
2019-07-06, relative to the mean of days 1–6) retained in the leave-one-out
residual r − r̂ at scored stations within 80 km, horizontal components:
⟨kept, observed⟩ / ⟨observed, observed⟩ per station, median over stations.
These days are excluded from training, so no model has seen them.

### 5.4 Noise removed

The x-axis of the noise-vs-signal trade-off, computed identically for every
model including reference filters: on the test years, per scored station,
1 − rms(fast(r − r̂)) / rms(fast(r)) averaged over E/N/U, with r̂ the
`clean` prediction; the median over stations. M0 scores 0.

### 5.6 Seasonal kept

Since 2026-11-05 the seasonal cycle stays in `r` (§1.1), so the question is
simply how much of it a filter keeps. `gnssdl bench signal MODEL --seasonal`
(module `gnssdl.bench.signal`, `seasonal_kept`) fits, per scored station
and component over the period, constant + rate + annual + semi-annual (+
Heaviside steps at the station's catalogued earthquakes inside the period)
by least squares to `r` and to the leave-one-out residual `r − r̂` on the
same available days (at least 365), and reports with `c` the four harmonic
coefficients ρ = ⟨c_kept, c_obs⟩ / ⟨c_obs, c_obs⟩ per component (`rho_e`,
`rho_n`, `rho_u`), horizontal (`rho_h`) and all three (`rho_all`), with the
observed annual and semi-annual amplitudes in mm. ρ = 1: the filter leaves
the station's seasonal cycle alone; ρ = 0: it removes it (the part shared
with the stations it averages). Output `signal/<period>/seasonal.csv`, one
row per station. This is a signal-kept measure like §5.1 and §5.3 and is
reported for every filter. It replaces the planted-harmonic measure of
2026-10-30 (`seasonal_retention`, removed), which was needed only while the
harmonic was taken out beforehand; for a linear filter the two agree.

### 5.5 Event library (realistic injections)

The Gaussian blobs of §5.1 are a controlled sweep of width against exclusion
radius, but real transients are not round: slip on a strike-slip fault moves
the two sides in opposite directions, and a neighbour average partly cancels
such a signal instead of reproducing it. Blob results are therefore stated
with their scope ("spatially uniform transients of width L"), and
conclusions about real transients, and any judgement of M5, wait for this
test.

Principle: copy the source, not the recording. An observed displacement
field exists only at the stations that recorded it, mixed with noise and
other signals. A template is instead a source model (fault patch, slip,
depth, time evolution) taken from a published study of a real California
event. It is moved to other faults of the same type, and the displacement
each real station would record is computed from it.

Templates (values checked against the full papers; every value is
annotated with its page in the template file):

| Template | Source | Time function | Reference |
|---|---|---|---|
| Shallow slow slip | 8–25 km, surface to 2–4 km, 8–45 mm | slip front at 0.4–9 km/day, local rise 1–8 days | 2023 Superstition Hills and Imperial faults (Materna et al. 2024; Vavra et al. 2024) |
| Afterslip | 15–50 km, top 0–2 km, bottom 5–12 km, 10–40 cm | logarithmic, τ = 17–34 days, followed for 365 days | 2010 El Mayor-Cucapah (Gonzalez-Ortega et al. 2014) |

Templates live in `src/gnssdl/bench/event_templates/*.toml` (tracked, so
every value is reviewable): fault styles and dips, patch length and depth
range, slip, time function and reference, each value annotated with the
paper and page it comes from. Any value may be a [low, high] range, drawn
per event (log-uniformly when the range spans more than a factor of 3).
The Ridgecrest afterslip template was dropped: its source papers could not
be obtained, so its values could not be checked.

The triggered-creep template was also dropped, for a different reason: the
daily GNSS network cannot see it. With values from Ramos et al. (2020) and
Xu et al. (2020) (10–25 km long, surface to 0.3–1 km depth, 5–30 mm, a
1–6 day ramp; the real duration is not given by either paper), only 1 of
300 random placements moved 3 or more scored stations by more than 1 mm.
Creep confined to the top kilometre moves the ground only within a few km
of the fault, which is why it is observed with InSAR and creepmeters. The
shallow slow-slip template (to 2–4 km depth) covers the shallow creep that
GNSS can see.

Transplanting:

- Fault geometry: SCEC Community Fault Model 7.0 triangulated surfaces
  (statewide; Zenodo record 13685611), stored under `data/cfm/` (not
  tracked).
- Target faults: same style as the template (strike-slip for all four), dip
  within ±15° of the template's, long enough to host the patch. The patch is
  placed at a random along-strike position within the template's depth
  range; slip and time function are kept.
- Displacements: east, north and up at every station's real position from
  triangular dislocations in an elastic half-space (`cutde`, after Nikkhoo
  & Walter 2015; Poisson's ratio 0.25).
- Timing and packing: random start inside a test-period slot, as in §5.1.
  Two events share a slot only if no station sees more than 0.1 mm from
  both.

Scoring: the paired ρ of §5.1, over the scored stations where the event's
peak horizontal displacement exceeds 1 mm (there is no single width L).
Also report ρ against each station's distance from the fault trace, and ρ
separately for stations on the two sides of the fault.

Limitations, stated with every result: elastic half-space only (no layered
crust, no viscoelastic relaxation, so the far field after large earthquakes
is underrepresented); published slip models are non-unique and are used in
simplified form.

Implementation: `gnssdl.bench.events`, run as `gnssdl bench signal MODEL
--events`. Dependencies: `cutde`, `pyproj`.

As implemented so far (parts 1–2; harness wiring and templates to come):

- CFM surfaces are in UTM zone 11, NAD27 (EPSG:26711, stated in the CFM
  trace files and checked against their longitude/latitude version to
  ~1 m). Each event is computed in its own transverse Mercator frame.
  Vertices above sea level are clamped to the half-space surface.
- Fault catalogue: the preferred CFM faults with a surface at 1 km
  resolution and a slip sense; the slip sense sets the rake (rlss 180°,
  llss 0°, r 90°, n −90°, oblique senses at ±45°/±135°).
- Patch: the template's length along the fault's main horizontal axis and
  its depth range, at a random along-strike position; slip tapered to zero
  over the outer 20% (not at the top when the patch reaches the surface).
- Time functions: propagating front (speed, local rise time), logarithmic,
  exponential or ramp; slip is permanent after the event.
- Coverage: with placeholder values, a 2 cm shallow (0–2 km) creep event
  moved no station by more than 1 mm in 16 of 30 random placements. Events
  will therefore be placed only where at least 3 scored stations move by
  more than 1 mm, which concentrates the test where the network can see
  it; stated with every result.

## 6. Required tests (for every model)

1. Leak test: perturb hidden cells in the input copy by +10⁶ mm; predictions
   must not change.
2. Shape and finiteness: output S×T×3, finite on every hidden cell with
   truth.
3. Split discipline: `fit` on a cube whose validation/test/held-out cells
   are NaN gives identical parameters to `fit` on the full cube.
4. Toy recovery: on a synthetic cube where every station equals a shared
   common mode plus small white noise, the model must reach `nrmse` well
   below M0.
5. Radius discipline: perturb every station within R of the target by
   +10⁶ mm; the target's prediction must not change.
6. Context discipline: in `causal` mode, perturb all cells after day t;
   predictions at t must not change. With own-history off, perturb the
   target's unhidden cells; its predictions must not change.

## 7. Layout

```
src/gnssdl/
  dataset.py        cube construction (gnssdl build)
  bench/
    base.py         Cube, Reconstructor, mask application
    masks.py        evaluation masks
    inject.py       synthetic transients
    score.py        metrics + bootstrap
    m0_zero.py  m1_stack.py  m2_robust.py  m3_ridge.py  m4_band.py
    nn/             M5
```
