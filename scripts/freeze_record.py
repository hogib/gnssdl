"""The record of what is frozen (contract 1.7), and its check.

    uv run python scripts/freeze_record.py --write    # before the freeze commit: writes FREEZE.json
    uv run python scripts/freeze_record.py --check    # does the machine still hold what was frozen?
    uv run python scripts/freeze_record.py --after    # after the test run: check, then hash the test results

Run it from the repository root on the machine that holds the results and the
cube the runs use (the server: the laptop's cube differs by two screened days).

`gnssdl.bench.freeze` already ties the test period to a git tag with `src/`
unchanged. A tag does not cover what lives outside git: the cube, the masks,
the NGL steps file, the checkpoints and the tuned settings. FREEZE.json holds
their SHA-256 (settings: the tuned hyper-parameters themselves), and the
hashes of the validation results the paper reports. It is committed with the
FREEZE file.

--check recomputes all of it and lists every difference; it exits 1 if there
is one. --after does the same and then writes <results>/test_run_record.json
with the hash of every test-period result file. Nothing here reads a
position, a prediction or a score: files are hashed, and the settings are read
from the saved configurations. Exits nonzero when there is nothing to record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from gnssdl.bench import registry
from gnssdl.bench.paths import base_name

RECORD = Path("FREEZE.json")
EPISODES = Path("src/gnssdl/regions/pnw")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def tuned_settings(results: Path) -> dict:
    """{label: {radius: {hyper-parameter: value}}} from the saved configurations
    (the values `load_model` rebuilds a filter from)."""
    out: dict = {}
    for path in sorted(results.glob("*/scores/*.json")):
        spec = registry.find(base_name(path.stem))
        keys = () if spec is None else spec.cls.hyperparams
        if not keys:
            continue
        per_radius = {}
        for cfg in json.loads(path.read_text()):
            radius = cfg.get("radius_km")
            per_radius["none" if radius is None else f"{float(radius):g}"] = {k: cfg.get(k) for k in keys}
        out[path.stem] = per_radius
    return out


def state(results: Path, cube: Path, data_dir: Path, manifest: Path) -> dict:
    """Everything the record holds that can be recomputed from the machine."""
    fixed = [cube, cube.with_suffix(".json"), cube.with_name("masks.npz"), data_dir / "meta" / "steps.txt",
             EPISODES / "cascadia_sse.csv", EPISODES / "cascadia_gnss_catalogue.csv",
             EPISODES / "cascadia_tremor_band.csv", manifest]
    missing = [str(p) for p in fixed if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}")
    validation = [*sorted(results.glob("*/signal/validation/*.csv")),
                  *[p for p in (results / "verdict_validation.csv", results / "intervals_validation.csv") if p.exists()]]
    return {
        "data": {str(p): sha(p) for p in fixed},
        "checkpoints": {str(p.relative_to(results)): sha(p) for p in sorted(results.glob("*/checkpoints/*.pt"))},
        "settings": tuned_settings(results),
        "validation_results": {str(p.relative_to(results)): sha(p) for p in validation},
    }


def differences(old: dict, new: dict) -> list[str]:
    out = []
    for part in ("data", "checkpoints", "settings", "validation_results"):
        a, b = old.get(part, {}), new.get(part, {})
        for key in sorted(set(a) | set(b)):
            if key not in b:
                out.append(f"{part}: {key} is gone")
            elif key not in a:
                out.append(f"{part}: {key} is new")
            elif a[key] != b[key]:
                out.append(f"{part}: {key} changed")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="The record of what is frozen, and its check")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write FREEZE.json")
    mode.add_argument("--check", action="store_true", help="compare the machine with FREEZE.json")
    mode.add_argument("--after", action="store_true", help="check, then hash the test results")
    ap.add_argument("--results", type=Path, default=Path("data/runs"))
    ap.add_argument("--cube", type=Path, default=Path("data/cube/pnw/pnw.npz"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--manifest", type=Path, default=Path("experiments/pnw_test.toml"))
    ap.add_argument("--record", type=Path, default=RECORD)
    args = ap.parse_args()

    now = state(args.results, args.cube, args.data_dir, args.manifest)
    made = {"argv": sys.argv, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
            "python": sys.version.split()[0], "results": str(args.results)}
    if args.write:
        if not now["checkpoints"] or not now["settings"] or not now["validation_results"]:
            print(f"nothing to record under {args.results}: checkpoints {len(now['checkpoints'])}, "
                  f"tuned filters {len(now['settings'])}, validation files {len(now['validation_results'])}",
                  file=sys.stderr)
            return 1
        tmp = args.record.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"made": made, **now}, indent=1, sort_keys=True) + "\n")
        tmp.replace(args.record)
        print(f"wrote {args.record}: {len(now['data'])} data files, {len(now['checkpoints'])} checkpoints, "
              f"{len(now['settings'])} tuned filters, {len(now['validation_results'])} validation result files")
        return 0

    if not args.record.exists():
        print(f"no {args.record}: write it before the freeze commit (--write)", file=sys.stderr)
        return 1
    diff = differences(json.loads(args.record.read_text()), now)
    for line in diff:
        print(line)
    print(f"{args.record}: {'no difference' if not diff else f'{len(diff)} differences'} "
          f"({len(now['checkpoints'])} checkpoints, {len(now['settings'])} tuned filters)")
    if diff:
        return 1
    if args.after:
        files = [*sorted(args.results.glob("*/signal/test/*.csv")), *sorted(args.results.glob("*/scores/*.csv")),
                 *[p for p in (args.results / "verdict_test.csv", args.results / "intervals_test.csv") if p.exists()]]
        if not any("/signal/test/" in str(p) for p in files):
            print(f"no test results under {args.results}", file=sys.stderr)
            return 1
        out = args.results / "test_run_record.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"made": made, "frozen_record": sha(args.record), "tag": git("describe", "--tags", "--exact-match"),
                                   "test_results": {str(p.relative_to(args.results)): sha(p) for p in files}},
                                  indent=1, sort_keys=True) + "\n")
        tmp.replace(out)
        print(f"wrote {out}: {len(files)} result files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
