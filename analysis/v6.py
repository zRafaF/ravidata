"""analysis-v6: what each radar return is (analysis/labels.py), in new folders under results/analysis-v6/.

    python -m analysis.v6 plan            what would run and what is already done (nothing is written)
    python -m analysis.v6 run [PART ...]  run the parts not done yet (all by default), then the summary
    python -m analysis.v6 summary         rebuild results/analysis-v6/V6.md from the tables (seconds)
    (make analysis-v6-plan / make analysis-v6 / make analysis-v6-summary)

Reads results/analysis-v4 (tags, calibration, tuned settings) and the dataset; never writes to analysis-v4 or v5.
A part writes only into results/analysis-v6/<part>; a finished part leaves DONE.json and is skipped next time; a
folder without DONE.json stops the run (never deleted or overwritten here: rename or remove it, then run again).

Parts (~15 min in all on a 4-core PC):
  profiles   per radar frame of every take, the ranges where the map's first surfaces inside the beam are an
             obstacle / the floor (cones +-28, +-45, +-60 deg)
  labels     every detection set (raw returns, default and tuned detectors) run again and every return labelled
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("RAVIDATA_RESULTS", ROOT / "results"))
SRC = os.environ.get("V6_FROM", "analysis-v4")
OUT = "analysis-v6"
SEED = ["tags.parquet", "extrinsic.json", "angle_calib.json"]


def _py(*args, run):
    e = dict(os.environ, RAVIDATA_RUN=run)
    print(f"\n$ RAVIDATA_RUN={run} python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True, env=e, cwd=ROOT)


def part_profiles(run):
    _py("-m", "analysis.seed", SRC, *SEED, run=run)
    _py("-m", "analysis.labels", "profiles", run=run)


def part_labels(run):
    _py("-m", "analysis.seed", SRC, *SEED, run=run)
    _py("-m", "analysis.labels", "label", "--profiles", f"{OUT}/profiles", "--params", SRC, run=run)


PARTS = {"profiles": part_profiles, "labels": part_labels}
NEEDS = {"labels": ["profiles"]}


def _state(part):
    d = RESULTS / OUT / part
    if (d / "DONE.json").exists():
        return "done"
    if d.exists() and any(d.iterdir()):
        return "incomplete"
    return "to do"


def _commit():
    try:
        c = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True,
                                    stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", "analysis"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
        return c + ("+uncommitted" if dirty else "")
    except Exception:
        return ""


def plan(parts):
    print(f"inputs (read only): {RESULTS / SRC}")
    print(f"outputs: {RESULTS / OUT}/<part>")
    for p in parts:
        print(f"  {p:12s} {_state(p)}")


def run(parts):
    if not (RESULTS / SRC / "tables" / "extrinsic.json").exists():
        raise SystemExit(f"{RESULTS / SRC}/tables is missing: analysis-v6 reads the analysis-v4 tables")
    bad = [p for p in parts if _state(p) == "incomplete"]
    if bad:
        raise SystemExit("these parts stopped half-way earlier; nothing is overwritten. Rename or remove the folders, "
                         "then run again:\n" + "\n".join(f"  {RESULTS / OUT / p}" for p in bad))
    t_all = time.time()
    for p in parts:
        if _state(p) == "done":
            print(f"=== {p}: done earlier, skipped")
            continue
        for q in NEEDS.get(p, []):
            if _state(q) != "done":
                raise SystemExit(f"{p} needs {q} first: python -m analysis.v6 run {q} {p}")
        t0 = time.time()
        print(f"=== {p} -> results/{OUT}/{p}", flush=True)
        PARTS[p](f"{OUT}/{p}")
        (RESULTS / OUT / p / "DONE.json").write_text(json.dumps(dict(
            part=p, finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1),
            source=SRC, commit=_commit()), indent=1), encoding="utf-8")
        print(f"=== {p} done in {(time.time() - t0) / 60:.1f} min (total {(time.time() - t_all) / 60:.1f} min)")
    if _state("labels") == "done":
        summary()


# ------------------------------------------------------------------------------------------------ V6.md
def _tab(df, cols=None, fmt="{:.2f}"):
    import numpy as np
    df = df[cols] if cols else df
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ci(r, k, fmt="{:.2f}"):
    import numpy as np
    v, lo, hi = r.get(k), r.get(f"{k}_lo"), r.get(f"{k}_hi")
    if v is None or not np.isfinite(v):
        return ""
    if lo is None or not np.isfinite(lo):
        return fmt.format(v)
    return f"{fmt.format(v)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def summary():
    import pandas as pd
    from .labels import MAIN_CONE, MAIN_TOL
    p = RESULTS / OUT / "labels" / "tables" / "labels_summary.parquet"
    if not p.exists():
        raise SystemExit(f"{p} missing: run the labels part first")
    S = pd.read_parquet(p)
    order = ["raw6", "raw12", "raw18", "ca_cfar", "os_cfar", "rd_cfar", "cfar_dbscan", "grid", "grid_doppler",
             "thr_tuned", "ca_cfar_tuned", "rd_cfar_tuned", "grid_tuned", "grid_doppler_tuned", "moving12"]
    S["o"] = S.set.map({s: i for i, s in enumerate(order)}).fillna(99)
    S = S.sort_values(["o", "take", "rec"])
    main = S[(S.cone == MAIN_CONE) & (S.tol_bins == MAIN_TOL)]
    L = ["# analysis-v6: what each radar return is", "",
         f"Generated by `python -m analysis.v6 summary` on {time.strftime('%Y-%m-%d %H:%M')} (commit {_commit()}). "
         f"Tables: `results/{OUT}/labels/tables` (labels_summary, labels_frames, labels_returns_raw12). Main setting: "
         f"cone +-{MAIN_CONE} deg (the radar's effective field of view in analysis-v5), tolerance +-{MAIN_TOL} range "
         f"bins (+-{MAIN_TOL * 4} cm; one bin = the radar's range resolution, 4 cm). Intervals: 95 % block bootstrap "
         "(5 s blocks).", "",
         "Labels: obstacle (a first surface of the map inside the beam is an obstacle at the return's range); floor "
         "steep / grazing (only the floor plane, incidence <= / > 60 deg); nothing = false positive (no mapped surface "
         "at that range). shifted = the same returns labelled with the map of another moment of the same recording "
         "(no relation to the scene at that instant); lift = obstacle share - shifted. range chance = share of the "
         "range axis 0.3-4.1 m labelled obstacle (a return at a random range). recall = the nearest obstacle within "
         "3 m has a return within the tolerance.", ""]
    c = main[(main["take"] == "carried") & (main.rec == "all")].copy()
    if len(c):
        c["obstacle"] = c.apply(lambda r: _ci(r, "share_obstacle"), axis=1)
        c["lift"] = c.apply(lambda r: _ci(r, "lift_obstacle", "{:+.2f}"), axis=1)
        c["false pos. per frame"] = c.apply(lambda r: _ci(r, "fp_per_frame"), axis=1)
        c["recall nearest"] = c.apply(lambda r: _ci(r, "recall_nearest"), axis=1)
        L += ["## 1. Moving radar (both walks): what the returns are", "",
              _tab(c, ["set", "kind", "returns_per_frame", "obstacle", "shift_obstacle", "lift", "share_floor_steep",
                       "share_floor_grazing", "share_nothing", "false pos. per frame", "recall nearest", "recall_all"]),
              "", f"Range chance (obstacle share of the range axis): {c.range_chance_obstacle.iloc[0]:.2f}; "
              f"mapped share of the beam's directions: {c.cover.iloc[0]:.2f}.", ""]
    w = main[main["take"].isin(["indoor_course", "outdoor_course"]) & (main.rec == "all")
             & main.set.isin(["raw6", "raw12", "raw18", "ca_cfar", "rd_cfar", "grid", "grid_doppler"])].copy()
    if len(w):
        w["obstacle"] = w.apply(lambda r: _ci(r, "share_obstacle"), axis=1)
        w["lift"] = w.apply(lambda r: _ci(r, "lift_obstacle", "{:+.2f}"), axis=1)
        L += ["## 2. Per walk", "",
              _tab(w, ["set", "take", "returns_per_frame", "obstacle", "shift_obstacle", "lift",
                       "range_chance_obstacle", "share_floor_steep", "share_nothing", "recall_nearest", "cover"]), ""]
    pr = main[main["take"].isin(["indoor_course", "outdoor_course"]) & (main.rec != "all")
              & (main.set == "raw12")].copy()
    if len(pr):
        pr["rec"] = pr.rec.str.split("/").str[-1]
        L += ["Per recording (raw returns, 12 dB):", "",
              _tab(pr, ["rec", "frames", "returns_per_frame", "share_obstacle", "shift_obstacle", "lift_obstacle",
                        "share_nothing", "recall_nearest"]), ""]
    sv = S[(S["take"] == "carried") & (S.rec == "all") & S.set.isin(["raw12", "ca_cfar"])]
    if len(sv):
        L += ["## 3. Sensitivity to the cone and the tolerance (moving radar, both walks)", "",
              _tab(sv, ["set", "cone", "tol_bins", "share_obstacle", "shift_obstacle", "lift_obstacle",
                        "range_chance_obstacle", "share_nothing", "recall_nearest", "cover"]), ""]
    al = main[(main["take"] == "carried") & (main.rec == "all")]
    if len(al):
        rows = []
        for _, r in al.iterrows():
            for D in ("1", "1.5", "2"):
                rows.append(dict(set=r.set, D_m=D, positive_frames=r[f"alarm{D}_pos_frames"], tp=r[f"alarm{D}_tp"],
                                 fp=r[f"alarm{D}_fp"], fn=r[f"alarm{D}_fn"], tn=r[f"alarm{D}_tn"],
                                 precision=r[f"alarm{D}_precision"], recall=r[f"alarm{D}_recall"],
                                 fp_rate=r[f"alarm{D}_fp_rate"]))
        L += ["## 4. Frame alarms (moving radar, both walks)", "",
              "Alarm = any return nearer than D; positive frame = an obstacle (not the floor) nearer than D; tp / fp / "
              "fn / tn in frames; fp rate = fp / (fp + tn).", "", _tab(pd.DataFrame(rows)), ""]
    dz = main[(main["take"] == "carried") & (main.rec == "all") & main.set.isin(["raw6", "raw12", "raw18"])]
    if len(dz) and "zero_doppler_obstacle" in dz:
        L += ["## 5. Doppler (2D configurations): share of each label's returns in the zero-velocity bin", "",
              _tab(dz, ["set", "zero_doppler_obstacle", "zero_doppler_floor_steep", "zero_doppler_floor_grazing",
                        "zero_doppler_nothing"]), ""]
    st = S[(S["take"] == "still") & (S.rec == "all") & (S.tol_bins == MAIN_TOL)
           & S.set.isin(["raw12", "moving12", "ca_cfar"])]
    if len(st):
        L += ["## 6. Still radar (static takes)", "",
              "Caution: the static takes' map is the camera's view only (depth of one image + the AprilTags), so the "
              "radar's directions outside the camera view are unmapped: their returns count as 'nothing'. The shifted "
              "baseline is not informative for a still scene (the map does not change); compare with the range chance. "
              "moving12 = returns of the moving part (recording mean removed): mostly the walking person.", "",
              _tab(st, ["set", "cone", "returns_per_frame", "share_obstacle", "range_chance_obstacle",
                        "share_floor_steep", "share_floor_grazing", "share_nothing", "recall_nearest", "cover"]), ""]
    out = RESULTS / OUT / "V6.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {out}")


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if not a or a[0] in ("-h", "--help"):
        raise SystemExit(__doc__)
    cmd, parts = a[0], a[1:] or list(PARTS)
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        raise SystemExit(f"unknown part(s) {unknown}; parts: {', '.join(PARTS)}")
    if cmd == "plan":
        plan(parts)
    elif cmd == "run":
        run(parts)
    elif cmd == "summary":
        summary()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
