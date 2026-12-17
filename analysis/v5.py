"""analysis-v5: the last analyses before writing, each in its own new folder under results/analysis-v5/.

    python -m analysis.v5 plan                 what would run, and what is already done (nothing is written)
    python -m analysis.v5 run [PART ...] [--trials 80] [--workers 4]   run the parts not done yet (all by default),
                                               then the summary
    python -m analysis.v5 summary              rebuild results/analysis-v5/V5.md from the tables (seconds)
    (make analysis-v5-plan / make analysis-v5 / make analysis-v5-summary; V5_PARTS="fov30 grid" for some parts)

Nothing is ever written to results/analysis-v4 or results/analysis-v2: they are only read. A part writes only into
its own folder, results/analysis-v5/<part>, which must not exist yet: a finished part leaves DONE.json and is skipped
next time; a folder without DONE.json (a part that stopped half-way) stops the run with a message; it is never
deleted or overwritten here (rename or remove it yourself, then run again). Detections do not depend on the truth, so
the new truths are scored by re-scoring the stored detections of analysis-v4 (checks.rescore), exactly.

Parts (inputs read from results/analysis-v4; ~1 h in all on a 4-core PC, most of it `grid`):
  checks          transport error of the map poses (AprilTags) vs time; leave-one-window-out tag error of all four
                  map models; coverage of the radar field of view by the Pi3X local map
  fov20 fov30 fov45   the truth with a narrower cone (+-20 / 30 / 45 deg, azimuth = elevation; v4 = +-60)
  model-mapanything model-da3 model-vggt   the truth from the other three networks (per-model intrinsics) +
                  their coverage and transport error
  grid            the occupancy grid moved by the IMU / by the map poses, tuned with the same budget as the plain
                  grid (80 trials, pooled, arc objective); the plain grid again as a control (same seed: it should
                  reproduce analysis-v4)
  summary         re-scores every detection table against every truth (0.10 / 0.25 m, error skill, r, constant
                  answer, block-bootstrap intervals), the noise ceiling, and writes results/analysis-v5/V5.md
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
SRC = os.environ.get("V5_FROM", "analysis-v4")
OUT = "analysis-v5"
CARRIED = ["indoor_course", "outdoor_course"]
TUNED = ["thr", "ca_cfar", "rd_cfar", "grid", "grid_doppler"]
CONE_FAMILIES = ["thr", "ca_cfar", "os_cfar", "rd_cfar", "grid", "grid_doppler"]
TRIALS = int(os.environ.get("TRIALS", "80") or 80)
WORKERS = int(os.environ.get("WORKERS", "4") or 4)
SEED_BASE = ["tags.parquet", "extrinsic.json", "angle_calib.json", "calib_targets.parquet", "calib_moving.parquet"]
SEED_TRUTH = ["truth_frames.parquet", "truth_sectors.parquet", "truth_objects.parquet", "map_scale.parquet"]


def _py(*args, run=None, env=None):
    e = dict(os.environ)
    if run:
        e["RAVIDATA_RUN"] = run
    e.update(env or {})
    cmd = [sys.executable, *args]
    print(f"\n$ RAVIDATA_RUN={run} python {' '.join(args)}", flush=True)
    subprocess.run(cmd, check=True, env=e, cwd=ROOT)


def _an(step, *args, run, env=None):
    _py("-m", "analysis", step, "--workers", str(WORKERS), *args, run=run, env=env)


def _truth(run, *, arc=None, model="pi3x"):
    a = ["-m", "analysis.v5", "_truth", "--model", model, "--takes", *CARRIED]
    if arc:
        a += ["--arc", str(arc)]
    _py(*a, run=run)


def _seed(run, names):
    _py("-m", "analysis.seed", SRC, *names, run=run)


def part_checks(run):
    _seed(run, SEED_BASE)
    _py("-m", "analysis.checks", "transport", "--model", "pi3x", run=run)
    _py("-m", "analysis.checks", "maps", "--models", "pi3x", "mapanything", "da3", "vggt", run=run)
    _py("-m", "analysis.checks", "coverage", "--model", "pi3x", run=run)


def part_fov(deg):
    def f(run):
        _seed(run, SEED_BASE)
        _truth(run, arc=deg)
    return f


def part_model(model):
    def f(run):
        _seed(run, SEED_BASE)
        _truth(run, model=model)
        _py("-m", "analysis.checks", "coverage", "--model", model, run=run)
        _py("-m", "analysis.checks", "transport", "--model", model, run=run)
    return f


def part_grid(run):
    _seed(run, SEED_BASE + SEED_TRUTH)
    fams = ["grid", "grid_imu", "grid_oracle"]
    _an("opt", "--protocol", "pooled", "--objective", "arc", "--trials", str(TRIALS), "--families", *fams,
        "--takes", *CARRIED, run=run)
    _an("eval-tuned", "--protocol", "pooled", "--objective", "arc", "--families", *fams, "--takes", *CARRIED, run=run)


PARTS = {
    "checks": part_checks,
    "fov20": part_fov(20), "fov30": part_fov(30), "fov45": part_fov(45),
    "model-mapanything": part_model("mapanything"), "model-da3": part_model("da3"), "model-vggt": part_model("vggt"),
    "grid": part_grid,
}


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
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", "analysis"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return c + ("+uncommitted" if dirty else "")
    except Exception:
        return ""


def plan(parts):
    print(f"inputs (read only): {RESULTS / SRC}")
    print(f"outputs: {RESULTS / OUT}/<part>")
    for p in parts:
        print(f"  {p:20s} {_state(p)}")
    print(f"  {'summary':20s} rebuilt every time (results/{OUT}/summary, V5.md)")


def run(parts):
    if not (RESULTS / SRC / "tables" / "eval_frames.parquet").exists():
        raise SystemExit(f"{RESULTS / SRC}/tables is missing: the inputs of analysis-v5 are the analysis-v4 tables")
    bad = [p for p in parts if _state(p) == "incomplete"]
    if bad:
        raise SystemExit("these parts stopped half-way earlier; nothing is overwritten. Rename or remove the folders, "
                         "then run again:\n" + "\n".join(f"  {RESULTS / OUT / p}" for p in bad))
    t_all = time.time()
    for p in parts:
        if _state(p) == "done":
            print(f"=== {p}: done earlier, skipped")
            continue
        run_name = f"{OUT}/{p}"
        t0 = time.time()
        print(f"=== {p} -> results/{run_name}", flush=True)
        PARTS[p](run_name)
        (RESULTS / OUT / p / "DONE.json").write_text(json.dumps(dict(
            part=p, finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=round((time.time() - t0) / 60, 1),
            source=SRC, commit=_commit(), trials=TRIALS if p == "grid" else None), indent=1), encoding="utf-8")
        print(f"=== {p} done in {(time.time() - t0) / 60:.1f} min (total {(time.time() - t_all) / 60:.1f} min)")
    summary()


# ------------------------------------------------------------------------------------------------ summary
def summary():
    run = f"{OUT}/summary"
    done = {p for p in PARTS if _state(p) == "done"}
    truths = [f"fov60={SRC}"] + [f"{p}={OUT}/{p}" for p in ("fov20", "fov30", "fov45") if p in done] \
        + [f"{p.split('-', 1)[1]}={OUT}/{p}" for p in PARTS if p.startswith("model-") and p in done]
    dets = [f"default={SRC}:eval_frames", f"tuned={SRC}:eval_frames_tuned_pooled_arc"]
    if "grid" in done:
        dets.append(f"grid_v5={OUT}/grid:eval_frames_tuned_pooled_arc")
    (RESULTS / run).mkdir(parents=True, exist_ok=True)
    _py("-m", "analysis.checks", "rescore", "--truth", *truths, "--dets", *dets, run=run)
    if "checks" in done:
        _py("-m", "analysis.checks", "noise", "--coverage-run", f"{OUT}/checks", "--transport-run", f"{OUT}/checks",
            "--maps-run", f"{OUT}/checks", "--truth-run", SRC, run=run)
    write_md(done)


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


def _load(run, name):
    import pandas as pd
    p = RESULTS / run / "tables" / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def write_md(done):
    import numpy as np
    import pandas as pd
    L = [f"# analysis-v5: checks of the ground truth and a re-scoring of the detectors",
         "",
         f"Generated by `python -m analysis.v5 summary` on {time.strftime('%Y-%m-%d %H:%M')} (commit {_commit()}). "
         f"Inputs read from `results/{SRC}`; every table is in `results/{OUT}/<part>/tables`. Parts done: "
         f"{', '.join(sorted(done)) or 'none'}. Intervals: 95 % block bootstrap (5 s blocks, 200 resamples).",
         ""]
    # 1. transport
    T = _load(f"{OUT}/checks", "transport_pi3x")
    if T is not None and len(T):
        T["|dt| (s)"] = pd.cut(T.dt.abs(), [0, 0.5, 1, 2, 3, 4]).astype(str)
        g = T.groupby(["take", "|dt| (s)"]).agg(pairs=("err_3d", "size"),
                                                 median_3d_cm=("err_3d", lambda x: 100 * x.median()),
                                                 median_abs_range_cm=("err_r", lambda x: 100 * x.abs().median()),
                                                 p90_abs_range_cm=("err_r", lambda x: 100 * x.abs().quantile(.9))
                                                 ).reset_index()
        L += ["## 1. Geometry moved by the map poses (Pi3X): error at the still AprilTags",
              "",
              "A still tag seen at t1 is moved with the window's poses and scale to t2 (where the camera sees it "
              "again) and compared with its own solvePnP position. This is how the truth places what the camera "
              "is not seeing at the radar's instant (keyframes within +-4 s).", "", _tab(g, fmt="{:.1f}"), ""]
    # 2. map models
    M = _load(f"{OUT}/checks", "map_check")
    if M is not None and len(M):
        L += ["## 2. Map models: leave-one-window-out error at the tags",
              "",
              "Scale of each tagged window from the pose graph and a factor fitted on the other tagged windows "
              "(lowo, the setting the truth uses for untagged windows); loo = the window's own other tags.", "",
              _tab(M, ["take", "model", "windows", "tagged_windows", "n_lowo", "lowo_med_abs_cm", "lowo_med_abs_pct",
                       "lowo_p90_abs_cm", "loo_med_abs_cm", "window_scale_spread"]), ""]
    # 3. coverage
    covs = []
    for p, m in [("checks", "pi3x")] + [(f"model-{x}", x) for x in ("mapanything", "da3", "vggt")]:
        Cv = _load(f"{OUT}/{p}", f"coverage_{m}")
        if Cv is not None and len(Cv):
            covs.append(Cv)
    if covs:
        Cv = pd.concat(covs, ignore_index=True)
        rows = []
        for (take, model), g in Cv.groupby(["take", "model"]):
            r = dict(take=take, model=model, frames=len(g))
            for D in ("0", "1", "2", "4"):
                r[f"FOV {D} s"] = g[f"cov_{D}s"].mean()
            r["outside cam 0 s"], r["outside cam 4 s"] = g["cov_out_0s"].mean(), g["cov_out_4s"].mean()
            r["FOV 4 s + ground"], r["outside cam 4 s + ground"] = g["covg_4s"].mean(), g["covg_out_4s"].mean()
            if "near_in_cam" in g:
                r["nearest obstacle outside cam"] = 1 - g.near_in_cam.dropna().astype(float).mean()
                r["its keyframe age |dt| median (s)"] = g.near_dt.abs().median()
            rows.append(r)
        L += ["## 3. How much of the radar's field of view (+-60 x +-60 deg, 5 deg cells) the local map covers",
              "",
              "Share of the cells with map points, from the nearest keyframe only (0 s) to the +-4 s the truth uses; "
              "'outside cam' = cells outside the camera view (+-28 deg); '+ ground' = also the cells where the "
              "window's floor plane is within 4.1 m (the truth's ground model).", "",
              _tab(pd.DataFrame(rows)), ""]
    # 4. rescore at the v4 truth
    R = _load(f"{OUT}/summary", "rescore")
    if R is not None and len(R):
        base = R[(R.truth == "fov60") & (R.case == "all")]
        sel = base[(base.dets == "tuned") & (base.rec == "all")].copy()
        if len(sel):
            sel["found 0.25 (const)"] = sel.apply(lambda r: f"{r.found_25:.2f} ({r.const_found_25:.2f})", axis=1)
            sel["gain 0.25 at equal early"] = sel.apply(lambda r: f"{r.gain_matched_25:+.2f}", axis=1)
            sel["found 0.10 (const)"] = sel.apply(lambda r: f"{r.found_10:.2f} ({r.const_found_10:.2f})", axis=1)
            sel["gain 0.10"] = sel.apply(lambda r: _ci(r, "gain_10", "{:+.2f}"), axis=1)
            sel["MAE skill"] = sel.apply(lambda r: _ci(r, "skill_mae", "{:+.2f}"), axis=1)
            sel["r"] = sel.apply(lambda r: _ci(r, "r"), axis=1)
            L += ["## 4. Detectors (tuned in analysis-v4) against the v4 truth, with a tighter tolerance and error skill",
                  "",
                  "found = nearest report within the tolerance; const = the best constant distance (no radar); gain at "
                  "equal early = found minus the best constant whose early-alarm rate is not above the detector's "
                  "(the v4 headline); MAE skill = 1 - MAE / MAE of the median constant (no report = 4.1 m); r = "
                  "Pearson correlation of report and truth.", "",
                  _tab(sel, ["family", "take", "found 0.25 (const)", "gain 0.25 at equal early", "found 0.10 (const)",
                             "gain 0.10", "MAE skill", "r"]), ""]
            per = base[(base.dets == "tuned") & (base.rec != "all")].copy()
            per["rec"] = per.rec.str.split("/").str[-1]
            L += ["Per recording (each walk was recorded three times, once per radar configuration):", "",
                  _tab(per, ["family", "rec", "frames", "found_25", "const_found_25", "gain_matched_25", "found_10",
                             "const_found_10", "skill_mae", "r"]), ""]
            gc = R[(R.truth == "fov60") & (R.dets == "tuned") & (R.rec == "all") & (R.case != "all")]
            if len(gc):
                L += ["Ground nearest vs an obstacle nearer than the ground:", "",
                      _tab(gc, ["family", "take", "case", "frames", "found_25", "const_found_25", "found_10",
                                "const_found_10", "skill_mae", "r"]), ""]
        # 5. cone sensitivity
        fv = R[R.truth.str.startswith("fov") & R.dets.isin(["default", "tuned"]) & (R.rec == "all")
               & (R.case == "all") & R.family.isin(CONE_FAMILIES)].copy()
        if fv.truth.nunique() > 1:
            fv["cone"] = fv.truth.str[3:].astype(int)
            L += ["## 5. Truth cone (+-deg, azimuth = elevation): how well the radar agrees with each truth", "",
                  "The cone where the detectors agree best with the truth (found at 0.10 m, error skill, r) is an "
                  "estimate of the radar's effective field of view; v4 used +-60. The tuned settings were tuned on "
                  "the +-60 truth and so favour it: read the default settings first.", ""]
            for metric in ("found_10", "skill_mae", "r", "gain_matched_25"):
                pv = fv.pivot_table(index=["dets", "take", "family"], columns="cone", values=metric).reset_index()
                pv.columns = [str(c) if not isinstance(c, (int, np.integer)) else f"+-{c}" for c in pv.columns]
                L += [f"**{metric}**", "", _tab(pv), ""]
            tm = fv.groupby(["take", "cone"]).agg(const_found_10=("const_found_10", "first"),
                                                  const_c_25=("const_c_25", "first")).reset_index()
            L += ["Best constant answer per cone:", "", _tab(tm), ""]
        # 6. models
        mo = R[(R.truth.isin(["fov60", "mapanything", "da3", "vggt"])) & (R.dets == "tuned") & (R.rec == "all")
               & (R.case == "all")].copy()
        if mo.truth.nunique() > 1:
            mo["model"] = mo.truth.replace({"fov60": "pi3x"})
            L += ["## 6. Map model of the truth: radar agreement (same detections)", ""]
            for metric in ("found_10", "skill_mae", "r"):
                pv = mo.pivot_table(index=["take", "family"], columns="model", values=metric).reset_index()
                L += [f"**{metric}**", "", _tab(pv), ""]
    # 7. grid
    G4 = _load(SRC, "opt_trials_pooled_arc")
    G5 = _load(f"{OUT}/grid", "opt_trials_pooled_arc")
    if G5 is not None and len(G5):
        rows = []
        for src, G in (("v4", G4[G4.family == "grid"] if G4 is not None else None), ("v5", G5)):
            if G is None:
                continue
            for fam, g in G.groupby("family"):
                r = dict(run=src, family=fam, trials=len(g))
                for b in (0.05, 0.10, 0.20):
                    q = g[g.arc_early_rate <= b]
                    r[f"found @ early<={int(b * 100)}%"] = q.arc_pd.max() if len(q) else np.nan
                d0 = g[g.trial == 0]
                r["default found"], r["default early"] = (d0.arc_pd.iloc[0], d0.arc_early_rate.iloc[0]) if len(d0) \
                    else (np.nan, np.nan)
                rows.append(r)
        L += ["## 7. Occupancy grid moved by the IMU / map poses, tuned like the plain grid", "",
              "Best tuning trial of each family within an early-alarm budget (pooled, arc objective, same trials). "
              "The v4 row is the plain grid of analysis-v4; v5 grid must reproduce it (same seed).", "",
              _tab(pd.DataFrame(rows)), ""]
        if R is not None and len(R):
            gg = R[(R.truth == "fov60") & (R.dets == "grid_v5") & (R.rec == "all") & (R.case == "all")].copy()
            if len(gg):
                gg["MAE skill"] = gg.apply(lambda r: _ci(r, "skill_mae", "{:+.2f}"), axis=1)
                gg["r"] = gg.apply(lambda r: _ci(r, "r"), axis=1)
                L += ["Tuned settings re-scored:", "",
                      _tab(gg, ["family", "take", "found_25", "const_found_25", "gain_matched_25", "found_10",
                                "const_found_10", "MAE skill", "r"]), ""]
    # 8. noise
    N = _load(f"{OUT}/summary", "noise_ceiling")
    if N is not None and len(N):
        L += ["## 8. Ceiling set by the truth's own error", "",
              "A perfect detector scored against the truth perturbed by the measured scale error (section 2, lowo) "
              "and the pose-transport error at the age of the keyframe that gave the nearest obstacle (sections 1 "
              "and 3). 'found' above this ceiling is not measurable with this truth.", "", _tab(N), ""]
    p = RESULTS / OUT / "V5.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"-> {p}")


# ------------------------------------------------------------------------------------------------ the truth step
def _truth_step(argv):
    """The normal truth step, with the cone of the arc truth changed in memory (analysis/truth.py is not edited)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", type=float)
    ap.add_argument("--model", default="pi3x")
    ap.add_argument("--takes", nargs="*")
    a = ap.parse_args(argv)
    from . import common as C
    from . import truth as TR
    if a.arc:
        TR.ARC_HALF_DEG = TR.ARC_EL_HALF_DEG = float(a.arc)
    C.log(f"truth: model {a.model}, cone +-{TR.ARC_HALF_DEG:g} x +-{TR.ARC_EL_HALF_DEG:g} deg, takes {a.takes}")
    t0 = time.time()
    TR.run(a.takes, model=a.model)
    C.manifest("truth", dict(model=a.model, takes=a.takes, arc_half_deg=TR.ARC_HALF_DEG,
                             arc_el_half_deg=TR.ARC_EL_HALF_DEG, via="analysis.v5"), time.time() - t0)


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if not a or a[0] in ("-h", "--help"):
        raise SystemExit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "_truth":
        return _truth_step(rest)
    global TRIALS, WORKERS
    for opt in ("--trials", "--workers"):                  # make analysis-v5 TRIALS=80 WORKERS=4
        if opt in rest:
            i = rest.index(opt)
            if opt == "--trials":
                TRIALS = int(rest[i + 1])
            else:
                WORKERS = int(rest[i + 1])
            rest = rest[:i] + rest[i + 2:]
    parts = rest or list(PARTS)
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
