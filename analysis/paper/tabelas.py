"""Data of every table of the thesis (JSON only; the tables are typeset in Typst from these files, so every number in
the text comes from the results). One file per table, tab_<name>.json: {"rows": [...], plus notes}. Sources: the
analysis-v4 tables (calibration, timing), analysis-v5 (map models, coverage, moved grids) and analysis-v6 (labels)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import common as C
from . import common as P

SETS = ["raw6", "raw12", "raw18", "ca_cfar", "os_cfar", "cfar_dbscan", "grid", "rd_cfar", "grid_doppler"]
MODELS = ["pi3x", "da3", "mapanything", "vggt"]


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _row(r, keys):
    return {k: (_f(r[k]) if k in r else None) for k in keys}


def configs():
    import h5py
    T = C.load_table("timing"); N = C.load_table("noise")
    rows = []
    for cfg in ["tcc-1d-40mm", "tcc-2d-40mm-12fps", "tcc-2d-40mm"]:
        rec = next(r for t in C.TAKES for r in C.recordings(t) if r.config == cfg)
        with h5py.File(rec.file, "r") as h:
            c = json.loads(h.attrs["config_json"]); shape = h["cube"].shape
            v = h["v_axis"][:] if "v_axis" in h else None
        t = T[T.config == cfg]; n = N[(N.config == cfg) & (N.r >= 0.3) & (N.r <= 4.1)]
        rows.append(dict(config=cfg, dims="1D" if shape[1] == 1 else "2D", bandwidth_ghz=3.75, range_bins=int(shape[3]),
                         bin_cm=c["range_res_mm"] / 10, range_max_m=c["range_max_mm"] / 1000, chirps=c["chirp_num"],
                         doppler_bins=int(shape[1]), v_res_ms=None if v is None else float(np.diff(v)[0]),
                         v_max_ms=None if v is None else float(np.abs(v).max()), frame_period_ms=c["frame_period_ms"],
                         fps_measured=float(t.fps.median()), lost_pct=float(t.lost_pct.median()),
                         jitter_ms=float(t.dt_std_ms.median()), recordings=int(len(t)), frames=int(t.frames.sum()),
                         temporal_noise_db=_f(n.tvar_db.median())))
    return dict(rows=rows, note="bandwidth from the configuration notes (B = c / 2 * bin); fps, loss and jitter: medians "
                                "over the recordings (analysis-v4 timing); temporal noise: median over 0.3-4.1 m, RX, static takes")


def calibration():
    e = C.load_json("extrinsic"); a = C.load_json("angle_calib"); M = C.load_table("calib_moving")
    med = lambda k: float(np.median(np.abs(M[k].dropna())))
    per = {t: dict(n=int(len(g)), az_med_deg=float(np.median(np.abs(g.az_resid_deg))),
                   range_med_cm=float(np.median(np.abs(g.range_resid_m)) * 100)) for t, g in M.groupby("take")}
    return dict(sightings=int(len(M)), takes=per, range_bias_cm=e["range_bias_m"] * 100,
                range_resid_mad_cm=e["range_resid_mad_m"] * 100, range_resid_rms_cm=e["range_resid_rms_m"] * 100,
                az_sign=a["az"]["sign"], az_offset_rad=a["az"]["offset_rad"], az_R=a["az"]["R"], az_resid_med_deg=med("az_resid_deg"),
                el_sign=a["el"]["sign"], el_offset_rad=a["el"]["offset_rad"], el_R=a["el"]["R"], el_resid_med_deg=med("el_resid_deg"),
                az_out_of_sample_deg=[2.8, 2.9],
                note="fitted on the AprilTag person walking in front of the still radar (recording mean removed); "
                     "az_out_of_sample_deg: fit on one take, tested on the others (check of 2026-11-15, TCC2_DECISIONS)")


def models():
    M = P.table(P.V5, "checks", "map_check")
    rows = []
    for m in MODELS:
        part = "checks" if m == "pi3x" else f"model-{m}"
        try:
            Cv = P.table(P.V5, part, f"coverage_{m}")
        except SystemExit:
            Cv = None
        run = json.loads((C.DATA / "derived" / "maps-v1" / m / "indoor_course" / "run.json").read_text(encoding="utf-8"))
        ws = run["windows"]
        for take in C.CARRIED:
            r = M[(M.model == m) & (M["take"] == take)]
            if not len(r):
                continue
            r = r.iloc[0]
            cv = Cv[Cv["take"] == take] if Cv is not None else None
            rows.append(dict(model=m, take=take, windows=int(r.windows), tagged_windows=int(r.tagged_windows),
                             lowo_med_cm=_f(r.lowo_med_abs_cm), lowo_med_pct=_f(r.lowo_med_abs_pct), lowo_p90_cm=_f(r.lowo_p90_abs_cm),
                             loo_med_cm=_f(r.loo_med_abs_cm), cover_4s=None if cv is None else _f(cv.cov_4s.mean()),
                             cover_4s_floor=None if cv is None else _f(cv.covg_4s.mean()),
                             window=int(run["window"]), overlap=int(run["overlap"]),
                             fps=float(np.median([w["fps"] for w in ws])), peak_vram_gb=float(max(w["peak_alloc_gb"] for w in ws)),
                             gpu=run.get("gpu")))
    return dict(rows=rows, note="lowo: scale of each tagged window from the pose graph x a factor fitted on the other "
                                "tagged windows, error at its tags; cover: share of the +-60 deg field of view (5 deg cells) "
                                "with map points within +-4 s (and with the floor plane); fps / VRAM: indoor run, GPU as listed")


def labels_main():
    S = P.table(P.V6, "labels", "labels_summary")
    S = S[(S.cone == P.CONE) & (S.tol_bins == P.TOL)]
    keys = ["returns_per_frame", "share_obstacle", "share_obstacle_lo", "share_obstacle_hi", "shift_obstacle", "lift_obstacle",
            "lift_obstacle_lo", "lift_obstacle_hi", "share_floor_steep", "share_floor_grazing", "share_nothing",
            "fp_per_frame", "fp_per_frame_lo", "fp_per_frame_hi", "recall_nearest", "recall_nearest_lo",
            "recall_nearest_hi", "recall_all", "range_chance_obstacle", "cover", "frames", "returns"]
    out = {}
    for take in ["carried", "indoor_course", "outdoor_course"]:
        out[take] = [dict(set=s, kind=S[(S.set == s)].kind.iloc[0]) | _row(S[(S.set == s) & (S["take"] == take) & (S.rec == "all")].iloc[0], keys)
                     for s in SETS if len(S[(S.set == s) & (S["take"] == take) & (S.rec == "all")])]
    alarms = []
    for s in SETS:
        r = S[(S.set == s) & (S["take"] == "carried") & (S.rec == "all")]
        if not len(r):
            continue
        r = r.iloc[0]
        for D in ("1", "1.5", "2"):
            alarms.append(dict(set=s, D_m=float(D)) | {k: _f(r[f"alarm{D}_{k}"]) for k in
                                                       ("pos_frames", "tp", "fp", "fn", "tn", "precision", "recall", "fp_rate")})
    per_rec = [dict(set=r["set"], rec=r["rec"].split("/")[-1], take=r["take"], config=r["config"]) | _row(r, keys)
               for _, r in S[(S.set.isin(["raw12", "ca_cfar"])) & S["take"].isin(C.CARRIED) & (S.rec != "all")].iterrows()]
    still = [dict(set=r["set"]) | _row(r, keys) for _, r in
             S[(S["take"] == "still") & (S.rec == "all") & S.set.isin(["raw12", "moving12", "ca_cfar"])].iterrows()]
    A = P.table(P.V6, "labels", "labels_summary")
    sens = [dict(set=r["set"], cone=int(r["cone"]), tol_bins=int(r["tol_bins"])) | _row(r, keys) for _, r in
            A[(A["take"] == "carried") & (A.rec == "all") & A.set.isin(["raw12", "ca_cfar"])].iterrows()]
    still_cones = [dict(set=r["set"], cone=int(r["cone"])) | _row(r, keys) for _, r in
                   A[(A["take"] == "still") & (A.rec == "all") & (A.tol_bins == P.TOL) & A.set.isin(["raw12", "moving12"])].iterrows()]
    return dict(main=out, alarms=alarms, per_rec=per_rec, still=still, still_cones=still_cones, sensitivity=sens,
                cone=P.CONE, tol_bins=P.TOL)


def grids():
    R = P.table(P.V5, "summary", "rescore")
    R = R[(R.dets == "grid_v5") & (R.truth == "fov60") & (R.rec == "all") & (R.case == "all")]
    T4 = C.load_table("opt_trials_pooled_arc"); T5 = P.table(P.V5, "grid", "opt_trials_pooled_arc")
    rows = []
    for fam in ["grid", "grid_imu", "grid_oracle"]:
        r = {take: _row(R[(R.family == fam) & (R["take"] == take)].iloc[0], ["r", "r_lo", "r_hi", "medae", "mae"])
             for take in ["both walks", "indoor_course", "outdoor_course"]}
        g = T5[T5.family == fam]
        rows.append(dict(family=fam, trials=int(len(g)), corr=r))
    g4 = T4[T4.family == "grid"]; g5 = T5[T5.family == "grid"]
    same = bool(np.allclose(np.sort(g4.arc_pd.to_numpy()), np.sort(g5.arc_pd.to_numpy())))
    return dict(rows=rows, control_reproduces_v4=same,
                note="r: Pearson correlation between the nearest reported distance and the nearest thing in the field of "
                     "view (v4 truth, the floor included), 95 % block bootstrap; medae: median |error| (m); 80 trials each")


def run():
    for name, fn in [("configuracoes", configs), ("calibracao", calibration), ("modelos", models),
                     ("rotulos", labels_main), ("grades", grids)]:
        P.save_json(f"tab_{name}", fn())
        print("tab_" + name)


if __name__ == "__main__":
    run()
