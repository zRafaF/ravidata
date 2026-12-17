"""analysis-v5: checks of the carried-take ground truth and a re-scoring of the detectors (no new measurements).

    python -m analysis.checks coverage  [--model pi3x] [--stride 5]   -> coverage            (per radar frame)
    python -m analysis.checks transport [--model pi3x]                 -> transport           (per tag pair)
    python -m analysis.checks maps      [--models ...]                 -> map_check           (per take x model)
    python -m analysis.checks rescore   --truth NAME=RUN ... --dets NAME=RUN:TABLE ...   -> rescore
    python -m analysis.checks noise     [--coverage-run RUN --transport-run RUN --maps-run RUN --truth-run RUN] -> noise_ceiling

Everything is written to results/<RAVIDATA_RUN>/tables; other runs are only read.

coverage   How much of the radar's field of view (+-60 x +-60 deg, 5 deg cells) the local map of the truth covers at
           each radar frame, from the nearest keyframe only (0 s) up to the +-4 s the truth uses; split into the cells
           inside the camera view (+-28 deg) and outside it; with and without the window's floor plane (the ground
           model of the truth). Also where the truth's nearest obstacle comes from: its azimuth / elevation and the
           time between that keyframe and the radar frame. This is the measured version of the step-3 argument (the
           windowed map covers the radar's field of view, wider than the camera's).
transport  The truth outside the camera view is geometry seen at another keyframe, moved to the radar time with the
           map window's poses and metric scale. Its error is measured on the still AprilTags (floor tags, chairs):
           a tag seen at t1 is moved with the poses to t2, where the camera sees it again, and compared with its own
           solvePnP position at t2. Error as a function of |t2 - t1| (0..4 s = the truth's window).
maps       Leave-one-window-out error at the tags (as fig_validacao) for every map model with local maps: the
           scale of a tagged window from the pose graph and a factor fitted on the OTHER tagged windows.
rescore    Every detection table (eval_frames*: the nearest report of every frame, arc_det) against every truth
           variant (truth_frames: arc_r), per recording / take / both walks, at 0.10 and 0.25 m, with:
           found, early, late; mean absolute error (no report = nothing nearer than R_MAX = 4.1 m) and its skill
           over the best constant answer (1 - MAE / MAE_const); Pearson r; the best constant answer with and without
           the detector's early-alarm rate as a budget; 95 % block-bootstrap intervals (5 s blocks).
noise      Ceiling on 'found' that the truth's own error allows: a perfect detector scored against the truth
           perturbed by the measured scale error (maps) and the pose-transport error at the age of the keyframe
           that gave the nearest obstacle (coverage + transport).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import common as C
from . import geometry as G
from . import truth as TR

CELL_DEG = 5.0
FOV_DEG = 60.0
DT_LIST = (0.0, 1.0, 2.0, 4.0)
STILL_KINDS = ("floor_tag", "chair")
TOLS = (0.10, 0.25)
BLOCK_S = 5.0
N_BOOT = 200


# ------------------------------------------------------------------------------------------------ coverage
def _cells():
    na = int(round(2 * FOV_DEG / CELL_DEG))
    c = np.radians(-FOV_DEG + CELL_DEG * (np.arange(na) + 0.5))
    A, E = np.meshgrid(c, c)                                   # rows = elevation, cols = azimuth
    U = np.stack([np.cos(E) * np.sin(A), -np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)
    incam = ((np.abs(np.degrees(A)) <= G.HFOV_HALF_DEG) & (np.abs(np.degrees(E)) <= G.HFOV_HALF_DEG)).ravel()
    return na, U, incam


def coverage(model="pi3x", stride=5, takes=None):
    import pandas as pd
    from .maps import TakeMaps, interp_poses
    tags = C.load_tags(required=False)
    trc = TR.t_rc()
    na, U, incam = _cells()
    rows = []
    for take in [t for t in C.available_takes(takes) if t in C.CARRIED]:
        if not (C.DATA / "derived" / "maps-v1" / model / take).exists():
            C.log(f"  no {model} maps for {take}: skipped")
            continue
        tm = TakeMaps(take, model)
        tm.fit_scale(tags)
        t_kf = tm.t[tm.kf]
        clouds = {}
        for rec in C.recordings(take):
            t = C.radar_times(rec, C.default_max_frames())
            for f in C.bar(range(0, len(t), stride), desc=f"coverage {model} {rec.key}", unit="frame"):
                tt = float(t[f])
                i = int(tm.kf[int(np.argmin(np.abs(t_kf - tt)))])
                k_own = tm.owner[i][0]
                P, tk, hh, s_w, t_w, c2w_w, pl_w = TR.window_cloud(tm, take, k_own, clouds)
                if not (t_w.min() - 0.05 <= tt <= t_w.max() + 0.05):
                    continue
                Tw = interp_poses(t_w, c2w_w, np.array([tt]))[0]
                if not np.isfinite(Tw).all():
                    continue
                dtk = np.abs(tk - tt)
                sel = dtk <= TR.ARC_WINDOW_S
                Q = (P[sel] - Tw[:3, 3]) @ Tw[:3, :3] * s_w
                r, az, el = G.polar(G.to_radar(Q, trc))
                ds, hs, tks = dtk[sel], hh[sel], tk[sel]
                inb = (np.abs(az) <= FOV_DEG) & (np.abs(el) <= FOV_DEG) & (r >= G.R_MIN)
                ia = np.clip(np.floor((az + FOV_DEG) / CELL_DEG).astype(int), 0, na - 1)
                ie = np.clip(np.floor((el + FOV_DEG) / CELL_DEG).astype(int), 0, na - 1)
                cell = ie * na + ia
                h_cam = float((Tw[:3, 3] * s_w) @ pl_w[0] + pl_w[1])
                n_c = Tw[:3, :3].T @ pl_w[0]
                down = -(U @ n_c)
                ground = (down > 1e-6) & (h_cam / np.maximum(down, 1e-6) <= G.R_MAX) if h_cam > 0 else \
                    np.zeros(len(U), bool)
                row = dict(take=take, rec=rec.key, config=rec.config, f=f, t=tt, model=model, h_cam=h_cam,
                           ground_share=float(ground.mean()))
                d0 = float(ds.min()) if len(ds) else np.nan
                for D in DT_LIST:
                    m = inb & (ds <= max(D, d0 + 1e-6))               # D = 0: the nearest keyframe only
                    cov = np.zeros(na * na, bool)
                    cov[cell[m]] = True
                    covg = cov | ground
                    key = f"{D:g}s"
                    row[f"cov_{key}"] = float(cov.mean())
                    row[f"cov_in_{key}"] = float(cov[incam].mean())
                    row[f"cov_out_{key}"] = float(cov[~incam].mean())
                    row[f"covg_{key}"] = float(covg.mean())
                    row[f"covg_out_{key}"] = float(covg[~incam].mean())
                # where the truth's nearest obstacle comes from (same rule as truth.arc_truth: beam, > 0.12 m)
                obs = inb & (hs > TR.H_OBS_MIN) & (hs < TR.H_OBS_MAX)
                if obs.any():
                    q = int(np.argmin(np.where(obs, r, np.inf)))
                    row.update(near_r=float(r[q]), near_az=float(az[q]), near_el=float(el[q]),
                               near_dt=float(tks[q] - tt),
                               near_in_cam=bool(abs(az[q]) <= G.HFOV_HALF_DEG and abs(el[q]) <= G.HFOV_HALF_DEG))
                rows.append(row)
    D = pd.DataFrame(rows)
    C.save_table(D, f"coverage_{model}")
    if len(D):
        cols = [c for c in D.columns if c.startswith(("cov_", "covg_"))]
        C.log("\n" + D.groupby("take")[cols].mean().T.round(3).to_string())
        if "near_in_cam" in D:
            C.log("nearest obstacle outside the camera view: "
                  + D.groupby("take").near_in_cam.apply(lambda x: 1 - x.dropna().astype(float).mean()).round(3)
                  .to_string())
    return D


# ------------------------------------------------------------------------------------------------ transport
def transport(model="pi3x", max_group=400, seed=0, takes=None):
    import pandas as pd
    from .maps import TakeMaps, interp_poses
    tags = C.load_tags()
    rng = np.random.default_rng(seed)
    rows = []
    for take in [t for t in C.available_takes(takes) if t in C.CARRIED]:
        if not (C.DATA / "derived" / "maps-v1" / model / take).exists():
            continue
        tm = TakeMaps(take, model)
        tm.fit_scale(tags)
        T = tags[(tags["take"] == take) & (tags.reproj_px < 2.0) & (tags.view_deg < 70)
                 & tags.kind.isin(STILL_KINDS)].sort_values("t_host")
        for k in range(len(tm.wfiles)):
            w = tm.window(k)
            t_w = tm.t[w["idx"]]
            s = tm.metric(k)
            q = T[(T.t_host >= t_w.min()) & (T.t_host <= t_w.max())]
            if len(q) < 2:
                continue
            Tq = interp_poses(t_w, w["c2w"], q.t_host.to_numpy(float))
            ok = np.isfinite(Tq).all((1, 2))
            q, Tq = q[ok], Tq[ok]
            Pc = q[["tx", "ty", "tz"]].to_numpy(float)
            Wp = np.einsum("nij,nj->ni", Tq[:, :3, :3], Pc / s) + Tq[:, :3, 3]          # window units
            ids, tt = q.id.to_numpy(), q.t_host.to_numpy(float)
            for tid in np.unique(ids):
                g = np.flatnonzero(ids == tid)
                if len(g) > max_group:
                    g = np.sort(rng.choice(g, max_group, replace=False))
                a, b = np.meshgrid(g, g, indexing="ij")
                m = (a != b) & (np.abs(tt[a] - tt[b]) <= TR.ARC_WINDOW_S)
                a, b = a[m], b[m]
                if not len(a):
                    continue
                pred = np.einsum("nji,nj->ni", Tq[b, :3, :3], Wp[a] - Tq[b, :3, 3]) * s   # R_b^T (W - c_b) * s
                err = pred - Pc[b]
                rb = np.linalg.norm(Pc[b], axis=1)
                rows.append(pd.DataFrame(dict(
                    take=take, model=model, window=k, id=int(tid), kind=C.TAG_KIND.get(int(tid), "?"),
                    scale_src=getattr(tm, "scale_src", ["?"] * len(tm.wfiles))[k], dt=tt[b] - tt[a],
                    r=rb, err_3d=np.linalg.norm(err, axis=1), err_r=np.linalg.norm(pred, axis=1) - rb)))
    D = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    C.save_table(D, f"transport_{model}")
    if len(D):
        D["dt_bin"] = pd.cut(D.dt.abs(), [0, 0.5, 1, 2, 3, 4])
        C.log("\n" + D.groupby(["take", "dt_bin"], observed=True).agg(
            pairs=("err_3d", "size"), med_err_3d_cm=("err_3d", lambda x: 100 * x.median()),
            med_abs_err_r_cm=("err_r", lambda x: 100 * x.abs().median()),
            p90_abs_err_r_cm=("err_r", lambda x: 100 * x.abs().quantile(0.9))).round(1).to_string())
    return D


# ------------------------------------------------------------------------------------------------ maps (per model)
def maps_check(models=("pi3x", "mapanything", "da3", "vggt"), takes=None):
    import pandas as pd
    from .maps import TakeMaps
    tags = C.load_tags()
    rows, err_rows = [], []
    for model in models:
        for take in [t for t in C.available_takes(takes) if t in C.CARRIED]:
            if not (C.DATA / "derived" / "maps-v1" / model / take).exists() \
                    or not (C.DATA / "derived" / "maps-v1" / "fused" / model / take / "poses.npz").exists():
                C.log(f"  {model} {take}: maps or fused poses missing, skipped")
                continue
            tm = TakeMaps(take, model)
            R = pd.DataFrame(tm.fit_scale(tags))
            if not len(R):
                continue
            ws = np.asarray(tm.fused["window_s"], float)
            tagged = {k: float(g.ratio.median()) for k, g in R.groupby("window") if len(g) >= 3}
            lowo = []
            for k in tagged:
                others = [v / ws[j] for j, v in tagged.items() if j != k]
                if not others:
                    continue
                g_k = float(np.median(others))
                q = R[R.window == k]
                lowo += [(float(tz), float(mz * ws[k] * g_k - tz)) for tz, mz in zip(q.tag_z, q.map_z)]
            loo = []
            for k, g in R.groupby("window"):
                if len(g) < 4:
                    continue
                r_, mz, tz = g.ratio.to_numpy(), g.map_z.to_numpy(), g.tag_z.to_numpy()
                loo += [(float(tz[i]), float(mz[i] * np.median(np.delete(r_, i)) - tz[i])) for i in range(len(g))]
            lowo, loo = np.array(lowo).reshape(-1, 2), np.array(loo).reshape(-1, 2)
            ratio_w = np.array(list(tagged.values()))
            rows.append(dict(take=take, model=model, windows=len(tm.wfiles), tagged_windows=len(tagged),
                             sightings=len(R), n_lowo=len(lowo),
                             lowo_med_abs_cm=float(np.median(np.abs(lowo[:, 1])) * 100) if len(lowo) else np.nan,
                             lowo_med_abs_pct=float(np.median(np.abs(lowo[:, 1]) / lowo[:, 0]) * 100) if len(lowo) else np.nan,
                             lowo_p90_abs_cm=float(np.percentile(np.abs(lowo[:, 1]), 90) * 100) if len(lowo) else np.nan,
                             n_loo=len(loo),
                             loo_med_abs_cm=float(np.median(np.abs(loo[:, 1])) * 100) if len(loo) else np.nan,
                             loo_med_abs_pct=float(np.median(np.abs(loo[:, 1]) / loo[:, 0]) * 100) if len(loo) else np.nan,
                             window_scale_spread=float(ratio_w.std() / ratio_w.mean()) if len(ratio_w) > 1 else np.nan))
            err_rows += [dict(take=take, model=model, kind="lowo", tag_z=a, err=b) for a, b in lowo]
            err_rows += [dict(take=take, model=model, kind="loo", tag_z=a, err=b) for a, b in loo]
    D = pd.DataFrame(rows)
    C.save_table(D, "map_check")
    C.save_table(pd.DataFrame(err_rows), "map_check_errors")
    if len(D):
        C.log("\n" + D.round(2).to_string(index=False))
    return D


# ------------------------------------------------------------------------------------------------ rescore
def _load(run, table):
    import pandas as pd
    p = C.RESULTS / run / "tables" / f"{table}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


def _truth(run):
    T = _load(run, "truth_frames")
    if T is None:
        return None
    T = T[T["take"].isin(C.CARRIED)].copy()
    T["arc_truth"] = np.where(T.arc_complete.fillna(False).astype(bool), T.arc_r, np.nan)
    T["ground_nearest"] = T.arc_floor_r <= T.arc_obs_r.fillna(np.inf)
    t0 = T.groupby("rec").t.transform("min")
    T["block"] = T.rec.factorize()[0] * 100000 + ((T.t - t0) // BLOCK_S).astype(int)
    return T[["rec", "take", "config", "f", "t", "block", "arc_truth", "ground_nearest"]]


def _const_tables(tr):
    cs = np.arange(0.30, 4.10 + 1e-9, 0.02)
    out = {}
    for tol in TOLS:
        hit = np.abs(tr[None] - cs[:, None]) <= tol
        early = cs[:, None] < tr[None] - tol
        out[tol] = (cs, hit.mean(1), early.mean(1), hit)
    return out


def _metrics(tr, de, const, idx=None):
    if idx is not None:
        tr, de = tr[idx], de[idx]
    n = len(tr)
    rep = np.isfinite(de)
    dd = np.where(rep, de, G.R_MAX)                              # no report = nothing nearer than R_MAX
    m = dict(frames=n, report_rate=float(rep.mean()))
    for tol in TOLS:
        k = f"{int(round(tol * 100))}"
        m[f"found_{k}"] = float((rep & (np.abs(de - tr) <= tol)).mean())
        m[f"early_{k}"] = float((rep & (de < tr - tol)).mean())
        m[f"late_{k}"] = float((~rep | (de > tr + tol)).mean())
        if const is not None:
            cs, chit, cearly, H = const[tol]
            c = cs[int(np.argmax(chit))] if idx is None else const["c_" + k]
            m[f"const_found_{k}"] = float((np.abs(tr - c) <= tol).mean())
    mae = float(np.abs(dd - tr).mean())
    cmed = const["c_med"] if const is not None and "c_med" in const else float(np.median(tr))
    mae_c = float(np.abs(tr - cmed).mean())
    m.update(mae=mae, medae=float(np.median(np.abs(dd - tr))), mae_const=mae_c,
             skill_mae=1 - mae / mae_c if mae_c > 0 else np.nan,
             r=float(np.corrcoef(dd, tr)[0, 1]) if n > 2 and dd.std() > 0 and tr.std() > 0 else np.nan)
    for tol in TOLS:
        k = f"{int(round(tol * 100))}"
        if f"const_found_{k}" in m:
            m[f"gain_{k}"] = m[f"found_{k}"] - m[f"const_found_{k}"]
    return m


BOOT_KEYS = ("found_10", "found_25", "gain_10", "gain_25", "skill_mae", "r", "early_25")


def _group_stats(tr, de, block, rng, boot=True):
    ct = _const_tables(tr)
    out = {}
    for tol in TOLS:
        k = f"{int(round(tol * 100))}"
        cs, chit, cearly, _ = ct[tol]
        j = int(np.argmax(chit))
        ct["c_" + k] = float(cs[j])
        out[f"const_c_{k}"] = float(cs[j])
    ct["c_med"] = float(np.median(tr))
    m = _metrics(tr, de, ct)
    out.update(m)
    for tol in TOLS:                                             # constant answer within the detector's early budget
        k = f"{int(round(tol * 100))}"
        cs, chit, cearly, _ = ct[tol]
        okc = cearly <= m[f"early_{k}"] + 1e-12
        out[f"const_found_matched_{k}"] = float(chit[okc].max()) if okc.any() else 0.0
        out[f"gain_matched_{k}"] = m[f"found_{k}"] - out[f"const_found_matched_{k}"]
    if boot:
        ub = np.unique(block)
        if len(ub) >= 4:
            members = {b: np.flatnonzero(block == b) for b in ub}
            vals = {k: [] for k in BOOT_KEYS}
            for _ in range(N_BOOT):
                pick = rng.choice(ub, len(ub))
                idx = np.concatenate([members[b] for b in pick])
                mb = _metrics(tr, de, ct, idx)
                for k in BOOT_KEYS:
                    vals[k].append(mb.get(k, np.nan))
            for k in BOOT_KEYS:
                v = np.asarray(vals[k], float)
                out[f"{k}_lo"], out[f"{k}_hi"] = float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
    return out


def rescore(truths: dict, dets: dict, families=None, boot=True, seed=0):
    """truths: name -> run (its truth_frames); dets: name -> (run, table) (eval_frames* with arc_det)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    T_all = {n: _truth(r) for n, r in truths.items()}
    for tn, T in T_all.items():
        if T is None:
            C.log(f"  truth {tn} ({truths[tn]}): no truth_frames, skipped")
    for dn, (run, table) in dets.items():
        E = _load(run, table)
        if E is None:
            C.log(f"  detections {dn} ({run}/{table}): missing, skipped")
            continue
        E = E[E["take"].isin(C.CARRIED)][["rec", "f", "family", "variant", "arc_det"]]
        if families:
            E = E[E.family.isin(families)]
        for tn, T in T_all.items():
            if T is None:
                continue
            J = E.merge(T, on=["rec", "f"], how="inner")
            J = J[np.isfinite(J.arc_truth)]
            groups = []
            for (fam, var), g in J.groupby(["family", "variant"]):
                groups.append((fam, var, "both walks", "all", "all", g))
                for take, gt in g.groupby("take"):
                    groups.append((fam, var, take, "all", "all", gt))
                    for case, gc in gt.groupby("ground_nearest"):
                        groups.append((fam, var, take, "all", "ground nearest" if case else "obstacle nearer", gc))
                    for (rec, cfg), gr in gt.groupby(["rec", "config"]):
                        groups.append((fam, var, take, rec, "all", gr))
            for fam, var, take, rec, case, g in C.bar(groups, desc=f"rescore {dn} x {tn}", unit="group", leave=False):
                st = _group_stats(g.arc_truth.to_numpy(float), g.arc_det.to_numpy(float), g.block.to_numpy(), rng,
                                  boot=boot and case == "all")
                rows.append(dict(truth=tn, truth_run=truths[tn], dets=dn, dets_run=run, family=fam, variant=var,
                                 take=take, rec=rec, case=case, config=g.config.iloc[0] if rec != "all" else "all")
                            | st)
    D = pd.DataFrame(rows)
    C.save_table(D, "rescore")
    return D


# ------------------------------------------------------------------------------------------------ noise ceiling
def noise(coverage_run, transport_run, maps_run, truth_run="analysis-v4", model="pi3x", n_draw=50, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    Cv = _load(coverage_run, f"coverage_{model}")
    Tr = _load(transport_run, f"transport_{model}")
    Me = _load(maps_run, "map_check_errors")
    if Cv is None or Tr is None or Me is None:
        raise SystemExit("noise: needs coverage, transport and map_check_errors (run those first)")
    Tf = _truth(truth_run)
    rows = []
    edges = np.array([0, 0.5, 1, 2, 3, 4.0001])
    for take, cv in Cv.groupby("take"):
        rel = Me[(Me["take"] == take) & (Me.model == model) & (Me.kind == "lowo")]
        rel = (rel.err / rel.tag_z).to_numpy()
        tr = Tr[Tr["take"] == take]
        bins = np.digitize(tr.dt.abs().to_numpy(), edges) - 1
        er = tr.err_r.to_numpy()
        by_bin = {b: er[bins == b] for b in np.unique(bins)}
        if Tf is None:
            raise SystemExit(f"noise: no truth_frames in {truth_run}")
        cv = cv.merge(Tf[["rec", "f", "arc_truth", "ground_nearest"]], on=["rec", "f"], how="inner")
        cv = cv[np.isfinite(cv.arc_truth)]
        r = cv.arc_truth.to_numpy()
        g = cv.ground_nearest.to_numpy(bool)
        nb = np.clip(np.digitize(np.abs(np.nan_to_num(cv.near_dt.to_numpy(), nan=0.0)), edges) - 1, 0, len(edges) - 2)
        for tol in TOLS:
            hits = []
            for _ in range(n_draw):
                e = r * rng.choice(rel, len(r)) if len(rel) else np.zeros(len(r))
                et = np.array([rng.choice(by_bin[b]) if b in by_bin and len(by_bin[b]) else 0.0 for b in nb])
                e = e + np.where(g, 0.0, et)                    # the ground: scale error only (floor plane)
                hits.append((np.abs(e) <= tol).mean())
            rows.append(dict(take=take, model=model, tol=tol, frames=len(r), found_ceiling=float(np.mean(hits)),
                             ground_share=float(g.mean())))
    D = pd.DataFrame(rows)
    C.save_table(D, "noise_ceiling")
    C.log("\n" + D.round(3).to_string(index=False))
    return D


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m analysis.checks", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["coverage", "transport", "maps", "rescore", "noise"])
    ap.add_argument("--model", default="pi3x")
    ap.add_argument("--models", nargs="*", default=["pi3x", "mapanything", "da3", "vggt"])
    ap.add_argument("--stride", type=int, default=5, help="coverage: every N-th radar frame")
    ap.add_argument("--takes", nargs="*")
    ap.add_argument("--truth", nargs="*", default=[], help="rescore: NAME=RUN (its truth_frames)")
    ap.add_argument("--dets", nargs="*", default=[], help="rescore: NAME=RUN:TABLE (an eval_frames table)")
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--no-boot", action="store_true")
    ap.add_argument("--coverage-run"); ap.add_argument("--transport-run"); ap.add_argument("--maps-run")
    ap.add_argument("--truth-run", default="analysis-v4", help="noise: the truth the ceiling is computed on")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.what == "coverage":
        coverage(a.model, a.stride, a.takes)
    elif a.what == "transport":
        transport(a.model, takes=a.takes)
    elif a.what == "maps":
        maps_check(a.models, a.takes)
    elif a.what == "rescore":
        truths = dict(x.split("=", 1) for x in a.truth)
        dets = {k: tuple(v.split(":", 1)) for k, v in (x.split("=", 1) for x in a.dets)}
        rescore(truths, dets, a.families, boot=not a.no_boot)
    elif a.what == "noise":
        noise(a.coverage_run or C.RUN, a.transport_run or C.RUN, a.maps_run or C.RUN, a.truth_run, a.model)
    C.manifest(f"checks-{a.what}", vars(a), time.time() - t0)


if __name__ == "__main__":
    main()
