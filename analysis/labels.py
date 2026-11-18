"""analysis-v6: what each radar return is. Every return of every frame is checked against the 3D ground truth at
that instant: is there an obstacle surface at its range inside the radar's beam, only the floor, or nothing?

    python -m analysis.labels profiles   per radar frame, the ranges where the map has an obstacle surface / the floor,
                                         inside cones of +-28 (camera view), +-45 (the radar's effective field of view
                                         in analysis-v5) and +-60 deg (datasheet) -> profiles/<take>__<rec>.npz
    python -m analysis.labels label [--profiles RUN] [--params RUN]
                                         run every detection set, label every return, summarise -> tables

Labels of a return at range r (bins of 4 cm = the radar's range resolution; tolerance +-k bins):
  obstacle        the first surface of some direction inside the cone (2 deg cells; the radar does not see behind
                  it) is a map obstacle point (> 0.12 m above the floor, or a tagged person) at r
  floor (steep)   no obstacle, but the floor plane crosses the cone at r with incidence <= 60 deg from the normal
  floor (grazing) only the floor, at grazing incidence (> 60 deg: weak backscatter expected)
  nothing         no surface of the map inside the cone at r: a false positive (noise, multipath, ghost, or something
                  the map does not contain: the coverage of the cone is reported with it)
Priority: obstacle > floor (steep) > floor (grazing) > nothing.

Detection sets: raw returns (every local power peak 6 / 12 / 18 dB above the frame's median, no detector), the
pipeline families at their default settings and at the analysis-v4 tuned settings, and (still takes) the moving
returns (recording mean removed, 12 dB).

Measures per set, take / recording, cone and tolerance:
  precision          share of the returns labelled obstacle (+ the shares of floor and nothing; nothing = false positives)
  shifted baseline   the same returns labelled with the map of another moment of the same recording (frames shifted by
                     1/4, 1/2, 3/4 of its length): what the labels would be if the returns had nothing to do with
                     the scene at that instant. lift = precision - shifted precision
  range chance       share of the range axis (0.3-4.1 m) labelled obstacle / floor / nothing (a return at a random range)
  recall (nearest)   the nearest obstacle inside the cone within 3 m has a return within the tolerance
  recall (all)       share of the obstacle range intervals within 3 m with a return
  frame alarms       an alarm = any return nearer than D (1.0 / 1.5 / 2.0 m); positive frame = an obstacle nearer than
                     D (the floor does not count): true / false positive frames, false negatives, precision, recall
  Doppler            (2D configurations) share of the returns of each label in the zero-velocity bin
95 % block-bootstrap intervals (5 s blocks) for the main cone / tolerance."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import common as C
from . import geometry as G
from . import truth as TR

BIN = C.BIN_M                         # 4 cm: c / 2B with B = 3.75 GHz
NB = 128
CONES = (28, 45, 60)
MAIN_CONE, MAIN_TOL = 45, 2
TOLS = (1, 2, 3)
INC_STEEP_DEG = 60.0
R_REC = 3.0
ALARM_D = (1.0, 1.5, 2.0)
CELL_DEG = 2.0                        # direction cells for the first surface
RAY_DEG = 1.0
LAB = ("nothing", "floor_grazing", "floor_steep", "obstacle")
N_BOOT = 200
BLOCK_S = 5.0


def _bins(r):
    return np.clip(np.rint(np.asarray(r, float) / BIN).astype(int), 0, NB - 1)


def _rays(cone):
    a = np.radians(np.arange(-cone, cone + 1e-9, RAY_DEG))
    A, E = np.meshgrid(a, a)
    return np.stack([np.cos(E) * np.sin(A), -np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)


def _cells(cone):
    na = int(round(2 * cone / CELL_DEG))
    c = np.radians(-cone + CELL_DEG * (np.arange(na) + 0.5))
    A, E = np.meshgrid(c, c)
    return na, np.stack([np.cos(E) * np.sin(A), -np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)


RAYS = {c: _rays(c) for c in CONES}
CELLS = {c: _cells(c) for c in CONES}


def frame_profile(r, az, el, is_obs, n_c, h_cam):
    """r/az/el (radar frame) of the map points at this instant, is_obs (bool), floor plane (upward normal n_c in
    radar axes, radar height h_cam). The radar cannot see behind the first surface, so each direction (2 deg cell)
    keeps only its first surface: the nearest map point, or the floor plane if it is nearer. Returns per cone:
    obstacle bins, steep / grazing floor bins (bool, NB), the share of the cone's directions with a known first
    surface (map point or floor within 4.1 m), the nearest obstacle and floor ranges."""
    out = {}
    okr = (r >= G.R_MIN) & (r <= G.R_MAX + 0.3)
    has_plane = np.isfinite(h_cam) and h_cam > 0
    for cone in CONES:
        na, Uc = CELLS[cone]
        inb = okr & (np.abs(az) <= cone) & (np.abs(el) <= cone)
        ia = np.clip(np.floor((az[inb] + cone) / CELL_DEG).astype(int), 0, na - 1)
        ie = np.clip(np.floor((el[inb] + cone) / CELL_DEG).astype(int), 0, na - 1)
        cid = ie * na + ia
        first = np.full(na * na, np.inf)
        np.minimum.at(first, cid, r[inb])
        first_obs = np.full(na * na, np.inf)
        oi = is_obs[inb]
        np.minimum.at(first_obs, cid[oi], r[inb][oi])
        if has_plane:
            dc = -(Uc @ n_c)
            t_pl = np.where(dc > 1e-6, h_cam / np.maximum(dc, 1e-6), np.inf)
            steep_c = dc >= np.cos(np.radians(INC_STEEP_DEG))
        else:
            t_pl, steep_c = np.full(na * na, np.inf), np.zeros(na * na, bool)
        surf = np.minimum(first, t_pl)
        known = surf <= G.R_MAX + 0.3
        obs_c = known & np.isfinite(first_obs) & (first_obs <= surf + 1e-9)
        flo_c = known & ~obs_c
        ob, fs, fg = np.zeros(NB, bool), np.zeros(NB, bool), np.zeros(NB, bool)
        ob[_bins(surf[obs_c])] = True
        fs[_bins(surf[flo_c & steep_c])] = True
        fg[_bins(surf[flo_c & ~steep_c])] = True
        near_obs = float(surf[obs_c].min()) if obs_c.any() else np.nan
        near_floor = np.nan
        if has_plane:                                       # exact nearest floor point (1 deg rays, as the truth)
            down = -(RAYS[cone] @ n_c)
            if (down > 1e-6).any():
                near_floor = float(h_cam / down[down > 1e-6].max())
        cover = float(((first <= G.R_MAX + 0.3) | (t_pl <= G.R_MAX)).mean())
        out[cone] = (ob, fs, fg, cover, near_obs, near_floor)
    return out


class _Acc:
    def __init__(self, n):
        self.n = n
        self.valid = np.zeros(n, bool)
        self.d = {c: dict(obs=np.zeros((n, NB), bool), fs=np.zeros((n, NB), bool), fg=np.zeros((n, NB), bool),
                          cover=np.full(n, np.nan), near_obs=np.full(n, np.nan), near_floor=np.full(n, np.nan))
                  for c in CONES}

    def put(self, f, prof):
        self.valid[f] = True
        for c, (ob, fs, fg, cv, no, nf) in prof.items():
            D = self.d[c]
            D["obs"][f], D["fs"][f], D["fg"][f] = ob, fs, fg
            D["cover"][f], D["near_obs"][f], D["near_floor"][f] = cv, no, nf

    def save(self, path, rec, t):
        arrs = dict(valid=self.valid, t=t)
        for c, D in self.d.items():
            for k, v in D.items():
                arrs[f"c{c}_{k}"] = np.packbits(v, axis=1) if v.dtype == bool and v.ndim == 2 else v
        np.savez_compressed(path, **arrs)


def load_profile(run, rec_key):
    p = C.RESULTS / run / "profiles" / (rec_key.replace("/", "__") + ".npz")
    if not p.exists():
        return None
    z = np.load(p)
    out = dict(valid=z["valid"], t=z["t"])
    for c in CONES:
        out[c] = {k: (np.unpackbits(z[f"c{c}_{k}"], axis=1, count=NB).astype(bool) if k in ("obs", "fs", "fg")
                      else z[f"c{c}_{k}"]) for k in ("obs", "fs", "fg", "cover", "near_obs", "near_floor")}
    return out


# ------------------------------------------------------------------------------------------------ profiles
def _moving_tags(tags, take, t0, t1):
    sel = TR._tag_points(tags, take, t0, t1)
    if sel is None:
        return None, None
    ob, fl = sel
    mov, still = [], []
    for i_, g in ob.groupby("id"):
        if C.TAG_KIND.get(int(i_)) == "person" or g[["tx", "ty", "tz"]].std().max() > 0.05:
            mov.append(i_)
        else:
            still.append(np.median(g[["tx", "ty", "tz"]].to_numpy(), 0))
    return (ob[ob.id.isin(mov)] if mov else None), (np.array(still).reshape(-1, 3) if still else None)


def profiles_static(take, tags, trc, outdir):
    for rec in C.recordings(take):
        t = C.radar_times(rec, C.default_max_frames())
        if not len(t):
            continue
        up = TR._gravity_up(take, np.median(t))
        up = up[0] if up is not None else np.array([0.0, -1.0, 0.0])
        moving, still = _moving_tags(tags, take, t[0], t[-1])
        sel = TR._tag_points(tags, take, t[0], t[-1])
        hf = np.nan
        if sel is not None and len(sel[1]):
            hf = float(np.median(sel[1][["tx", "ty", "tz"]].to_numpy() @ up))
        sd = TR.static_depth_points(take, rec.part)
        P = sd if sd is not None else np.zeros((0, 3))
        h = P @ up
        if not np.isfinite(hf) and len(P):
            hf = G.floor_height(h)
        pl = TR.floor_plane(P, up, h, hf) if len(P) and np.isfinite(hf) else None
        if pl is None:
            pl = (up, -hf if np.isfinite(hf) else np.nan)
        n_c, d0 = pl
        hh = P @ n_c + d0
        is_obs = hh > TR.H_OBS_MIN
        if still is not None:
            P = np.r_[P, still]
            is_obs = np.r_[is_obs, np.ones(len(still), bool)]
        Pr = G.to_radar(P, trc)
        r, az, el = G.polar(Pr)
        h_cam = float(d0)
        base = frame_profile(r, az, el, is_obs, n_c, h_cam)
        acc = _Acc(len(t))
        for f, tt in enumerate(t):
            prof = base
            if moving is not None:
                q = moving[np.abs(moving.t_host - tt) < 0.1]
                if len(q):
                    X = G.to_radar(q.groupby("id")[["tx", "ty", "tz"]].median().to_numpy(), trc)
                    r2, a2, e2 = G.polar(X)
                    prof = frame_profile(np.r_[r, r2], np.r_[az, a2], np.r_[el, e2],
                                         np.r_[is_obs, np.ones(len(r2), bool)], n_c, h_cam)
            acc.put(f, prof)
        acc.save(outdir / (rec.key.replace("/", "__") + ".npz"), rec, t)
        C.log(f"  {rec.key}: {len(t)} frames, camera height {h_cam:.2f} m, "
              f"cover +-45 {np.nanmean(acc.d[45]['cover']):.2f}")


def profiles_carried(take, tags, trc, outdir, model="pi3x"):
    from .maps import TakeMaps, interp_poses
    tm = TakeMaps(take, model)
    tm.fit_scale(tags)
    t_kf = tm.t[tm.kf]
    clouds = {}
    for rec in C.recordings(take):
        t = C.radar_times(rec, C.default_max_frames())
        sel_t = TR._tag_points(tags, take, t[0] - 1, t[-1] + 1)
        tob = sel_t[0] if sel_t is not None else None
        acc = _Acc(len(t))
        for f, tt in enumerate(C.bar(t, desc=f"profiles {rec.key}", unit="frame")):
            i = int(tm.kf[int(np.argmin(np.abs(t_kf - tt)))])
            P, tk, hh, s_w, t_w, c2w_w, pl_w = TR.window_cloud(tm, take, tm.owner[i][0], clouds)
            if not (t_w.min() - 0.05 <= tt <= t_w.max() + 0.05):
                continue
            Tw = interp_poses(t_w, c2w_w, np.array([tt]))[0]
            if not np.isfinite(Tw).all():
                continue
            sel = np.abs(tk - tt) <= TR.ARC_WINDOW_S
            Q = (P[sel] - Tw[:3, 3]) @ Tw[:3, :3] * s_w
            r, az, el = G.polar(G.to_radar(Q, trc))
            is_obs = (hh[sel] > TR.H_OBS_MIN) & (hh[sel] < TR.H_OBS_MAX)
            if tob is not None and len(tob):
                q = tob[np.abs(tob.t_host - tt) < 0.1]
                if len(q):
                    r2, a2, e2 = G.polar(G.to_radar(q.groupby("id")[["tx", "ty", "tz"]].median().to_numpy(), trc))
                    r, az, el = np.r_[r, r2], np.r_[az, a2], np.r_[el, e2]
                    is_obs = np.r_[is_obs, np.ones(len(r2), bool)]
            h_cam = float((Tw[:3, 3] * s_w) @ pl_w[0] + pl_w[1])
            acc.put(f, frame_profile(r, az, el, is_obs, Tw[:3, :3].T @ pl_w[0], h_cam))
        acc.save(outdir / (rec.key.replace("/", "__") + ".npz"), rec, t)
        C.log(f"  {rec.key}: {acc.valid.mean():.3f} of {len(t)} frames mapped, "
              f"cover +-45 {np.nanmean(acc.d[45]['cover']):.2f}")


def profiles(takes=None, model="pi3x"):
    tags = C.load_tags(required=False)
    trc = TR.t_rc()
    outdir = C.out_dir("profiles")
    for take in C.available_takes(takes):
        C.log(f"profiles {take}")
        if take in C.STATIC:
            profiles_static(take, tags, trc, outdir)
        else:
            profiles_carried(take, tags, trc, outdir, model)
    (outdir / "settings.json").write_text(json.dumps(dict(
        cones=CONES, bin_m=BIN, inc_steep_deg=INC_STEEP_DEG, obstacle_above_floor_m=TR.H_OBS_MIN,
        window_s=TR.ARC_WINDOW_S, model=model), indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ labelling
def _dilate(M, k):
    if k <= 0:
        return M
    out = M.copy()
    for s in range(1, k + 1):
        out[:, s:] |= M[:, :-s]
        out[:, :-s] |= M[:, s:]
    return out


def _label(prof, cone, k, f, b, shift=0):
    D = prof[cone]
    n = len(prof["valid"])
    ff = (f + shift) % n if shift else f
    ob, fs, fg = (_dilate(D[x], k) for x in ("obs", "fs", "fg"))
    lab = np.where(ob[ff, b], 3, np.where(fs[ff, b], 2, np.where(fg[ff, b], 1, 0)))
    return np.where(prof["valid"][ff], lab, -1)


def frame_counts(prof, d, cone, k, v_zero=None):
    """Per-frame counts for one detection table d (f, r) and one cone / tolerance."""
    n = len(prof["valid"])
    f = d["f"].astype(int)
    b = _bins(d["r"])
    lab = _label(prof, cone, k, f, b)
    out = {"valid": prof["valid"].copy()}
    out["n_ret"] = np.bincount(f[lab >= 0], minlength=n)[:n]
    for j, name in enumerate(LAB):
        out[f"n_{name}"] = np.bincount(f[lab == j], minlength=n)[:n]
    sh = np.zeros((n, 4))
    shifts = [int(n * q) for q in (0.25, 0.5, 0.75)]
    for s in shifts:
        ls = _label(prof, cone, k, f, b, s)
        ok = (lab >= 0) & (ls >= 0)
        for j in range(4):
            sh[:, j] += np.bincount(f[ok & (ls == j)], minlength=n)[:n] / len(shifts)
    out["n_shift_ret"] = sh.sum(1)
    out["n_shift_obstacle"] = sh[:, 3]
    out["n_shift_nothing"] = sh[:, 0]
    D = prof[cone]
    use = np.zeros(NB, bool)
    use[_bins(G.R_MIN):_bins(G.R_MAX) + 1] = True
    obd, fsd, fgd = (_dilate(D[x], k) for x in ("obs", "fs", "fg"))
    lab_bins = np.where(obd, 3, np.where(fsd, 2, np.where(fgd, 1, 0)))[:, use]
    for j, name in enumerate(LAB):
        out[f"bins_{name}"] = (lab_bins == j).mean(1)
    # recall: the nearest obstacle within R_REC, and every obstacle range interval within R_REC
    det_bins = np.zeros((n, NB), bool)
    det_bins[f, b] = True
    det_d = _dilate(det_bins, k)
    no = D["near_obs"]
    has = prof["valid"] & np.isfinite(no) & (no <= R_REC)
    out["near_has"] = has
    out["near_hit"] = has & det_d[np.arange(n), _bins(np.nan_to_num(no, nan=0))]
    M = D["obs"] & prof["valid"][:, None]
    M[:, _bins(R_REC) + 1:] = False
    Mp = np.pad(M, ((0, 0), (1, 1)))
    si, sb = np.nonzero(Mp[:, 1:-1] & ~Mp[:, :-2])          # run starts (row-major: in order)
    ei, eb = np.nonzero(Mp[:, 1:-1] & ~Mp[:, 2:])           # run ends (same order)
    cs = np.pad(np.cumsum(det_d, 1), ((0, 0), (1, 0)))
    hit_run = (cs[si, eb + 1] - cs[si, sb]) > 0
    nint = np.bincount(si, minlength=n)[:n].astype(float)
    hint = np.bincount(si, weights=hit_run.astype(float), minlength=n)[:n]
    out["int_n"], out["int_hit"] = nint, hint
    # frame alarms
    near_det = np.full(n, np.inf)
    if len(f):
        np.minimum.at(near_det, f, d["r"])
    for Dm in ALARM_D:
        key = f"{Dm:g}"
        out[f"pos_{key}"] = prof["valid"] & np.isfinite(no) & (no < Dm)
        out[f"alarm_{key}"] = prof["valid"] & (near_det < Dm)
    out["cover"] = D["cover"]
    out["has_dop"] = np.full(n, v_zero is not None)
    vz = v_zero if v_zero is not None else np.zeros(len(f), bool)
    for j, name in enumerate(LAB):
        out[f"z_{name}"] = np.bincount(f[(lab == j) & vz], minlength=n)[:n]
    return out


def _agg(c, idx=None):
    g = (lambda k: c[k][idx]) if idx is not None else (lambda k: c[k])
    v = g("valid")
    nret = g("n_ret")[v].sum()
    m = dict(frames=int(v.sum()), returns=int(nret), returns_per_frame=nret / max(v.sum(), 1),
             cover=float(np.nanmean(g("cover")[v])) if v.any() else np.nan)
    for name in LAB:
        m[f"share_{name}"] = g(f"n_{name}")[v].sum() / nret if nret else np.nan
        m[f"range_chance_{name}"] = float(g(f"bins_{name}")[v].mean()) if v.any() else np.nan
    ns = g("n_shift_ret")[v].sum()
    m["shift_obstacle"] = g("n_shift_obstacle")[v].sum() / ns if ns else np.nan
    m["shift_nothing"] = g("n_shift_nothing")[v].sum() / ns if ns else np.nan
    m["lift_obstacle"] = m["share_obstacle"] - m["shift_obstacle"]
    m["lift_nothing"] = m["share_nothing"] - m["shift_nothing"]
    m["fp_per_frame"] = g("n_nothing")[v].sum() / max(v.sum(), 1)
    nh = g("near_has")
    m["near_frames"] = int(nh.sum())
    m["recall_nearest"] = g("near_hit").sum() / nh.sum() if nh.sum() else np.nan
    m["recall_all"] = g("int_hit").sum() / g("int_n").sum() if g("int_n").sum() else np.nan
    for Dm in ALARM_D:
        k = f"{Dm:g}"
        pos, al = g(f"pos_{k}")[v], g(f"alarm_{k}")[v]
        tp, fp, fn, tn = (pos & al).sum(), (~pos & al).sum(), (pos & ~al).sum(), (~pos & ~al).sum()
        m.update({f"alarm{k}_pos_frames": int(pos.sum()), f"alarm{k}_tp": int(tp), f"alarm{k}_fp": int(fp),
                  f"alarm{k}_fn": int(fn), f"alarm{k}_tn": int(tn),
                  f"alarm{k}_precision": tp / (tp + fp) if tp + fp else np.nan,
                  f"alarm{k}_recall": tp / (tp + fn) if tp + fn else np.nan,
                  f"alarm{k}_fp_rate": fp / (fp + tn) if fp + tn else np.nan})
    vd = v & g("has_dop")
    for name in LAB:                                       # 2D configurations only
        nn = g(f"n_{name}")[vd].sum()
        m[f"zero_doppler_{name}"] = g(f"z_{name}")[vd].sum() / nn if nn else np.nan
    return m


BOOT_KEYS = ("share_obstacle", "share_nothing", "lift_obstacle", "recall_nearest", "fp_per_frame")


def _summ(c, t, rng, boot):
    m = _agg(c)
    if boot:
        blk = ((t - t[0]) // BLOCK_S).astype(int) if len(t) else np.zeros(0, int)
        if "rec_id" in c:
            blk = blk + c["rec_id"] * 100000
        ub = np.unique(blk)
        if len(ub) >= 4:
            mem = {u: np.flatnonzero(blk == u) for u in ub}
            vals = {k: [] for k in BOOT_KEYS}
            for _ in range(N_BOOT):
                idx = np.concatenate([mem[u] for u in rng.choice(ub, len(ub))])
                mb = _agg(c, idx)
                for k in BOOT_KEYS:
                    vals[k].append(mb[k])
            for k in BOOT_KEYS:
                a = np.asarray(vals[k], float)
                m[f"{k}_lo"], m[f"{k}_hi"] = float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))
    return m


def _cat(cs):
    out = {}
    for i, c in enumerate(cs):
        for k, v in c.items():
            out.setdefault(k, []).append(v)
        out.setdefault("rec_id", []).append(np.full(len(c["valid"]), i))
    return {k: np.concatenate(v) for k, v in out.items()}


def detection_sets(params_run):
    sets = {"raw6": ("thr", {"k_db": 6.0}, "raw"), "raw12": ("thr", {"k_db": 12.0}, "raw"),
            "raw18": ("thr", {"k_db": 18.0}, "raw"),
            "moving12": ("thr", {"k_db": 12.0, "bg": "mean"}, "still only")}
    for fam in ("ca_cfar", "os_cfar", "rd_cfar", "cfar_dbscan", "grid", "grid_doppler"):
        sets[f"{fam}"] = (fam, {}, "default")
    p = C.RESULTS / params_run / "tables" / "opt_best_params_pooled_arc.json"
    if p.exists():
        for fam, prm in json.loads(p.read_text(encoding="utf-8")).items():
            sets[f"{fam}_tuned"] = (fam, prm, "tuned (v4)")
    return sets


def _v_zero(F, d):
    if F is None or F.RD is None or not len(d["f"]):
        return None
    k0 = int(np.argmin(np.abs(F.v))) if F.v is not None else F.RD.shape[1] // 2
    return np.argmax(F.RD[d["f"], :, d["b"]], axis=1) == k0 if "b" in d else None


def label(prof_run, params_run="analysis-v4", takes=None, sets=None, seed=0):
    import pandas as pd
    from . import pipeline as PL
    rng = np.random.default_rng(seed)
    S = detection_sets(params_run)
    if sets:
        S = {k: v for k, v in S.items() if k in sets}
    per = {}                                   # (set, cone, tol) -> list of (rec, counts, t)
    frames_rows, ret_rows = [], []
    recs = [r for take in C.available_takes(takes) for r in C.recordings(take)]
    pb = C.bar(total=len(recs) * len(S), desc="label", unit="run")
    for rec in recs:
        prof = load_profile(prof_run, rec.key)
        if prof is None:
            C.log(f"  {rec.key}: no profile, skipped")
            pb.update(len(S))
            continue
        for sname, (fam, prm, kind) in S.items():
            pb.update()
            if kind == "still only" and rec.take not in C.STATIC:
                continue
            if fam in PL.TWO_D_ONLY and not rec.is2d:
                continue
            try:
                d, ms, F = PL.detect(rec, fam, prm, C.default_max_frames())
            except Exception as e:
                C.log(f"  {rec.key} {sname}: FAILED {type(e).__name__}: {e}")
                continue
            if d is None:
                continue
            n = len(prof["valid"])
            keep = d["f"] < n
            d = {k: v[keep] for k, v in d.items()}
            vz = _v_zero(F, d)
            for cone in CONES:
                for k in TOLS:
                    c = frame_counts(prof, d, cone, k, vz)
                    per.setdefault((sname, cone, k), []).append((rec, c, prof["t"]))
                    if cone == MAIN_CONE and k == MAIN_TOL:
                        v = c["valid"]
                        frames_rows.append(pd.DataFrame(dict(
                            set=sname, rec=rec.key, take=rec.take, config=rec.config, f=np.arange(n)[v],
                            t=prof["t"][v], n_ret=c["n_ret"][v], **{f"n_{x}": c[f"n_{x}"][v] for x in LAB},
                            near_obs=prof[cone]["near_obs"][v], near_floor=prof[cone]["near_floor"][v],
                            cover=prof[cone]["cover"][v])))
            if sname == "raw12":
                b = _bins(d["r"])
                row = dict(rec=rec.key, take=rec.take, config=rec.config, f=d["f"], t=prof["t"][d["f"]], r=d["r"],
                           snr_db=d["snr_db"], az=d["az"], el=d["el"])
                for cone in CONES:
                    row[f"label_{cone}"] = np.array(("unmapped",) + LAB)[_label(prof, cone, MAIN_TOL, d["f"], b) + 1]
                if vz is not None:
                    row["zero_doppler"] = vz
                ret_rows.append(pd.DataFrame(row))
    pb.close()
    rows = []
    for (sname, cone, k), items in C.bar(list(per.items()), desc="summary", unit="group"):
        fam, prm, kind = S[sname]
        boot = cone == MAIN_CONE and k == MAIN_TOL
        groups = []
        for take in sorted({r.take for r, _, _ in items}):
            it = [x for x in items if x[0].take == take]
            groups.append((take, "all", it))
            groups += [(take, r.key, [(r, c, t)]) for r, c, t in it]
        for grp, sel in (("carried", C.CARRIED), ("still", C.STATIC)):
            it = [x for x in items if x[0].take in sel]
            if it:
                groups.append((grp, "all", it))
        for take, rk, it in groups:
            c = _cat([x[1] for x in it]) if len(it) > 1 else dict(it[0][1], rec_id=np.zeros(len(it[0][2]), int))
            t = np.concatenate([x[2] for x in it])
            rows.append(dict(set=sname, family=fam, kind=kind, cone=cone, tol_bins=k, tol_m=k * BIN, take=take,
                             rec=rk, config=it[0][0].config if rk != "all" else "all") | _summ(c, t, rng, boot))
    D = pd.DataFrame(rows)
    C.save_table(D, "labels_summary")
    if frames_rows:
        C.save_table(pd.concat(frames_rows, ignore_index=True), "labels_frames")
    if ret_rows:
        C.save_table(pd.concat(ret_rows, ignore_index=True), "labels_returns_raw12")
    show = D[(D.cone == MAIN_CONE) & (D.tol_bins == MAIN_TOL) & (D.rec == "all")
             & D["take"].isin(["carried", "still"])]
    C.log("\n" + show[["set", "take", "returns_per_frame", "share_obstacle", "shift_obstacle", "share_floor_steep",
                       "share_nothing", "recall_nearest"]].round(3).to_string(index=False))
    return D


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m analysis.labels", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["profiles", "label"])
    ap.add_argument("--takes", nargs="*")
    ap.add_argument("--model", default="pi3x")
    ap.add_argument("--profiles", default=None, help="label: the run with the profiles (default: this run)")
    ap.add_argument("--params", default="analysis-v4", help="label: the run with opt_best_params_pooled_arc.json")
    ap.add_argument("--sets", nargs="*", help="label: only these detection sets")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.what == "profiles":
        profiles(a.takes, a.model)
    else:
        label(a.profiles or C.RUN, a.params, a.takes, a.sets)
    C.manifest(f"labels-{a.what}", vars(a), time.time() - t0)


if __name__ == "__main__":
    main()
