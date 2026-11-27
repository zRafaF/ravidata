"""How a radar return is labelled (analysis-v6), on one frame of a carried walk. Exports (text-free): the camera
keyframe and the radar's beam (+-45 deg, 2 deg directions) coloured by the first surface the map has in each
direction (obstacle: blue by range; floor: grey by range; unmapped: white); JSON: the frame's range profile (dB over
the median), its returns (>= 12 dB, labelled with the map of this instant and with the map of another instant of the
same recording), and the range bins where the map has an obstacle / the floor (steep, grazing) at both instants.
The frame: outdoor walk, first recording, frame 2753 (82 s): walking up to an obstacle; pick() lists alternatives.
usage: python -m analysis.paper.fig_rotulagem [take]"""
from __future__ import annotations

import sys

import numpy as np

from .. import common as C, geometry as G, labels as LB, radar as R, truth as TR
from ..maps import TakeMaps, interp_poses
from . import common as P

CELL = LB.CELL_DEG
PX = 8                    # raster pixels per direction cell


def first_surfaces(tm, take, tt, cone):
    """Per 2 deg direction of the cone: first-surface range, class (0 unmapped, 1 floor, 2 obstacle), steep floor."""
    clouds = {}
    i = int(tm.kf[int(np.argmin(np.abs(tm.t[tm.kf] - tt)))])
    Pw, tk, hh, s_w, t_w, c2w_w, pl_w = TR.window_cloud(tm, take, tm.owner[i][0], clouds)
    Tw = interp_poses(t_w, c2w_w, np.array([tt]))[0]
    sel = np.abs(tk - tt) <= TR.ARC_WINDOW_S
    Q = (Pw[sel] - Tw[:3, 3]) @ Tw[:3, :3] * s_w
    r, az, el = G.polar(G.to_radar(Q, TR.t_rc()))
    is_obs = hh[sel] > TR.H_OBS_MIN
    n_c = Tw[:3, :3].T @ pl_w[0]; h_cam = float((Tw[:3, 3] * s_w) @ pl_w[0] + pl_w[1])
    na, Uc = LB.CELLS[cone]
    okr = (r >= G.R_MIN) & (r <= G.R_MAX + 0.3)
    inb = okr & (np.abs(az) <= cone) & (np.abs(el) <= cone)
    ia = np.clip(np.floor((az[inb] + cone) / CELL).astype(int), 0, na - 1)
    ie = np.clip(np.floor((el[inb] + cone) / CELL).astype(int), 0, na - 1)
    cid = ie * na + ia
    first = np.full(na * na, np.inf); np.minimum.at(first, cid, r[inb])
    fobs = np.full(na * na, np.inf); oi = is_obs[inb]; np.minimum.at(fobs, cid[oi], r[inb][oi])
    dc = -(Uc @ n_c)
    t_pl = np.where(dc > 1e-6, h_cam / np.maximum(dc, 1e-6), np.inf)
    surf = np.minimum(first, t_pl)
    known = surf <= G.R_MAX + 0.3
    obs = known & np.isfinite(fobs) & (fobs <= surf + 1e-9)
    cls = np.where(obs, 2, np.where(known, 1, 0))
    steep = dc >= np.cos(np.radians(LB.INC_STEEP_DEG))
    return na, surf.reshape(na, na), cls.reshape(na, na), steep.reshape(na, na), i, h_cam


def raster(na, surf, cls):
    import matplotlib
    blue = matplotlib.colormaps["Blues_r"]; grey = matplotlib.colormaps["Oranges_r"]   # floor = orange (thesis palette)
    x = np.clip((surf - 0.3) / (4.1 - 0.3), 0, 1)
    img = np.ones((na, na, 3))
    img[cls == 2] = blue(0.05 + 0.75 * x[cls == 2])[:, :3]
    img[cls == 1] = grey(0.25 + 0.6 * x[cls == 1])[:, :3]
    img = img[::-1]                                     # row 0 = top = +cone elevation
    img = np.repeat(np.repeat(img, PX, 0), PX, 1)
    return (img * 255).astype(np.uint8)


def pick(take, rec_i=None, t0=None, t1=None):
    """A frame whose returns include an obstacle, the floor and nothing, with few obstacle ranges in the beam (so the
    bands stay readable) and a well-mapped beam; the one with the median number of returns among them."""
    Rt = P.table(P.V6, "labels", "labels_returns_raw12")
    Rt = Rt[(Rt["take"] == take)]
    if rec_i is not None:                                    # the stretch of fig_cascata (the same walk, walking)
        rec = C.recordings(take)[rec_i]
        tr = C.radar_times(rec)
        Rt = Rt[(Rt.rec == rec.key) & (Rt.t >= tr[0] + t0) & (Rt.t <= tr[0] + t1)]
    k = f"label_{P.CONE}"
    g = Rt.groupby(["rec", "f"])[k].agg(lambda s: set(s))
    ok = g[g.apply(lambda s: {"obstacle", "nothing"} <= s and bool({"floor_steep", "floor_grazing"} & s))]
    rows = []
    for (rec, f) in ok.index:
        pr = P.profile(rec)
        D = pr[P.CONE]
        rows.append((rec, int(f), float(D["obs"][f].mean()), float(D["cover"][f])))
    import pandas as pd
    c = pd.DataFrame(rows, columns=["rec", "f", "obs_share", "cover"])
    c = c[(c.cover >= c.cover.median()) & (c.f >= 25)].sort_values("obs_share")
    c = c.head(max(10, len(c) // 5)).copy()
    gain = []                         # obstacle returns now minus with the map of the other instant
    for rec, f in zip(c.rec, c.f):
        pr = P.profile(rec); n_ = len(pr["valid"])
        q = Rt[(Rt.rec == rec) & (Rt.f == f)]
        now = P.label_of(pr, [f] * len(q), q.r); oth = P.label_of(pr, [(f + n_ // 2) % n_] * len(q), q.r)
        gain.append(sum(x == "obstacle" for x in now) - sum(x == "obstacle" for x in oth))
    c["gain"] = gain
    c = c.sort_values(["gain", "obs_share"], ascending=[False, True])
    r = c.iloc[0]
    return r.rec, int(r.f)


def intervals(mask, tol_bins):
    """Range intervals [lo, hi] (m) of a bin mask dilated by tol_bins (as the labels use it)."""
    m = np.zeros(len(mask) + 2 * tol_bins, bool)
    for s_ in range(-tol_bins, tol_bins + 1):
        m[tol_bins + s_: tol_bins + s_ + len(mask)] |= mask
    m = m[tol_bins: tol_bins + len(mask)]
    x = np.r_[False, m, False].astype(int)
    st = np.flatnonzero(np.diff(x) == 1); en = np.flatnonzero(np.diff(x) == -1) - 1
    return [[float(a * C.BIN_M - C.BIN_M / 2), float(b * C.BIN_M + C.BIN_M / 2)] for a, b in zip(st, en)]


def run(take="outdoor_course", rec_i=0, frame=2753, name="frl", t0=5.0, t1=1e9):
    import cv2
    if frame is not None:        # chosen by hand among pick()'s kind of frames: walking up to an obstacle,
        rec_key, f = C.recordings(take)[rec_i].key, int(frame)   # sparse map, a false positive at 0.4 m
    else:
        rec_key, f = pick(take, rec_i, t0, t1)
    rec = next(r for r in C.recordings(take) if r.key == rec_key)
    rd = C.load_radar(rec)
    tt = float(rd.t[f])
    pr = P.profile(rec.key)
    n = len(pr["valid"]); fs = (f + n // 2) % n                    # the 'other instant' (shift of half a recording)
    tm = TakeMaps(take, "pi3x"); tm.fit_scale(C.load_tags())
    na, surf, cls, steep, kf, h_cam = first_surfaces(tm, take, tt, P.CONE)
    P.save_png(f"{name}_dir", raster(na, surf, cls))
    im = cv2.cvtColor(cv2.imread(str(C.DATA / "derived" / "maps-v1" / "frames" / take / "rgb" / f"{kf:06d}.jpg")),
                      cv2.COLOR_BGR2RGB)
    b = int(0.03 * im.shape[0]); P.save_png(f"{name}_camera", im[b:-b, b:-b])
    # the frame's range profile and its returns (the analysis-v6 raw 12 dB set)
    x = rd.cube[f].astype(np.complex128); rng = rd.range_m - R.range_bias()
    Pw = (np.abs(x) ** 2).mean((0, 1)); use = (rng >= G.R_MIN) & (rng <= G.R_MAX)
    L = 10 * np.log10(Pw + 1e-30); L = L - np.median(L[use])
    Rt = P.table(P.V6, "labels", "labels_returns_raw12")
    q = Rt[(Rt.rec == rec.key) & (Rt.f == f)]
    rets = [dict(r=float(a), snr=float(s), now=l1, other=l2) for a, s, l1, l2 in
            zip(q.r, q.snr_db, P.label_of(pr, [f] * len(q), q.r), P.label_of(pr, [fs] * len(q), q.r))]
    D = pr[P.CONE]
    bins = lambda m: [float(b_ * C.BIN_M) for b_ in np.flatnonzero(m)]
    inst = lambda g: dict(obs=intervals(D["obs"][g], P.TOL),
                          fs=intervals(D["fs"][g] & ~D["obs"][g], P.TOL), fg=intervals(D["fg"][g], P.TOL),
                          near_obs=float(D["near_obs"][g]), near_floor=float(D["near_floor"][g]), cover=float(D["cover"][g]))
    P.save_json(f"{name}_dados", dict(
        rec=rec.key, f=f, t_rel=tt - rd.t[0], f_other=int(fs), t_other_rel=float(pr["t"][fs] - rd.t[0]),
        cone=P.CONE, cell_deg=CELL, hfov=G.HFOV_HALF_DEG, tol_m=P.TOL * C.BIN_M, h_cam=h_cam,
        range_colour=[0.3, 4.1], profile=np.c_[rng[use], L[use]], returns=rets, now=inst(f), other=inst(fs),
        dir_share=dict(obstacle=float((cls == 2).mean()), floor=float((cls == 1).mean()), unmapped=float((cls == 0).mean()))))
    print(rec.key, "f", f, "t", round(tt - rd.t[0], 1), "other", fs, [(round(r_["r"], 2), r_["now"], r_["other"]) for r_ in rets])


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0] if a else "outdoor_course")
