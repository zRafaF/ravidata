"""How much of the radar's field of view the local map covers (analysis-v5 coverage, Pi3X). Exports (text-free):
per carried walk, two direction maps (+-60 deg, 5 deg cells; azimuth across, elevation up) with the share of radar
frames in which the map has a point in that direction: from the nearest keyframe only, and from the keyframes within
+-4 s (what the truth uses). JSON: the mean coverage against the half-width of the time window (0, 1, 2, 4 s), inside /
outside the camera view, with / without the floor plane (analysis-v5 table coverage_pi3x)."""
from __future__ import annotations

import numpy as np

from .. import common as C, geometry as G, truth as TR
from ..maps import TakeMaps, interp_poses
from . import common as P

FOV, CELL, STRIDE = 60.0, 5.0, 10
PX = 10


def maps(take):
    tm = TakeMaps(take, "pi3x"); tm.fit_scale(C.load_tags())
    na = int(2 * FOV / CELL)
    acc = {0: np.zeros(na * na), 4: np.zeros(na * na)}
    n = 0
    clouds = {}
    t_kf = tm.t[tm.kf]
    for rec in C.recordings(take):
        t = C.radar_times(rec)
        for f in range(0, len(t), STRIDE):
            tt = float(t[f])
            i = int(tm.kf[int(np.argmin(np.abs(t_kf - tt)))])
            Pw, tk, hh, s_w, t_w, c2w_w, pl_w = TR.window_cloud(tm, take, tm.owner[i][0], clouds)
            if not (t_w.min() - 0.05 <= tt <= t_w.max() + 0.05):
                continue
            Tw = interp_poses(t_w, c2w_w, np.array([tt]))[0]
            if not np.isfinite(Tw).all():
                continue
            d = np.abs(tk - tt)
            sel = d <= TR.ARC_WINDOW_S
            Q = (Pw[sel] - Tw[:3, 3]) @ Tw[:3, :3] * s_w
            r, az, el = G.polar(G.to_radar(Q, TR.t_rc()))
            ds = d[sel]
            inb = (np.abs(az) <= FOV) & (np.abs(el) <= FOV) & (r >= G.R_MIN)
            cid = (np.clip(np.floor((el + FOV) / CELL).astype(int), 0, na - 1) * na
                   + np.clip(np.floor((az + FOV) / CELL).astype(int), 0, na - 1))
            for D in acc:
                m = inb & (ds <= max(D, ds.min() + 1e-6))
                c = np.zeros(na * na, bool); c[cid[m]] = True
                acc[D] += c
            n += 1
    return {D: (a / max(n, 1)).reshape(na, na) for D, a in acc.items()}, n


def raster(share):
    import matplotlib
    cm = matplotlib.colormaps["Greys"]           # restrained palette (tcc1 figures.md F16)
    img = cm(0.05 + 0.7 * np.clip(share, 0, 1))[:, :, :3][::-1]    # max mid-dark grey: the black boxes stay visible
    return (np.repeat(np.repeat(img, PX, 0), PX, 1) * 255).astype(np.uint8)


def run(name="fcb"):
    Cv = P.table(P.V5, "checks", "coverage_pi3x")
    out = dict(fov=FOV, cell=CELL, cone=P.CONE, hfov=G.HFOV_HALF_DEG, takes={})
    for take in C.CARRIED:
        m, n = maps(take)
        for D, s in m.items():
            P.save_png(f"{name}_{take}_{D}s", raster(s))
        g = Cv[Cv["take"] == take]
        curves = {k: [[D, float(g[f"{k}_{D:g}s"].mean())] for D in (0, 1, 2, 4)]
                  for k in ("cov", "cov_in", "cov_out", "covg", "covg_out")}
        out["takes"][take] = dict(frames_maps=n, frames=int(len(g)), curves=curves,
                                  mean_share={str(D): float(s.mean()) for D, s in m.items()},
                                  near_outside_cam=float(1 - g.near_in_cam.dropna().astype(float).mean()),
                                  near_age_median_s=float(g.near_dt.abs().median()))
        print(take, n, {D: round(float(s.mean()), 3) for D, s in m.items()}, curves["cov"])
    P.save_json(f"{name}_dados", out)


if __name__ == "__main__":
    run()
