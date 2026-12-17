"""Flatness of the floor in the reconstructed maps: a check for 'hallucinated' relief on flat ground.

Monocular depth foundation models are known to predict relief on flat, textured surfaces (the '3D Mirage',
Nguyen et al. 2025). The floor of the carried takes is a large surface that is flat at the radar's scale, so its
spread around a plane bounds the relief the map invents there. For every map window (Pi3X, metric through the
tags) the points within 0.15 m of the window's floor plane and within 3 m (horizontally) of the camera path are
taken; each 1 m x 1 m tile with enough points gets its own least-squares plane (slopes and gentle undulation of the
ground are removed), and the residuals are pooled per take. Real low objects on the floor (thresholds, cables,
kerbs) also count as residual, so the numbers are an upper bound on the invented relief.

Output: results/<run>/flatness.json
"""

from __future__ import annotations

import numpy as np

from . import common as C

BAND = 0.15        # m around the window's floor plane
NEAR = 3.0         # m from the camera path, horizontally
TILE = 1.0         # m
MIN_PTS = 200


def _take(take, model="pi3x"):
    from scipy.spatial import cKDTree
    from .maps import TakeMaps
    from . import truth as T
    tm = TakeMaps(take, model)
    res_tile, res_glob = [], []
    for k in C.bar(range(len(tm.wfiles)), desc=f"flatness {take}", unit="win"):
        P, tk, hh, s_w, t_w, c2w, pl = T.window_cloud(tm, take, k)
        n = pl[0]
        Pm = P * s_w
        cam = c2w[:, :3, 3] * s_w
        proj = lambda X: X - np.outer(X @ n, n)
        cand = np.abs(hh) < BAND
        if cand.sum() < MIN_PTS:
            continue
        d, _ = cKDTree(proj(cam)).query(proj(Pm[cand]))
        sel = np.flatnonzero(cand)[d <= NEAR]
        if len(sel) < MIN_PTS:
            continue
        res_glob.append(hh[sel])
        a = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        X = Pm[sel]
        u, v = X @ a, X @ b
        key = np.floor(u / TILE).astype(np.int64) * 100000 + np.floor(v / TILE).astype(np.int64)
        z = hh[sel]
        for kk in np.unique(key):
            m = key == kk
            if m.sum() < MIN_PTS:
                continue
            A = np.c_[u[m], v[m], np.ones(m.sum())]
            coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
            res_tile.append(z[m] - A @ coef)
    def stats(r):
        r = np.abs(np.concatenate(r))
        return dict(points=int(len(r)), median_cm=float(np.median(r) * 100), p90_cm=float(np.percentile(r, 90) * 100),
                    rms_cm=float(np.sqrt(np.mean(r ** 2)) * 100), frac_gt_4cm=float((r > 0.04).mean()),
                    frac_gt_8cm=float((r > 0.08).mean()), frac_gt_12cm=float((r > 0.12).mean()))
    return dict(tiles=stats(res_tile), window_plane=stats(res_glob), n_tiles=len(res_tile))


def run(model="pi3x", takes=None):
    """takes: subset of C.CARRIED to (re)compute; the others are kept from an existing flatness.json."""
    out = C.load_json("flatness", None) or {}
    for t in (takes or C.CARRIED):
        out[t] = _take(t, model)
    out["_params"] = dict(band_m=BAND, near_m=NEAR, tile_m=TILE, min_pts=MIN_PTS, model=model)
    C.save_json(out, "flatness")
    C.log(str(out))
    return out
