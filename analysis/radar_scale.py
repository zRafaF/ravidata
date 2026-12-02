"""analysis-v7: the radar as a ruler for the camera's 3D map.

Final version (v3, run on the indoor walk with Pi3X, VGGT, MapAnything and DA3): estimators R0, R1 and P1 below,
parameters unchanged from v2 (fixed before v2 ran). Dropped after v2: the Doppler speedometer D and the fusions built on
it (the spectrum's edge is dominated by leakage of the strong zero-Doppler echo in 0.25 m/s bins and gave about twice
the map's walking speed; it decided no indoor window), the consensus R1&D and the fine corrector R1|net (it pushed the
worst outdoor window further in the network's own wrong direction); the outdoor walk (open space: few planar surfaces
face the radar, and P1 did not improve on the network there). The report also gives the still-radar Bland-Altman
agreement with the tags and a before / after figure of one window (render_ajuste_janela<k>.png / .pdf).

A feed-forward reconstruction gives each map window a shape but only an approximate size (Pi3X: roughly metres;
VGGT: arbitrary units). The radar measures distance (still radar vs AprilTags: 3.6 cm) and radial speed, but not
direction. Here the radar alone chooses the size of each window; the AprilTags are used only to judge the result.

Estimators (all from the same pass over the data; nothing is tuned here: the parameters below are fixed a priori and
any change should be judged on the outdoor walk only, the indoor walk being the test set):

  R0  vote, strongest peak.     The strongest radar peak of each frame (>= THR_DB over the frame median, the largest
                                within +-3 cells, seen again within +-2 cells in the previous or next frame, 0.5-4.0 m)
                                votes for every scale s = r / e, e being an expected range of the map: the nearest
                                point of each surface in the +-45 deg beam (local minima of the first-surface range
                                image, beam-edge minima left out). Hough transform on log s; the most voted wins.
  R1  vote, consistent tracks.  Only valid data vote: the TOP strongest peaks are linked over frames into tracks
                                (range change <= LINK_M per frame); a track supports a scale only if, in at least
                                TRACK_AGREE of its frames, the map has a surface at r / s (a wrong match drifts as
                                the person walks, a real one stays); frames where the map covers less than COVER_MIN
                                of the beam do not count; one vote per track, weighted by its length.
  P1  vote on large planes.     As R1, but the expected ranges are the perpendicular feet of the window's large planar
                                surfaces (sequential RANSAC on the map: walls, doors, cabinets), when the foot falls in
                                the beam and on the plane itself: a flat surface facing the radar is the strongest,
                                specular echo, from its perpendicular foot. The floor's foot lies straight down, out of
                                the tilted beam, so the floor does not vote here.
  D   Doppler (speedometer).    Correspondence-free: in the 2D configurations the fastest approaching static echo
                                gives the walking speed (m/s) times cos of the angle to the surface most aligned with
                                the motion; the map gives the camera speed (units/s) and that cosine (from its own
                                geometry), so s = v_radar / (v_map * cos). Median over the window's frames. Pure
                                rotation about the radar adds no radial speed, so the hand's turning does not bias it.
  D>R1  R1 restricted to +-15 % around D: the speed picks the right surface, the range gives the precision.
  D>P1  P1 restricted to +-15 % around D.
  R1&D  consensus: R1 and D both decided and within 5 % of each other (geometric mean), else undecided.
  R1|net (Pi3X only) R1 restricted to [0.8, 1.25] x the network's own scale: the radar as a fine corrector.

  A vote estimator is "decided" when its best peak beats the best one outside +-5 % by DECIDE_RATIO; D is decided with
  enough frames and a small spread. Undecided windows fall back to the network's own scale (Pi3X) in the "with
  fallback" columns; VGGT has no metric scale to fall back on.

Literature behind the choices: radar ego-velocity from Doppler (Kellner et al. 2013); radar to fix the scale of
monocular / camera reconstructions (MS-VRO, Cheng et al., IEEE T-RO 2024; RadarSim, Chen et al. 2026: scale chosen
by matching the range axis); phase-based sub-Doppler speed (mmPhase 2024, RadarTrack) was considered and left out: at
walking speed the range changes by ~2 cm per frame, many times lambda / 4, so the phase cannot be unwrapped between
frames at our frame rates.

Judge (never used by any estimate): AprilTag sightings in the keyframes (TakeMaps.fit_scale: tag depth by PnP from
the printed size vs map depth). The map depth is the median over the tag's interior (5 x 5 points within +-35 % of
its side), not a single pixel; the tag's side measured inside the map (3 x 3-pixel medians at the four inner corners)
is compared with the printed side only when the tag spans at least MIN_TAG_PX pixels at the map's resolution (small
tags are a few pixels there). Window reference scale = median tag ratio (>= 3 sightings).

    python -m analysis.radar_scale [--models pi3x vggt] [--takes ...] [--windows ...] [--stride 1] [--report-only]

Outputs: results/analysis-v7/radar_scale[/<name>]/ (RADAR_SCALE.md, windows.csv, sightings.csv, figures, cache/)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import common as C
from . import geometry as G

OUT = C.RESULTS / "analysis-v7" / "radar_scale"
# map side
CONE, CELL_DEG, WIN_S, BORDER, MIN_SIZE = 45.0, 2.0, 4.0, 2, 5
# radar peaks
THR_DB, R_LO, R_HI, TOP = 15.0, 0.5, 4.0, 3
# votes
TOL = 0.03
LOG_LO, LOG_HI, DL = np.log(0.05), np.log(5.0), 0.0025
NBIN = int(np.ceil((LOG_HI - LOG_LO) / DL))
DECIDE_RATIO, SEP = 1.25, np.log(1.05)
# tracks
LINK_M, TRACK_MIN, TRACK_AGREE, COVER_MIN = 0.06, 10, 0.8, 0.5
# Doppler
THR_DOP_DB, V_MIN, COS_MIN, D_MIN_FRAMES, D_MAX_SPREAD, DT_SPEED = 12.0, 0.3, 0.5, 60, 0.3, 0.25
# planes
PLANES_MAX, PLANE_TOL, PLANE_MIN = 8, 0.005, 0.03
DOPPLER = False     # v3: the Doppler speedometer is off (see the module docstring)
# judge
MIN_TAG_PX = 24
N_BOOT = 200
SEGMENTS_NOTE = "L1/L2/L3 of the first proof of concept were dropped: the fitted delay was 0.00 s and per-segment / " \
                "near-far scales made the error worse."


def _cells():
    na = int(round(2 * CONE / CELL_DEG))
    c = np.radians(-CONE + CELL_DEG * (np.arange(na) + 0.5))
    A, E = np.meshgrid(c, c)
    return na, np.stack([np.cos(E) * np.sin(A), -np.sin(E), np.cos(E) * np.cos(A)], -1).reshape(-1, 3)


NA, UC = _cells()


# ------------------------------------------------------------------------------------------------------- radar side
def radar_side(take, thr_db=THR_DB, top=TOP):
    """Per recording of the take: frame times, the strong / isolated / persistent peaks (TOP per frame, ranked by
    power) and, in the 2D configurations, the Doppler envelope speed (m/s, fastest approaching static echo)."""
    from scipy.ndimage import binary_dilation, maximum_filter1d
    from .radar import features
    out = []
    recs = C.recordings(take)
    for rec in C.bar(recs, desc=f"  radar {take}", unit="rec", leave=False):
        F = features(rec)
        X = 10 * np.log10(np.maximum(F.P, 1e-30) / np.maximum(F.noise[:, None], 1e-30))
        use = (F.r >= R_LO) & (F.r <= R_HI)
        iso = X >= maximum_filter1d(X, 7, axis=1)
        cand = iso & (X >= thr_db) & use[None, :]
        dil = binary_dilation(cand, structure=np.ones((1, 5), bool))
        prev = np.zeros_like(cand); prev[1:] = dil[:-1]
        nxt = np.zeros_like(cand); nxt[:-1] = dil[1:]
        keep = cand & (prev | nxt)
        Xk = np.where(keep, X, -np.inf)
        order = np.argsort(-Xk, 1)[:, :top]
        f_, b_, rank_ = [], [], []
        for j in range(top):
            b = order[:, j]
            ok = np.isfinite(Xk[np.arange(F.n), b])
            f_.append(np.flatnonzero(ok)); b_.append(b[ok]); rank_.append(np.full(ok.sum(), j))
        f = np.concatenate(f_); b = np.concatenate(b_); rank = np.concatenate(rank_)
        o = np.lexsort((rank, f))
        f, b, rank = f[o], b[o], rank[o]
        v_env = doppler_envelope(F, use) if (DOPPLER and F.RD is not None) else np.full(F.n, np.nan)
        out.append(dict(key=rec.key, t=F.t, n=F.n, f=f, r=F.r[b], db=X[f, b], rank=rank, v_env=v_env))
    return out


def doppler_envelope(F, use, thr=THR_DOP_DB):
    """Fastest approaching speed (m/s, > 0) whose Doppler bin, contiguous with zero, holds an echo THR_DOP_DB over the
    frame's noise, refined to the threshold crossing between bins. Positive v = receding in this dataset."""
    RD = F.RD[:, :, use]                                       # (n, D, B')
    noise = np.median(RD.reshape(len(RD), -1), 1)
    M = 10 * np.log10(np.maximum(RD.max(2), 1e-30) / np.maximum(noise[:, None], 1e-30))   # (n, D)
    v = np.asarray(F.v, float)
    o = np.argsort(v)
    v, M = v[o], M[:, o]
    neg = np.flatnonzero(v <= 0)[::-1]                         # from ~0 towards the most negative
    out = np.full(len(M), np.nan)
    for i in range(len(M)):
        last = None
        for d in neg:
            if M[i, d] >= thr:
                last = d
            else:
                break
        if last is None or v[last] >= 0:
            continue
        nxt = last - 1
        if nxt >= 0 and M[i, last] > M[i, nxt]:
            frac = (M[i, last] - thr) / (M[i, last] - M[i, nxt])
            out[i] = -(v[last] + frac * (v[nxt] - v[last]))
        else:
            out[i] = -v[last]
    return out


# --------------------------------------------------------------------------------------------- map side, no tags
class _Poses:
    """Camera->window interpolation built once per window (slerp + linear)."""
    def __init__(self, t_kf, T_kf):
        from scipy.spatial.transform import Rotation, Slerp
        o = np.argsort(t_kf)
        t_kf, T_kf = t_kf[o], T_kf[o]
        keep = np.r_[True, np.diff(t_kf) > 0]
        self.t, self.T = t_kf[keep], T_kf[keep]
        self.sl = Slerp(self.t, Rotation.from_matrix(self.T[:, :3, :3]))

    def __call__(self, t):
        if not (self.t[0] <= t <= self.t[-1]):
            return None
        M = np.eye(4)
        M[:3, :3] = self.sl([t]).as_matrix()[0]
        for j in range(3):
            M[j, 3] = np.interp(t, self.t, self.T[:, j, 3])
        return M


def window_unit(tm, take, k, stride=8):
    """All keyframes of window k as one cloud in the window's own units, each point's keyframe time, and the floor
    plane (n, d: height = X @ n + d) from gravity + the lowest substantial level. No tag involved."""
    from . import truth as T
    w = tm.window(k)
    pts, tk = [], []
    for j, i in enumerate(w["idx"]):
        X, _ = tm.points(int(i), stride=stride)
        Tw = w["c2w"][j]
        pts.append(X @ Tw[:3, :3].T + Tw[:3, 3]); tk.append(np.full(len(X), tm.t[int(i)]))
    P = np.concatenate(pts); tk = np.concatenate(tk)
    up = T._gravity_up(take, tm.t[w["idx"]])
    u = np.einsum("nij,nj->i", w["c2w"][:, :3, :3], up) if up is not None else -w["c2w"][0, :3, 1]
    u = u / np.linalg.norm(u)
    h = P @ u
    hf = G.floor_height(h - np.median(h), lo=-3, hi=1) + np.median(h)
    pl = T.floor_plane(P, u, h, hf) if np.isfinite(hf) else None
    if pl is None:
        pl = (u, -np.percentile(h, 5))
    return P, tk, tm.t[w["idx"]], w["c2w"], pl


def window_planes(P, max_planes=PLANES_MAX, seed=0):
    """Large planar surfaces of the window (walls, doors, cabinets, the floor) by sequential RANSAC in the window's
    units: a flat surface facing the radar returns a strong specular echo from its perpendicular foot. Tolerance and
    minimum size are relative to the cloud's extent, so the same rule works for metric (Pi3X) and unit-free (VGGT)
    maps. Returns [(n, d, inliers KD-tree, tolerance)] with signed distance X @ n + d."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    Q = P[rng.choice(len(P), min(len(P), 60000), replace=False)]
    ext = float(np.percentile(np.linalg.norm(Q - np.median(Q, 0), axis=1), 90))
    tol = PLANE_TOL * ext
    out, rest = [], Q
    for _ in range(max_planes):
        if len(rest) < PLANE_MIN * len(Q):
            break
        best, best_n = None, 0
        for _ in range(300):
            a, b, c = rest[rng.choice(len(rest), 3, replace=False)]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n = n / nn
            d = -n @ a
            k = int((np.abs(rest @ n + d) < tol).sum())
            if k > best_n:
                best, best_n = (n, d), k
        if best is None or best_n < PLANE_MIN * len(Q):
            break
        n, d = best
        inl = np.abs(rest @ n + d) < tol
        X = rest[inl]
        c0 = X.mean(0)
        _, _, vt = np.linalg.svd(X - c0, full_matrices=False)
        n = vt[2]; d = -n @ c0
        out.append((n, d, cKDTree(X), 4 * tol))
        rest = rest[~inl]
    return out


def scene_at(P, tk, poses, pl, tau, planes=()):
    """At time tau (window units): expected ranges (nearest point of each surface in the beam), the share of the beam
    with a known surface, the camera speed and the cosine between its motion and the most aligned surface."""
    from scipy.ndimage import minimum_filter
    Tw = poses(tau)
    if Tw is None:
        return None
    sel = np.abs(tk - tau) <= WIN_S
    Xc = (P[sel] - Tw[:3, 3]) @ Tw[:3, :3]
    r, az, el = G.polar(Xc)
    inb = (r > 0.05) & (np.abs(az) <= CONE) & (np.abs(el) <= CONE)
    ia = np.clip(((az[inb] + CONE) / CELL_DEG).astype(int), 0, NA - 1)
    ie = np.clip(((el[inb] + CONE) / CELL_DEG).astype(int), 0, NA - 1)
    first = np.full(NA * NA, np.inf)
    np.minimum.at(first, ie * NA + ia, r[inb])
    n, d = pl
    h_cam = float(Tw[:3, 3] @ n + d)
    if h_cam > 0:
        dc = -(UC @ (Tw[:3, :3].T @ n))
        first = np.minimum(first, np.where(dc > 1e-6, h_cam / np.maximum(dc, 1e-6), np.inf))
    fin = np.isfinite(first) & (first < 10)
    R = first.reshape(NA, NA)
    Rf = np.where(np.isfinite(R), R, 1e9)
    mins = np.isfinite(R) & (R < 10) & (Rf <= minimum_filter(Rf, size=MIN_SIZE, mode="nearest"))
    inner = np.zeros_like(mins); inner[BORDER:NA - BORDER, BORDER:NA - BORDER] = True
    E = np.unique(np.round(R[mins & inner], 3))
    speed = cosmax = np.nan
    T0, T1 = poses(tau - DT_SPEED), poses(tau + DT_SPEED)
    if T0 is not None and T1 is not None:
        v_c = Tw[:3, :3].T @ ((T1[:3, 3] - T0[:3, 3]) / (2 * DT_SPEED))
        speed = float(np.linalg.norm(v_c))
        if speed > 0 and fin.any():
            cosmax = float((UC[fin] @ (v_c / speed)).max())
    EP = []
    c = Tw[:3, 3]
    for n_, d_, tree, near in planes:                       # perpendicular foot of each plane, if in the beam
        dist = float(c @ n_ + d_)
        foot = c - dist * n_
        if tree.query(foot)[0] > near:                      # the foot must fall on the plane's actual extent
            continue
        _, az_, el_ = G.polar((Tw[:3, :3].T @ (-np.sign(dist) * n_))[None, :])
        if abs(az_[0]) <= CONE and abs(el_[0]) <= CONE:
            EP.append(abs(dist))
    return dict(E=E, EP=np.array(EP), cover=float(fin.mean()), speed=speed, cosmax=cosmax)


def cover_bins(r, E):
    """Log-scale bins s = r / e (+-TOL in r) for all expected ranges e: indicator, one per bin."""
    cov = np.zeros(NBIN, bool)
    if not len(E):
        return cov
    lo = np.log(max(r - TOL, 0.01) / E)
    hi = np.log((r + TOL) / E)
    ok = (hi > LOG_LO) & (lo < LOG_HI)
    if not ok.any():
        return cov
    b0 = np.clip(((lo[ok] - LOG_LO) / DL).astype(int), 0, NBIN - 1)
    b1 = np.clip(((hi[ok] - LOG_LO) / DL).astype(int), 0, NBIN - 1)
    D = np.zeros(NBIN + 1)
    np.add.at(D, b0, 1); np.add.at(D, b1 + 1, -1)
    return np.cumsum(D)[:NBIN] > 0


def run_window(tm, take, k, radar, stride=1):
    P, tk, t_w, c2w, pl = window_unit(tm, take, k)
    poses = _Poses(t_w, c2w)
    planes = window_planes(P)
    t0, t1 = float(t_w.min()), float(t_w.max())
    jobs = []
    for ri, pr in enumerate(radar):
        fr = np.flatnonzero((pr["t"] >= t0) & (pr["t"] <= t1))[::stride]
        jobs += [(ri, int(f)) for f in fr]
    if not jobs:
        return None
    frames, pk_rows, covs, covsP = [], [], [], []
    byf = [{} for _ in radar]
    for ri, pr in enumerate(radar):
        for j, f in enumerate(pr["f"]):
            byf[ri].setdefault(int(f), []).append(j)
    for ri, f in C.bar(jobs, desc=f"    {tm.model} {take} janela {k}", unit="quadro", leave=False):
        pr = radar[ri]
        sc = scene_at(P, tk, poses, pl, float(pr["t"][f]), planes)
        if sc is None:
            continue
        fi = len(frames)
        frames.append((ri, f, float(pr["t"][f]), sc["cover"], sc["speed"], sc["cosmax"], float(pr["v_env"][f])))
        for j in byf[ri].get(f, []):
            pk_rows.append((fi, float(pr["r"][j]), float(pr["db"][j]), int(pr["rank"][j])))
            covs.append(np.packbits(cover_bins(float(pr["r"][j]), sc["E"])))
            covsP.append(np.packbits(cover_bins(float(pr["r"][j]), sc["EP"])))
    if not frames:
        return None
    return dict(take=take, k=k, model=tm.model, t0=t0, t1=t1,
                frames=np.array(frames, float), peaks=np.array(pk_rows, float).reshape(-1, 4),
                covs=np.array(covs, np.uint8).reshape(len(pk_rows), -1),
                covsP=np.array(covsP, np.uint8).reshape(len(pk_rows), -1), planes=len(planes))


# ------------------------------------------------------------------------------------------------------- estimators
def _smooth(h):
    k = np.array([1, 2, 3, 2, 1], float); k /= k.sum()
    return np.convolve(h, k, mode="same")


def _scale(b, off=0.0):
    return float(np.exp(LOG_LO + (b + 0.5 + off) * DL))


def decide(h, lo=None, hi=None):
    """Best scale of a vote histogram (optionally only within [lo, hi]), and whether it is decided: its support beats
    the best support outside +-5 % of it by DECIDE_RATIO and, when restricted to [lo, hi], holds at least half of the
    histogram's overall maximum (a restriction must find real support, not the best of the noise)."""
    hs = _smooth(np.asarray(h, float))
    top = hs.max()
    if lo is not None:
        s = np.exp(LOG_LO + (np.arange(NBIN) + 0.5) * DL)
        hs = np.where((s >= lo) & (s <= hi), hs, 0.0)
    if hs.max() <= 0:
        return np.nan, False, np.nan
    b = int(np.argmax(hs))
    off = 0.0
    if 0 < b < NBIN - 1:
        y0, y1, y2 = hs[b - 1], hs[b], hs[b + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    w = int(np.ceil(SEP / DL))
    rest = hs.copy(); rest[max(b - w, 0):b + w + 1] = 0
    ratio = hs[b] / rest.max() if rest.max() > 0 else np.inf
    ok = ratio >= DECIDE_RATIO and (lo is None or hs[b] >= 0.5 * top)
    return _scale(b, off), bool(ok), float(ratio)


def tracks(res):
    """Link the peaks of consecutive frames (same recording, <= LINK_M range change) into tracks."""
    Fm, Pk = res["frames"], res["peaks"]
    out, active = [], []
    for fi in range(len(Fm)):
        rows = np.flatnonzero(Pk[:, 0] == fi)
        nxt = []
        used = set()
        for j in rows:
            r = Pk[j, 1]
            best = None
            for a in active:
                if a["rec"] == Fm[fi, 0] and a["fi"] >= fi - 3 and abs(a["r"] - r) <= LINK_M and id(a) not in used:
                    if best is None or abs(a["r"] - r) < abs(best["r"] - r):
                        best = a
            if best is None:
                best = dict(rec=Fm[fi, 0], rows=[], r=r, fi=fi)
                out.append(best)
            used.add(id(best))
            best["rows"].append(j); best["r"] = r; best["fi"] = fi
            nxt.append(best)
        active = [a for a in active if a["fi"] >= fi - 3 and id(a) not in used] + nxt
    return out


def estimate(res, s_net):
    Fm, Pk = res["frames"], res["peaks"]
    covs = np.unpackbits(res["covs"], axis=1, count=NBIN).astype(bool) if len(Pk) else np.zeros((0, NBIN), bool)
    out = dict(model=res["model"], take=res["take"], window=res["k"], t0=res["t0"], t1=res["t1"], frames=len(Fm),
               peaks=len(Pk), cover=float(np.mean(Fm[:, 3])), s_net=s_net)
    # R0
    h0 = covs[Pk[:, 3] == 0].sum(0) if len(Pk) else np.zeros(NBIN)
    out["s_R0"], out["ok_R0"], out["ratio_R0"] = decide(h0)
    # R1 (expected = nearest point of each surface) and P1 (expected = perpendicular foot of each large plane)
    covsP = np.unpackbits(res["covsP"], axis=1, count=NBIN).astype(bool) if len(Pk) else np.zeros((0, NBIN), bool)
    trs = tracks(res)

    def track_votes(cv):
        h, ntr = np.zeros(NBIN), 0
        for tr in trs:
            rows = np.array(tr["rows"])
            good = Fm[Pk[rows, 0].astype(int), 3] >= COVER_MIN
            if good.sum() < TRACK_MIN:
                continue
            h += (cv[rows[good]].mean(0) >= TRACK_AGREE) * min(good.sum() / 30.0, 3.0)
            ntr += 1
        return h, ntr
    h1, out["tracks_R1"] = track_votes(covs)
    out["s_R1"], out["ok_R1"], out["ratio_R1"] = decide(h1)
    hP, _ = track_votes(covsP)
    out["planes"] = res.get("planes", np.nan)
    out["s_P1"], out["ok_P1"], out["ratio_P1"] = decide(hP)
    return out


METHODS = ("R0", "R1", "P1")
METRIC_MODELS = {"pi3x", "mapanything", "da3"}       # their raw output is roughly in metres; VGGT's is not
NAMES = {"R0": "votação, pico mais forte", "R1": "votação, trilhas consistentes", "D": "Doppler (velocímetro)",
         "D>R1": "Doppler escolhe, votação afina", "R1&D": "consenso votação + Doppler",
         "R1|net": "votação como corretor fino da rede", "P1": "votação nos planos grandes (RANSAC), trilhas",
         "D>P1": "Doppler escolhe, planos afinam"}


# ------------------------------------------------------------------------------------------------------- judgement
def sightings(tm, tags):
    """Tag sightings of the map: tag depth (PnP) vs the map depth (median over the tag's interior) and, for tags large
    enough at the map's resolution, the tag's side measured inside the map vs the printed side."""
    import cv2
    import pandas as pd
    rows = tm.fit_scale(tags)
    if not rows:
        return pd.DataFrame()
    Kd, _, W = C.camera_K()
    S = pd.DataFrame(rows)
    T = tags[tags["take"] == tm.take].set_index(["frame", "id"])
    g = np.linspace(-0.35, 0.35, 5)
    gx, gy = np.meshgrid(g, g)
    grid = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    crn = np.array([[-.35, -.35, 0], [.35, -.35, 0], [.35, .35, 0], [-.35, .35, 0]])
    off = np.array([[dx, dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)
    med_z, side_err, side_px = [], [], []
    for _, s in C.bar(S.iterrows(), total=len(S), desc=f"  tags {tm.model} {tm.take}", unit="avist.", leave=False):
        i = int(s.keyframe)
        key = (int(tm.vf[i]), int(s["id"]))
        if key not in T.index:
            med_z.append(np.nan); side_err.append(np.nan); side_px.append(np.nan)
            continue
        t = T.loc[key]
        t = t.iloc[0] if isinstance(t, pd.DataFrame) else t
        Rm, _ = cv2.Rodrigues(np.array([t.rx, t.ry, t.rz], float))
        tv = np.array([t.tx, t.ty, t.tz], float)

        def proj(Q):
            X = (Rm @ (Q * t.size_m).T).T + tv
            uv = (Kd @ X.T).T
            return uv[:, :2] / uv[:, 2:3] * tm.res / W
        z = tm.depth_at(i, proj(grid))
        z = z[np.isfinite(z) & (z > 0)]
        med_z.append(float(np.median(z)) if len(z) >= 5 else np.nan)
        uvc = proj(crn)
        spx = float(np.mean(np.linalg.norm(np.roll(uvc, -1, 0) - uvc, axis=1)) / 0.7)
        side_px.append(spx)
        if spx < MIN_TAG_PX:
            side_err.append(np.nan)
            continue
        Kw = tm.K_of(i)
        k_d = tm.depth(i)[0].shape[0] / tm.res              # DA3's depth (and its K) is 504 px for 518 px frames
        pts = []
        for p in uvc:
            zz = tm.depth_at(i, p[None, :] + off)
            zz = zz[np.isfinite(zz) & (zz > 0)]
            if len(zz) < 5:
                break
            zc = float(np.median(zz))
            pd_ = p * k_d
            pts.append([(pd_[0] - Kw[0, 2]) / Kw[0, 0] * zc, (pd_[1] - Kw[1, 2]) / Kw[1, 1] * zc, zc])
        if len(pts) < 4:
            side_err.append(np.nan)
            continue
        pts = np.array(pts)
        side_u = float(np.mean(np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1)))
        side_err.append(side_u / (0.7 * t.size_m))         # map units per metre: compared with each scale below
    S["map_z_med"] = med_z
    S["side_units_per_m"] = side_err
    S["side_px"] = side_px
    S["ratio_med"] = S.tag_z / S.map_z_med
    return S


def judge(W, S):
    import pandas as pd
    rows = []
    for (model, take, k), g in S.groupby(["model", "take", "window"]):
        w = W[(W.model == model) & (W["take"] == take) & (W.window == k)]
        if w.empty:
            continue
        w = w.iloc[0]
        for _, r in g.iterrows():
            others = g[g["id"] != r["id"]]
            row = dict(model=model, take=take, window=k, id=int(r["id"]), keyframe=int(r.keyframe), tag_z=r.tag_z,
                       map_z=r.map_z_med, side_px=r.side_px)
            cands = {"rede": w.s_net, "tags_sem_a_tag": float(others.ratio_med.median()) if len(others) >= 2 else np.nan}
            for m in METHODS:
                cands[m] = w[f"s_{m}"] if w[f"ok_{m}"] else np.nan
                cands[m + "+fb"] = w[f"s_{m}"] if w[f"ok_{m}"] else w.s_net
            for name, s in cands.items():
                row[f"err_cm_{name}"] = (s * r.map_z_med - r.tag_z) * 100 if np.isfinite(s) else np.nan
                row[f"size_pct_{name}"] = ((s * r.side_units_per_m) - 1) * 100 if np.isfinite(s) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------- report
def _stats(e):
    e = np.abs(np.asarray(e, float)); e = e[np.isfinite(e)]
    return dict(n=int(len(e)), median=float(np.median(e)) if len(e) else np.nan,
                mean=float(np.mean(e)) if len(e) else np.nan,
                p90=float(np.percentile(e, 90)) if len(e) else np.nan, max=float(e.max()) if len(e) else np.nan)


def _fmt(d, keys=("median", "mean", "p90", "max")):
    return " / ".join("-" if not np.isfinite(d[k]) else f"{d[k]:.1f}" for k in keys)


TAKE_PT = {"indoor_course": "interna", "outdoor_course": "externa"}


def bland_altman():
    """Still radar vs AprilTags (results/analysis-v4 calib_moving): range difference against the mean of the two
    (Bland and Altman 1986). Returns the table and its summary."""
    import pandas as pd
    c = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "calib_moving.parquet")
    d = c.r_meas - c.r_true
    m = (c.r_meas + c.r_true) / 2
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    out = dict(n=int(len(c)), bias_cm=bias * 100, sd_cm=sd * 100, loa_lo_cm=(bias - 1.96 * sd) * 100,
               loa_hi_cm=(bias + 1.96 * sd) * 100, mad_cm=float(np.median(np.abs(d - np.median(d)))) * 100,
               median_abs_cm=float(np.median(np.abs(d))) * 100, range_m=[float(m.min()), float(m.max())])
    return c.assign(diff=d, mean=m), out


def render(W, S, tags, tms):
    """One map window before and after the radar: the Pi3X window whose own scale is furthest from the tags among the
    windows the plane vote (P1) decided. (a) keyframe image with the tags; (b, c) top view of that keyframe's points in
    the camera frame at the network's scale and at the radar's scale, with the tags where the printed size puts them
    (PnP) and where the map puts them; (d) radar range-time power over the window with the range of the large planes
    predicted by the map at both scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .radar import features
    cand = W[(W.model == "pi3x") & W["take"].eq("indoor_course") & W.ok_P1 & W.judged]
    if cand.empty or ("pi3x", "indoor_course") not in tms:
        return None
    w = cand.loc[cand.err_net.abs().idxmax()]
    k, s_rad = int(w.window), float(w.s_P1)
    tm = tms[("pi3x", "indoor_course")]
    Sw = S[(S.model == "pi3x") & (S["take"] == "indoor_course") & (S.window == k)]
    i = int(Sw.keyframe.value_counts().idxmax())
    Si = Sw[Sw.keyframe == i]
    X, _ = tm.points(i, stride=2)
    T = tags[(tags["take"] == "indoor_course") & (tags.frame == int(tm.vf[i]))].set_index("id")
    Kw = tm.K_of(i)
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
    a0 = fig.add_subplot(gs[0, 0])
    img = C.DATA / "derived" / "maps-v1" / "frames" / "indoor_course" / "rgb" / f"{i:06d}.jpg"
    if img.exists():
        a0.imshow(plt.imread(img))
    Kd, _, Wd = C.camera_K()
    for _, r in Si.iterrows():
        if int(r["id"]) in T.index:
            t = T.loc[int(r["id"])]
            t = t.iloc[0] if t.ndim > 1 else t
            uv = Kd @ np.array([t.tx, t.ty, t.tz]); uv = uv[:2] / uv[2] * tm.res / Wd
            a0.plot(*uv, "o", mfc="none", mec="#009E73", ms=10, mew=1.6)
    a0.set_title("(a) quadro-chave e tags detectadas", fontsize=10); a0.axis("off")
    errs = {}
    for ax, (lab, s) in zip((fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])),
                            (("(b) Pi3X sem ajuste (escala própria)", 1.0),
                             (f"(c) ajustado pelo radar (×{s_rad:.3f})".replace(".", ","), s_rad))):
        Y = X * s
        keep = (np.abs(Y[:, 0]) < 3) & (Y[:, 2] > 0) & (Y[:, 2] < 5)
        ax.scatter(Y[keep, 0], Y[keep, 2], s=0.3, c="0.6", rasterized=True)
        e = []
        for _, r in Si.iterrows():
            if int(r["id"]) not in T.index or not np.isfinite(r.map_z_med):
                continue
            t = T.loc[int(r["id"])]
            t = t.iloc[0] if t.ndim > 1 else t
            uv = Kd @ np.array([t.tx, t.ty, t.tz]); uv = uv[:2] / uv[2] * tm.res / Wd
            zm = s * r.map_z_med
            xm = (uv[0] - Kw[0, 2]) / Kw[0, 0] * zm
            ax.plot([t.tx, xm], [t.tz, zm], color="#E69F00", lw=1)
            ax.plot(xm, zm, "o", color="#E69F00", ms=4)
            ax.plot(t.tx, t.tz, "x", color="#009E73", ms=8, mew=2)
            e.append(abs(zm - t.tz) * 100)
        errs[lab] = float(np.median(e)) if e else np.nan
        ax.plot(0, 0, "k^", ms=8)
        ax.set(xlim=(-2.5, 2.5), ylim=(0, 4.5), aspect="equal", xlabel="lateral (m)", ylabel="à frente (m)")
        ax.set_title(f"{lab}\nerro mediano nas tags: {errs[lab]:.1f} cm".replace(".", ","), fontsize=10)
    a3 = fig.add_subplot(gs[1, :])
    P, tk, t_w, c2w, pl = window_unit(tm, "indoor_course", k)
    poses = _Poses(t_w, c2w)
    planes = window_planes(P)
    best = None
    for rec in C.recordings("indoor_course"):
        F = features(rec)
        sel = (F.t >= t_w.min()) & (F.t <= t_w.max())
        if best is None or sel.sum() > best[1].sum():
            best = (F, sel)
    F, sel = best
    X_db = 10 * np.log10(np.maximum(F.P[sel], 1e-30) / np.maximum(F.noise[sel, None], 1e-30))
    tt = F.t[sel] - F.t[sel][0]
    im = a3.imshow(X_db.T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=30,
                   extent=[tt[0], tt[-1], F.r[0], F.r[-1]])
    cb = fig.colorbar(im, ax=a3, pad=0.01, fraction=0.03)
    cb.set_label("dB sobre a mediana do quadro", fontsize=8)
    ts, raw, adj = [], [], []
    for j in range(0, sel.sum(), 3):
        sc = scene_at(P, tk, poses, pl, float(F.t[sel][j]), planes)
        if sc is None:
            continue
        for e in sc["EP"]:
            ts.append(tt[j]); raw.append(e); adj.append(e * s_rad)
    a3.plot(ts, raw, ".", color="#0072B2", ms=2, label="planos do mapa, escala própria")
    a3.plot(ts, adj, ".", color="#E69F00", ms=2, label="planos do mapa, escala do radar")
    a3.set(ylim=(0.3, 4.1), xlabel="tempo na janela (s)", ylabel="distância (m)")
    a3.set_title(f"(d) potência do radar (dB sobre a mediana do quadro) e distância prevista dos planos, janela {k}",
                 fontsize=10)
    a3.legend(loc="upper right", fontsize=8, markerscale=4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"render_ajuste_janela{k}.{ext}", dpi=170)
    plt.close(fig)
    return dict(window=k, keyframe=i, s_radar=s_rad, s_tag=float(w.s_tag), err_net_pct=float(w.err_net),
                err_P1_pct=float(w.err_P1), tag_err_cm=errs)


def report(W, S, J, tags=None, tms=None):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = S.groupby(["model", "take", "window"]).ratio_med.agg(s_tag="median", n_tag="size").reset_index()
    W = W.merge(ref, on=["model", "take", "window"], how="left")
    W["judged"] = W.n_tag >= 3
    W["err_net"] = (W.s_net / W.s_tag - 1) * 100
    for m in METHODS:
        W[f"err_{m}"] = np.where(W[f"ok_{m}"], (W[f"s_{m}"] / W.s_tag - 1) * 100, np.nan)
        W[f"errfb_{m}"] = np.where(W[f"ok_{m}"], W[f"err_{m}"], W.err_net)
    W.to_csv(OUT / "windows.csv", index=False)
    J.to_csv(OUT / "sightings.csv", index=False)
    summary = dict(generated=time.strftime("%Y-%m-%d %H:%M"), params=dict(
        thr_db=THR_DB, top=TOP, tol_m=TOL, decide_ratio=DECIDE_RATIO, track_min=TRACK_MIN, track_agree=TRACK_AGREE,
        cover_min=COVER_MIN, plane_tol=PLANE_TOL, plane_min=PLANE_MIN, planes_max=PLANES_MAX, cone_deg=CONE),
        models={})
    md = ["# O radar como régua do mapa 3D (análise final)", "",
          f"Gerado em {summary['generated']}. Caminhada interna (a externa ficou de fora: em espaço aberto há poucas "
          "superfícies planas de frente para o radar, e o método por planos não decidiu bem lá na versão 2). "
          "Parâmetros iguais aos da versão 2, fixados antes de ela rodar; nada foi ajustado depois de ver a interna. "
          "O Doppler (velocímetro) foi retirado: a borda do espectro, dominada pelo vazamento do eco de Doppler zero "
          "em bins de 0,25 m/s, deu velocidades cerca de duas vezes a do mapa e não decidiu nenhuma janela interna.", "",
          "Métodos: rede = escala própria da rede; R0 = votação do pico mais forte; R1 = votação por trilhas "
          "consistentes; P1 = votação nos planos grandes (RANSAC), o método proposto. Quando o método se abstém, "
          "'+ rede' usa a escala da rede (só para redes com saída em metros).", ""]
    for model, gm in W[W.judged].groupby("model"):
        metric = model in METRIC_MODELS
        md += [f"## {model}{'' if metric else ' (saída sem escala métrica)'}", "",
               "| caminhada | método | decididas | \\|erro de escala\\| nas decididas: mediano / médio / p90 / máx (%) | "
               "melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |",
               "|---|---|---|---|---|---|"]
        summary["models"][model] = {}
        for take, g in gm.groupby("take"):
            net = _stats(g.err_net)
            md.append(f"| {TAKE_PT.get(take, take)} | rede | {len(g)}/{len(g)} | {_fmt(net) if metric else '-'} | - | - |")
            entry = dict(windows=len(g), rede=net if metric else None)
            for m in METHODS:
                d = g[g[f"ok_{m}"]]
                dec = _stats(d[f"err_{m}"])
                better = (f"{int((d[f'err_{m}'].abs() < d.err_net.abs()).sum())}/{len(d)}" if metric else "-")
                fb = _stats(g[f"errfb_{m}"]) if metric else None
                md.append(f"| {TAKE_PT.get(take, take)} | {m}: {NAMES[m]} | {len(d)}/{len(g)} | {_fmt(dec)} | {better} | "
                          f"{_fmt(fb) if fb else '-'} |")
                entry[m] = dict(decided=int(len(d)), decided_err=dec, with_fallback=fb,
                                better_than_net=int((d[f'err_{m}'].abs() < d.err_net.abs()).sum()) if metric else None)
            summary["models"][model][take] = entry
        md.append("")
    md += ["## Erro nas tags, por avistamento", "",
           "| rede | caminhada | escala | avist. | \\|erro de profundidade\\| mediano / p90 (cm) | dentro de ±8 cm | "
           "\\|erro do lado da tag\\| mediano (%) [n] |", "|---|---|---|---|---|---|---|"]
    for (model, take), g in J.groupby(["model", "take"]):
        summary["models"].setdefault(model, {}).setdefault(take, {})["sightings"] = {}
        for name in ["tags_sem_a_tag", "rede"] + [m + "+fb" for m in METHODS] + list(METHODS):
            col = f"err_cm_{name}"
            if col not in g:
                continue
            e = g[col].abs().dropna()
            z = g[f"size_pct_{name}"].abs().dropna()
            if not len(e):
                continue
            nm = name.replace("+fb", " + rede")
            md.append(f"| {model} | {TAKE_PT.get(take, take)} | {nm} | {len(e)} | {e.median():.1f} / "
                      f"{e.quantile(.9):.1f} | {(e <= 8).mean() * 100:.0f} % | "
                      f"{f'{z.median():.1f} [{len(z)}]' if len(z) else '-'} |")
            summary["models"][model][take]["sightings"][name] = dict(
                n=int(len(e)), median_cm=float(e.median()), p90_cm=float(e.quantile(.9)),
                within8=float((e <= 8).mean()), side_median_pct=float(z.median()) if len(z) else None)
    gp = W[(W.model == "pi3x") & W.judged]
    if len(gp):
        md += ["", "## Pi3X, janela a janela (interna)", "",
               "| janela | quadros de radar | planos | avist. de tag | escala pelas tags | erro da rede (%) | P1 decide | "
               "erro P1 (%) | erro R1 (%) | erro R0 (%) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for _, w in gp.sort_values("window").iterrows():
            f = lambda v: "-" if not np.isfinite(v) else f"{v:+.1f}"
            md.append(f"| {int(w.window)} | {int(w.frames)} | {int(w.planes)} | {int(w.n_tag)} | {w.s_tag:.3f} | "
                      f"{f(w.err_net)} | {'sim' if w.ok_P1 else 'não'} | {f(w.err_P1)} | {f(w.err_R1)} | {f(w.err_R0)} |")
    ba_tab, ba = bland_altman()
    summary["bland_altman_still"] = ba
    md += ["", "## Radar parado contra as tags (Bland-Altman)", "",
           f"{ba['n']} avistamentos de uma pessoa com tags andando diante do radar parado (tomadas paradas e piloto). "
           f"Diferença radar - tag: viés {ba['bias_cm']:+.1f} cm, desvio-padrão {ba['sd_cm']:.1f} cm, limites de "
           f"concordância de 95 % de {ba['loa_lo_cm']:+.1f} a {ba['loa_hi_cm']:+.1f} cm; mediana do \\|erro\\| "
           f"{ba['median_abs_cm']:.1f} cm; distâncias de {ba['range_m'][0]:.2f} a {ba['range_m'][1]:.2f} m. A diferença "
           "inclui a distância entre a tag e a parte do corpo que mais reflete.", ""]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.scatter(ba_tab["mean"], ba_tab["diff"] * 100, s=5, c="0.3", alpha=0.5)
    for y, ls in ((ba["bias_cm"], "-"), (ba["loa_lo_cm"], "--"), (ba["loa_hi_cm"], "--")):
        ax.axhline(y, color="k", ls=ls, lw=0.9)
    ax.set(xlabel="média radar e tag (m)", ylabel="radar − tag (cm)", title="Radar parado contra as tags")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"bland_altman.{ext}", dpi=170)
    plt.close(fig)
    for model, gm in W[W.judged].groupby("model"):
        fig, axs = plt.subplots(1, len(METHODS), figsize=(3.3 * len(METHODS), 3.4), squeeze=False)
        for a, m in zip(axs[0], METHODS):
            d, u = gm[gm[f"ok_{m}"]], gm[~gm[f"ok_{m}"]]
            a.plot(d.s_tag, d[f"s_{m}"], "o", ms=5, color="#0072B2", label="decidida")
            a.plot(u.s_tag, u[f"s_{m}"], "o", ms=5, mfc="none", color="0.6", label="abstenção (melhor palpite)")
            if model in METRIC_MODELS:
                a.plot(gm.s_tag, gm.s_net, "x", ms=5, color="#E69F00", label="escala da rede")
            lo_, hi_ = np.nanmin(gm.s_tag) * 0.7, np.nanmax(gm.s_tag) * 1.4
            a.plot([lo_, hi_], [lo_, hi_], "k--", lw=0.7)
            a.set(xlim=(lo_, hi_), ylim=(lo_, hi_), title=f"{m}: {NAMES[m]}", xlabel="escala pelas tags")
            a.title.set_fontsize(8)
        axs[0][0].set_ylabel("escala estimada")
        axs[0][0].legend(fontsize=7)
        fig.suptitle(model)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"radar_scale_{model}.{ext}", dpi=150)
        plt.close(fig)
    if tags is not None and tms is not None:
        C.log("  render: one window before and after the radar")
        r = render(W, S, tags, tms)
        if r:
            summary["render"] = r
            md += ["## Figura de antes e depois", "",
                   f"`render_ajuste_janela{r['window']}.png`: janela {r['window']} do Pi3X, quadro-chave {r['keyframe']}. "
                   f"Escala pelas tags {r['s_tag']:.3f}; erro da escala da rede {r['err_net_pct']:+.1f} %, do radar "
                   f"(P1) {r['err_P1_pct']:+.1f} %.", ""]
    md += ["## Como ler", "",
           "- 'decididas': janelas em que o método se compromete com uma escala; nas outras ele se abstém.",
           "- Útil = decide boa parte das janelas, erra pouco nelas e, com recurso à rede, não piora a média nem o "
           "máximo em relação à rede sozinha.",
           f"- O lado da tag só é medido em tags com pelo menos {MIN_TAG_PX} px na resolução do mapa.",
           "- Para a VGGT (sem escala métrica) não há recurso à rede: compare só as decididas.", ""]
    (OUT / "RADAR_SCALE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


# ----------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    global OUT, THR_DB, TOP
    import pandas as pd
    from .maps import TakeMaps
    ap = argparse.ArgumentParser(prog="python -m analysis.radar_scale", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["pi3x", "vggt", "mapanything", "da3"])
    ap.add_argument("--takes", nargs="+", default=["indoor_course"],
                    help="indoor_course only by default (the plane method needs walls; see the docstring)")
    ap.add_argument("--windows", nargs="+", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1, help="use every n-th radar frame (1 = all)")
    ap.add_argument("--thr-db", type=float, default=THR_DB)
    ap.add_argument("--top", type=int, default=TOP, help="strongest peaks per frame kept for the tracks")
    ap.add_argument("--report-only", action="store_true", help="estimate + report from the cache, no radar pass")
    ap.add_argument("--name", default="", help="sub-folder for a variant")
    a = ap.parse_args(argv)
    THR_DB, TOP = a.thr_db, a.top
    if a.name:
        OUT = OUT / a.name
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    tags = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "tags.parquet")
    tms = {(m, t): TakeMaps(t, m) for m in a.models for t in a.takes}
    if not a.report_only:
        jobs = [(m, t, k) for (m, t), tm in tms.items()
                for k in (a.windows if a.windows is not None else range(len(tm.wfiles)))]
        radar = {}
        bar = C.bar(total=len(jobs), desc="radar como régua", unit="janela")
        for m, t, k in jobs:
            if t not in radar:
                radar[t] = radar_side(t, a.thr_db, a.top)
            res = run_window(tms[(m, t)], t, k, radar[t], a.stride)
            bar.update(1)
            if res is None:
                continue
            np.savez_compressed(OUT / "cache" / f"{m}__{t}__{k:02d}.npz", frames=res["frames"], peaks=res["peaks"],
                                covs=res["covs"], covsP=res["covsP"],
                                meta=json.dumps({x: res[x] for x in ("take", "k", "model", "t0", "t1", "planes")}),
                                params=json.dumps(dict(stride=a.stride, thr_db=a.thr_db, top=a.top)))
        bar.close()
    rows = []
    files = [p for m in a.models for p in sorted((OUT / "cache").glob(f"{m}__*.npz"))]   # this version's cache only
    for p in files:
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        if a.takes and meta["take"] not in a.takes:
            continue
        res = meta | dict(frames=z["frames"], peaks=z["peaks"], covs=z["covs"], covsP=z["covsP"])
        rows.append(estimate(res, 1.0 if meta["model"] in METRIC_MODELS else np.nan))
    if not rows:
        raise SystemExit("nothing estimated: run without --report-only first")
    W = pd.DataFrame(rows)
    C.log("  tag sightings (judge)")
    S = pd.concat([sightings(tm, tags).assign(model=m) for (m, t), tm in tms.items()], ignore_index=True)
    J = judge(W, S)
    report(W, S, J, tags, tms)


if __name__ == "__main__":
    main()
