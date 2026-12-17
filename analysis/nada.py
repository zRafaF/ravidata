"""Where the 'nothing' returns come from (analysis-v6 labels, carried walks; TCC 2, 2026-11-26).

A return labelled 'nothing' has no mapped surface at its range (+-TOL) as a first surface inside the +-45 deg useful
beam. It is not necessarily a false return: the radar also sees past +-45 deg (the antenna is ~6 dB down there, not
blind). Each 'nothing' return is split into one of three classes, by searching the same local map (Pi3X, keyframes
within +-4 s) for obstacle points (> H_OBS_MIN above the floor) at the return's range +-TOL in every direction:

  out    a surface at that range in front of the radar (up to 90 deg off boresight) that the +-45 deg first-surface
         profile does not count: outside the useful beam (45-90 deg) or hidden behind a nearer first surface
  rig    otherwise, if the return is nearer than NEAR_M: an echo of what moves with the radar (support, hand)
  none   otherwise: no surface in the map at that range (unmapped, behind the radar, or a spurious return)

    python -m analysis.nada [take ...] [--part i/n]     -> results/<run>/labels/tables/nothing_classes[_part].parquet
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import common as C, geometry as G, truth as TR, labels as L

NEAR_M = 0.6
TOL_M = L.MAIN_TOL * C.BIN_M
CLASSES = ("out", "rig", "none")
RUN = "analysis-v6"


def returns(take):
    R = pd.read_parquet(C.RESULTS / RUN / "labels" / "tables" / "labels_returns_raw12.parquet")
    return R[(R["take"] == take) & (R[f"label_{L.MAIN_CONE}"] == "nothing")]


def classify(take, part=(0, 1)):
    from .maps import TakeMaps, interp_poses
    tags = C.load_tags(required=False)
    trc = TR.t_rc()
    tm = TakeMaps(take, "pi3x")
    tm.fit_scale(tags)
    t_kf = tm.t[tm.kf]
    clouds = {}
    R = returns(take)
    keys = sorted(set(zip(R.rec, R.f)))
    keys = keys[part[0]::part[1]]
    out = []
    for rec in sorted({k[0] for k in keys}):
        prof = L.load_profile(f"{RUN}/profiles", rec)
        tt = prof["t"]
        g = R[R.rec == rec]
        for f in C.bar(sorted({k[1] for k in keys if k[0] == rec}), desc=f"nada {rec}", unit="frame"):
            gf = g[g.f == f]
            T = float(tt[int(f)])
            i = int(tm.kf[int(np.argmin(np.abs(t_kf - T)))])
            P, tk, hh, s_w, t_w, c2w_w, pl_w = TR.window_cloud(tm, take, tm.owner[i][0], clouds)
            ok = t_w.min() - 0.05 <= T <= t_w.max() + 0.05
            Tw = interp_poses(t_w, c2w_w, np.array([T]))[0] if ok else None
            if Tw is None or not np.isfinite(Tw).all():
                cls = ["rig" if r < NEAR_M else "none" for r in gf.r]
            else:
                sel = (np.abs(tk - T) <= TR.ARC_WINDOW_S) & (hh > TR.H_OBS_MIN)
                V = G.to_radar((P[sel] - Tw[:3, 3]) @ Tw[:3, :3] * s_w, trc)
                r = np.linalg.norm(V, axis=1)
                front = V[:, 2] >= 0                                        # up to 90 deg off boresight
                rs = np.sort(r[front])
                cls = []
                for rr in gf.r.to_numpy():
                    a, b = np.searchsorted(rs, [rr - TOL_M, rr + TOL_M])
                    cls.append("out" if b > a else "rig" if rr < NEAR_M else "none")
            out.append(pd.DataFrame(dict(rec=rec, f=int(f), r=gf.r.to_numpy(), nothing_class=cls)))
    D = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["rec", "f", "r", "nothing_class"])
    D["take"] = take
    return D


def path(suffix=""):
    return C.RESULTS / RUN / "labels" / "tables" / f"nothing_classes{suffix}.parquet"


def load():
    """(rec, f, r rounded to 1 mm) -> class, for the exporters."""
    p = path()
    if not p.exists():
        return {}
    D = pd.read_parquet(p)
    return {(a, int(b), round(float(c), 3)): d for a, b, c, d in zip(D.rec, D.f, D.r, D.nothing_class)}


def refine(lab, rec, f, r, table):
    """'nothing' -> 'nothing_out' / 'nothing_rig' / 'nothing_none' (unchanged if not in the table)."""
    if lab != "nothing":
        return lab
    c = table.get((rec, int(f), round(float(r), 3)))
    return f"nothing_{c}" if c else lab


def export():
    """tab_nada.json for the thesis: the classes per walk, among the 'nothing' returns and among all returns, with the
    median range and the zero-Doppler share (2D configurations) of each class."""
    from .paper import common as P
    D = pd.read_parquet(path())
    R = pd.read_parquet(C.RESULTS / RUN / "labels" / "tables" / "labels_returns_raw12.parquet")
    R = R[R["take"].isin(C.CARRIED)]
    J = R.merge(D[["rec", "f", "r", "nothing_class"]], on=["rec", "f", "r"], how="left")
    out = {}
    for take in C.CARRIED + ["carried"]:
        g = J[J["take"].isin(C.CARRIED if take == "carried" else [take])]
        n = g[g[f"label_{L.MAIN_CONE}"] == "nothing"]
        row = dict(returns=int(len(g)), nothing=int(len(n)))
        for c in CLASSES:
            k = n[n.nothing_class == c]
            zd = k.zero_doppler.dropna()
            row[c] = dict(n=int(len(k)), share_of_nothing=float(len(k) / max(len(n), 1)),
                          share_of_returns=float(len(k) / max(len(g), 1)),
                          r_q10_50_90=[float(x) for x in np.percentile(k.r, [10, 50, 90])] if len(k) else None,
                          zero_doppler=float(zd.astype(float).mean()) if len(zd) else None)
        out[take] = row
    # what two simple cuts would do to the 12 dB precision (estimates on the same data, chapter 6): drop returns nearer
    # than NEAR_M; drop the zero-Doppler bin (2D configurations only)
    cuts = {}
    for take in C.CARRIED:
        g = R[(R["take"] == take) & (R[f"label_{L.MAIN_CONE}"] != "unmapped")]
        ob = g[f"label_{L.MAIN_CONE}"] == "obstacle"
        k = g.r >= NEAR_M
        g2 = g[g.zero_doppler.notna()]; ob2 = g2[f"label_{L.MAIN_CONE}"] == "obstacle"
        k2 = ~g2.zero_doppler.astype(bool)
        cuts[take] = dict(precision=float(ob.mean()), min_range=dict(precision=float(ob[k].mean()),
                          obstacle_lost=float(1 - ob[k].sum() / ob.sum()), returns_kept=float(k.mean())),
                          precision_2d=float(ob2.mean()), no_zero_doppler=dict(precision=float(ob2[k2].mean()),
                          obstacle_lost=float(1 - ob2[k2].sum() / ob2.sum()), returns_kept=float(k2.mean())))
    # share of frames whose nearest surface in the +-60 deg field is the floor (analysis-v4 truth, as in noise_ceiling)
    ground = None
    pg = C.RESULTS / "analysis-v5" / "summary" / "tables" / "noise_ceiling.parquet"
    if pg.exists():
        G_ = pd.read_parquet(pg)
        ground = {t: float(g.ground_share.iloc[0]) for t, g in G_.groupby("take")}
    P.save_json("tab_nada", dict(near_m=NEAR_M, tol_m=TOL_M, classes=list(CLASSES), takes=out, cuts=cuts,
                                 ground_nearest_share=ground,
                                 note="raw 12 dB returns, +-45 deg labels; out = mapped surface at the range up to 90 deg "
                                      "off boresight not counted by the +-45 deg first-surface profile; rig = no such "
                                      "surface and r < near_m; none = neither"))
    return out


def main(argv=None):
    a = list(argv if argv is not None else sys.argv[1:])
    part = (0, 1)
    if "--part" in a:
        k = a.index("--part"); i, n = a[k + 1].split("/"); part = (int(i), int(n)); del a[k:k + 2]
    if "--export" in a:
        print(export())
        return
    if "--merge" in a:
        parts = sorted(path("").parent.glob("nothing_classes_*.parquet"))
        D = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        D.to_parquet(path())
        print(D.groupby("take").nothing_class.value_counts(normalize=True).round(3))
        return
    for take in (a or C.CARRIED):
        D = classify(take, part)
        D.to_parquet(path(f"_{take}_{part[0]}of{part[1]}"))
        print(take, part, len(D), D.nothing_class.value_counts().to_dict())


if __name__ == "__main__":
    main()
