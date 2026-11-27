"""What the moving radar's returns are (analysis-v6), JSON only. (a) per walk and detection set: share of returns
labelled obstacle / floor (steep) / floor (grazing) / nothing (false positive), with the obstacle share when the same
returns are checked against the map of another moment (shifted baseline). (b) precision (obstacle share) against the
recall of the nearest obstacle, with 95 % block-bootstrap intervals. (c) share of each label's returns in the
zero-velocity Doppler bin (2D configurations). Also: how many 'nothing' returns sit at the radar's own height (the
floor straight below the radar, outside the +-45 deg cone)."""
from __future__ import annotations

import numpy as np

from .. import common as C
from . import common as P

SETS = ["raw6", "raw12", "raw18", "ca_cfar", "os_cfar", "cfar_dbscan", "grid", "rd_cfar", "grid_doppler"]
TAKES = ["indoor_course", "outdoor_course", "carried"]


def run(name="fl"):
    S = P.table(P.V6, "labels", "labels_summary")
    S = S[(S.cone == P.CONE) & (S.tol_bins == P.TOL) & (S.rec == "all")]
    rows = []
    for take in TAKES:
        for s in SETS:
            g = S[(S["take"] == take) & (S.set == s)]
            if not len(g):
                continue
            r = g.iloc[0]
            get = lambda k: float(r[k]) if k in r and np.isfinite(r[k]) else None
            rows.append(dict(take=take, set=s, kind=r.kind, returns_per_frame=get("returns_per_frame"),
                             obstacle=get("share_obstacle"), floor_steep=get("share_floor_steep"),
                             floor_grazing=get("share_floor_grazing"), nothing=get("share_nothing"),
                             shift_obstacle=get("shift_obstacle"), lift=get("lift_obstacle"),
                             lift_lo=get("lift_obstacle_lo"), lift_hi=get("lift_obstacle_hi"),
                             obstacle_lo=get("share_obstacle_lo"), obstacle_hi=get("share_obstacle_hi"),
                             recall=get("recall_nearest"), recall_lo=get("recall_nearest_lo"),
                             recall_hi=get("recall_nearest_hi"), fp_per_frame=get("fp_per_frame"),
                             range_chance=get("range_chance_obstacle"), cover=get("cover"),
                             zero=dict(obstacle=get("zero_doppler_obstacle"), floor_steep=get("zero_doppler_floor_steep"),
                                       floor_grazing=get("zero_doppler_floor_grazing"), nothing=get("zero_doppler_nothing"))))
    # 'nothing' returns at the radar's height (camera height above the floor, analysis-v4 truth, same frame)
    Rt = P.table(P.V6, "labels", "labels_returns_raw12")
    Rt = Rt[Rt["take"].isin(C.CARRIED)]
    T = C.load_table("truth_frames")[["rec", "f", "floor_h"]]
    J = Rt.merge(T, on=["rec", "f"], how="left")
    h = -J.floor_h.to_numpy()
    k = f"label_{P.CONE}"
    near_h = np.abs(J.r.to_numpy() - h) <= P.TOL * C.BIN_M
    below = {}
    for take in C.CARRIED + ["carried"]:
        m = J["take"].isin(C.CARRIED if take == "carried" else [take]).to_numpy()
        nm = m & (J[k] == "nothing").to_numpy()
        below[take] = dict(nothing=int(nm.sum()), at_radar_height=int((nm & near_h).sum()),
                           share=float((nm & near_h).sum() / max(nm.sum(), 1)),
                           all_returns_at_height=float((m & near_h).sum() / max(m.sum(), 1)))
    # where each label's returns are in range, and how many sit in the zero-velocity bin (2D configurations)
    where = {}
    for take in C.CARRIED:
        g = J[J["take"] == take]
        where[take] = {}
        from .. import nada as NA
        cl = NA.load()
        sub = np.array([NA.refine(lb, a, b, c, cl) for lb, a, b, c in zip(g[k], g.rec, g.f, g.r)])
        for lab in ("obstacle", "floor_steep", "floor_grazing", "nothing", "nothing_out", "nothing_rig", "nothing_none"):
            x = g[(g[k] == lab).to_numpy() | (sub == lab)]
            z = x.zero_doppler.dropna() if "zero_doppler" in x else x.r.iloc[:0]
            where[take][lab] = dict(n=int(len(x)), r_q10_50_90=np.percentile(x.r, [10, 50, 90]).tolist() if len(x) else None,
                                    share_below_0_6m=float((x.r < 0.6).mean()) if len(x) else None,
                                    zero_doppler=float(z.astype(float).mean()) if len(z) else None,
                                    hist=np.histogram(x.r, bins=np.arange(0.3, 4.11, 0.08))[0].tolist())
    P.save_json(f"{name}_dados", dict(cone=P.CONE, tol_m=P.TOL * C.BIN_M, sets=SETS, rows=rows, nothing_at_height=below,
                                      where=where, hist_edges=np.arange(0.3, 4.11, 0.08).tolist()))
    print(below)


if __name__ == "__main__":
    run()
