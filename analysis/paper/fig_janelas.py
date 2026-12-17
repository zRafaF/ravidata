"""How the video becomes metric local maps (JSON only, drawn natively): for each carried walk, the keyframes along
the take, the map windows (consecutive keyframes processed together by the network, sharing keyframes with the next
one), which windows see enough AprilTags for their own scale, the radar recordings, and the +-4 s neighbourhood used
for one radar frame (fig_quadro's). Plus the window scale from the tags vs from the pose graph (fig_validacao)."""
from __future__ import annotations

import json

import numpy as np

from .. import common as C
from ..maps import TakeMaps
from . import common as P


def run(name="fj"):
    tags = C.load_tags()
    fq = json.loads((P.out() / "fq_dados.json").read_text(encoding="utf-8"))
    out = dict(window_s=4.0, takes={})
    for take in C.CARRIED:
        tm = TakeMaps(take, "pi3x")
        rows = tm.fit_scale(tags)
        t0 = float(tm.t.min())
        R = {}
        for r in rows:
            R.setdefault(r["window"], 0); R[r["window"]] += 1
        wins = []
        for k in range(len(tm.wfiles)):
            idx = tm.window(k)["idx"]
            tt = tm.t[idx] - t0
            own = [int(i) for i in idx if tm.owner[int(i)][0] == k]
            wins.append(dict(k=k, t0=float(tt.min()), t1=float(tt.max()), n=int(len(idx)),
                             own_t0=float(tm.t[own].min() - t0) if own else None,
                             own_t1=float(tm.t[own].max() - t0) if own else None,
                             tag_sightings=int(R.get(k, 0)), tagged=bool(R.get(k, 0) >= 3), src=tm.scale_src[k]))
        recs = [dict(key=r.key, config=r.config, t0=float(C.radar_times(r)[0] - t0), t1=float(C.radar_times(r)[-1] - t0))
                for r in C.recordings(take)]
        T = tags[(tags["take"] == take) & (tags.reproj_px < 2) & (tags.view_deg < 70) & tags.id.isin(list(C.TAG_KIND))]
        ex = None
        if take == "indoor_course":
            r0 = next(r for r in C.recordings(take) if r.key == fq["rec"])
            ex = float(C.radar_times(r0)[0] - t0 + fq["t_rel"])
        out["takes"][take] = dict(t_end=float(tm.t.max() - t0), keyframes=(tm.t[tm.kf] - t0).tolist(),
                                  n_keyframes=int(len(tm.kf)), windows=wins, recordings=recs,
                                  tag_times=sorted(set(np.round(T.t_host.to_numpy() - t0, 1).tolist())),
                                  example_t=ex, window_len=int(wins[0]["n"]),
                                  overlap=int(len(set(tm.window(0)["idx"]) & set(tm.window(1)["idx"]))))
        print(take, len(tm.kf), "keyframes", len(wins), "windows", sum(w["tagged"] for w in wins), "tagged", recs)
    P.save_json(f"{name}_dados", out)


if __name__ == "__main__":
    run()
