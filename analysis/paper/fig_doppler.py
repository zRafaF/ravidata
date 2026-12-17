"""One radar frame of a 2D (range-Doppler) recording of the carried indoor walk, for the theory chapter: the range
profile (power summed over the Doppler bins, dB over the frame's median) and the range-Doppler map (dB over the
map's median). Exports a text-free raster (fdp_rd.png, range along x, radial speed along y, receding up) and JSON.
usage: python -m analysis.paper.fig_doppler [take] [recording index] [seconds into the recording]"""
from __future__ import annotations

import sys

import numpy as np

from .. import common as C, radar as R
from . import common as P

RMAX = 4.1
LO, HI = 0.0, 30.0       # dB over the median, colour scale of the map


def run(take="indoor_course", rec_i=1, t_rel=69.866, name="fdp"):
    rec = C.recordings(take)[rec_i]; rd = C.load_radar(rec)
    f = int(np.argmin(np.abs(rd.t - (rd.t[0] + t_rel))))
    rng = rd.range_m - R.range_bias()
    keep = (rng >= 0.2) & (rng <= RMAX)
    Pd = (np.abs(rd.cube[f].astype(np.complex128)) ** 2).mean(1)[:, keep]      # (D, B)
    v = np.asarray(rd.v_axis, float)
    o = np.argsort(v); Pd, v = Pd[o], v[o]
    L = 10 * np.log10(np.maximum(Pd, 1e-30)); L -= np.median(L)
    img = np.clip((L - LO) / (HI - LO), 0, 1)[::-1]                              # receding (positive) on top
    prof = 10 * np.log10(np.maximum(Pd.sum(0), 1e-30)); prof -= np.median(prof)
    import matplotlib.cm as cm
    rgb = (cm.get_cmap("Greys")(img)[..., :3] * 255).astype(np.uint8)
    P.save_png(f"{name}_rd", np.repeat(np.repeat(rgb, 6, 0), 4, 1))
    P.save_json(f"{name}_dados", dict(rec=rec.name if hasattr(rec, "name") else str(rec.file), t_rel=float(rd.t[f] - rd.t[0]),
        frame=f, range=[float(rng[keep][0]), float(rng[keep][-1])], v=[float(v[0]), float(v[-1])], v_res=float(v[1] - v[0]),
        db=[LO, HI], profile=np.c_[rng[keep], prof].round(4).tolist()))
    print(name, rec.file, f, float(rd.t[f] - rd.t[0]), v[:3], Pd.shape)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(*(a[:1] + [int(x) for x in a[1:2]] + [float(x) for x in a[2:3]]))
