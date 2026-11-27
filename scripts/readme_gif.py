"""The animation at the top of the README: 20 s of the carried indoor walk, the phone keyframe, the local 3D map of
the same window and the radar's range-time power with the map's ground truth (nearest obstacle in the beam) and a
moving cursor.

    PYTHONPATH=src:. python scripts/readme_gif.py   (needs data/ravidata and results/<RUN>/paper from make paper-figures)

Writes docs/figures/ravidata.gif."""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analysis import common as C
from analysis.maps import TakeMaps

TAKE, REC_I = "indoor_course", 2
PAPER = Path("results/analysis-v4/paper")
OUT = Path("docs/figures/ravidata.gif")


def main():
    d = json.loads((PAPER / "fh_dados.json").read_text())
    pot = plt.imread(PAPER / "fh_pot.png")
    iso = plt.imread(PAPER / "ci575_iso.png")
    tm = TakeMaps(TAKE, "pi3x")
    rd = C.load_radar(C.recordings(TAKE)[REC_I])
    t0 = rd.t[0] + d["start"]
    kf = [int(i) for i in tm.kf if t0 <= tm.t[int(i)] <= t0 + d["dur"]]
    frames_dir = C.DATA / "derived" / "maps-v1" / "frames" / TAKE / "rgb"
    near = np.array(d["lines"]["near_obs"])
    frames = []
    for i in kf[::max(1, len(kf) // 36)]:
        t = tm.t[i] - t0
        fig = plt.figure(figsize=(9.6, 3.0), dpi=100)
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.35, 1.6], wspace=0.08, left=0.01, right=0.93, top=0.86, bottom=0.17)
        a = fig.add_subplot(gs[0]); a.imshow(plt.imread(frames_dir / f"{i:06d}.jpg")); a.axis("off")
        a.set_title("phone keyframe", fontsize=9)
        b = fig.add_subplot(gs[1]); b.imshow(iso); b.axis("off"); b.set_title("local 3D map (feed-forward)", fontsize=9)
        c = fig.add_subplot(gs[2])
        c.imshow(pot, extent=[*d["xlim"], *d["ylim"]], aspect="auto", origin="upper")
        m = (near[:, 1] >= d["ylim"][0]) & (near[:, 1] <= d["ylim"][1])
        c.plot(near[m, 0], near[m, 1], ".", ms=2.5, color="#009E73", label="ground truth")
        c.axvline(t, color="k", lw=1.2)
        c.set_xlabel("time (s)", fontsize=8); c.set_ylabel("range (m)", fontsize=8); c.tick_params(labelsize=7)
        c.yaxis.set_label_position("right"); c.yaxis.tick_right()
        c.set_title("60 GHz radar power + ground truth", fontsize=9)
        c.legend(loc="upper right", fontsize=7, frameon=False, markerscale=3)
        fig.suptitle("RAVIDATA: per-frame ground truth for a hand-held low-cost 60 GHz radar", fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB").quantize(colors=128, method=Image.MEDIANCUT))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=160, loop=0, optimize=True)
    print(OUT, len(frames), f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
