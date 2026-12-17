"""Shared helpers of the thesis-figure exporters (no text is ever drawn into an image)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .. import common as C


def out() -> Path:
    """results/<run>/paper, or TCC_PAPER_OUT (the figure picker's previews: never the real folder)."""
    d = os.environ.get("TCC_PAPER_OUT")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        return Path(d)
    return C.out_dir("paper")


def to_rgb(a01, cmap="magma_r"):
    """(H, W) values in 0..1 -> (H, W, 3) uint8. Default map: white = low, dark = high (reads on a white page)."""
    import matplotlib
    m = matplotlib.colormaps[cmap](np.clip(np.nan_to_num(a01), 0, 1))[..., :3]
    return (m * 255).astype(np.uint8)


def save_png(name: str, rgb) -> Path:
    """rgb: (H, W, 3 or 4) uint8, row 0 = top. No margins, no text."""
    import cv2
    p = out() / f"{name}.png"
    rgb = np.asarray(rgb)
    code = cv2.COLOR_RGBA2BGRA if rgb.shape[2] == 4 else cv2.COLOR_RGB2BGR
    cv2.imwrite(str(p), cv2.cvtColor(rgb, code))
    _publish(p)
    return p


def save_json(name: str, obj) -> Path:
    """Sidecar of a panel (xlim, ylim, units, overlays in data coordinates) or the series of a native chart."""
    p = out() / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=lambda v: float(v) if np.isscalar(v) else np.asarray(v).tolist()),
                 encoding="utf-8")
    _publish(p)
    return p


def _publish(p: Path):
    """Copy to the thesis repo when TCC_FIGURES points at its figures/data folder."""
    d = os.environ.get("TCC_FIGURES")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, Path(d) / p.name)


def on_time_grid(t_rel, x, dt=None, hold=2.5, fill=0.0):
    """Rows x (n, ...) of frames at times t_rel (s, increasing) -> the same on a uniform time grid 0, dt, 2 dt, ...
    (dt = median frame period). Range-time images must be drawn this way: the radar loses ~10 % of the frames in the
    2D configurations, so one image column per frame drifts up to ~0.5 s against the time axis (and against overlays
    drawn at the frames' real times). Each column takes the nearest frame; columns farther than hold*dt/2 from any
    frame (a gap) get `fill`."""
    t_rel = np.asarray(t_rel, float)
    dt = float(dt or np.median(np.diff(t_rel)))
    grid = np.arange(0.0, t_rel[-1] + dt / 2, dt)
    j = np.clip(np.searchsorted(t_rel, grid), 1, len(t_rel) - 1)
    j = np.where(np.abs(t_rel[j - 1] - grid) <= np.abs(t_rel[j] - grid), j - 1, j)
    out = np.asarray(x)[j].astype(float)
    gap = np.abs(t_rel[j] - grid) > hold * dt / 2
    out[gap] = fill
    return grid, out


def db_over_median(P, lo=3.0, hi=30.0, sl=slice(8, 110)):
    """Power (n, B) -> 0..1: dB over the frame's median, clipped to lo..hi."""
    L = 10 * np.log10(np.maximum(P, 1e-15))
    L = L - np.median(L[:, sl], 1, keepdims=True)
    return np.clip((L - lo) / (hi - lo), 0, 1)


# ------------------------------------------------------------------ analysis-v5 / v6 results (read only)
V5 = os.environ.get("TCC_V5", "analysis-v5")
V6 = os.environ.get("TCC_V6", "analysis-v6")
CONE, TOL = 45, 2                     # the thesis' main labelling setting (cone +-45 deg, +-2 range bins = +-8 cm)
LABELS = ("nothing", "floor_grazing", "floor_steep", "obstacle")


def table(run: str, part: str, name: str):
    """A table of another results folder (results/<run>/<part>/tables/<name>.parquet), read only."""
    import pandas as pd
    p = C.RESULTS / run / part / "tables" / f"{name}.parquet"
    if not p.exists():
        raise SystemExit(f"{p} missing (run make analysis-v5 / analysis-v6 first)")
    return pd.read_parquet(p)


def profile(rec_key: str):
    """The analysis-v6 per-frame map profile of a recording (labels.load_profile)."""
    from .. import labels as LB
    pr = LB.load_profile(f"{V6}/profiles", rec_key)
    if pr is None:
        raise SystemExit(f"no analysis-v6 profile for {rec_key}")
    return pr


def label_of(pr, f, r, cone=CONE, tol=TOL):
    """Labels (one of LABELS, or 'unmapped') of returns at ranges r in frames f, as analysis-v6 does."""
    from .. import labels as LB
    f = np.atleast_1d(np.asarray(f, int)); r = np.atleast_1d(np.asarray(r, float))
    lab = LB._label(pr, cone, tol, f, LB._bins(r))
    names = ("unmapped",) + LABELS
    return [names[int(v) + 1] for v in lab]
