"""The moments shown in the thesis figures ("slots") and the picks file that fixes them.

Each figure that shows a particular instant or stretch of a recording reads its choice from `analysis/paper/picks.json`
(written by the figure picker: `make figure-picker`); without a pick, the default below is used. The thesis build
(`make paper-figures`) and the picker's preview both go through `args()`, so what the picker previews is what the
build draws.

picks.json: {"version": 1, "picks": {slot: {...}}, "history": [every saved pick, oldest first]}
  frame slots:  {"rec": "<take>/<recording>", "t": s after the recording's first radar frame, "f": frame index, ...}
  window slots: {"rec": ..., "start": s after the first radar frame, "dur": s, ...}
  video slot (dados): {"<take>": video seconds, ...}
  every pick also keeps "note" (free text) and "saved" (time)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .. import common as C

PICKS = Path(os.environ.get("TCC_PICKS", Path(__file__).with_name("picks.json")))

# name, figure(s) it decides, kind, which takes / recordings, default
SLOTS = {
    "quadro": dict(
        title="One radar frame (moving)", figures=["5-4_quadro_interno", "4-4_visao_geral"],
        kind="frame", takes=C.CARRIED, only2d=False,
        hint="Fig. 5.4, and the instant of Figs. 4.4 / 1.1: clear returns, the nearest obstacle visible in the camera, "
             "the floor in the beam.",
        default=dict(rec="indoor_course/01_D1_tcc-1d-40mm", t=30.0)),
    "cfar": dict(
        title="CFAR example frame", figures=["2-6_cfar"], kind="frame", takes=C.CARRIED, only2d=False,
        hint="Fig. 2.6b: one real power profile with the CA-CFAR threshold; clear peaks over a flat noise floor.",
        default=dict(rec="indoor_course/01_D1_tcc-1d-40mm", t=30.0)),
    "visao": dict(
        title="Overview window (20 s)", figures=["4-4_visao_geral"], kind="window", dur=20.0,
        takes=C.CARRIED, only2d=False,
        hint="Range-time panel of Figs. 4.4 and 1.1; should contain the 'quadro' instant (dashed line).",
        default=dict(rec="indoor_course/01_D1_tcc-1d-40mm", start=20.0, dur=20.0)),
    "rotulagem": dict(
        title="Labelling frame", figures=["4-5_rotulagem"], kind="frame", takes=C.CARRIED, only2d=False,
        hint="Fig. 4.5: few obstacles in the beam, returns on obstacle / floor / nothing, and a clear change with the "
             "map of another instant.",
        default=dict(rec="outdoor_course/01_D2_tcc-1d-40mm", f=2753)),
    "cascata_interna": dict(
        title="Indoor walk (20 s)", figures=["5-5_cascatas"], kind="window", dur=20.0,
        takes=["indoor_course"], only2d=True,
        hint="Fig. 5.5 (and the 'moving' panel of Fig. 1.1): walking (speed > 0), obstacles coming closer.",
        default=dict(rec="indoor_course/03_D1_tcc-2d-40mm", start=10.0, dur=20.0)),
    "cascata_externa": dict(
        title="Outdoor walk (20 s)", figures=["5-5_cascatas"], kind="window", dur=20.0,
        takes=["outdoor_course"], only2d=True,
        hint="Fig. 5.6: walking, with the nearest obstacle and the strongest reflectors visible.",
        default=dict(rec="outdoor_course/03_D2_tcc-2d-40mm", start=20.0, dur=20.0)),
    "parado": dict(
        title="Still radar (10 s)", figures=["5-3_radar_parado"], kind="window", dur=10.0, takes=C.STATIC,
        only2d=False, mode="moving",
        hint="Fig. 5.3: the tagged person walking in front of the still radar (no pick = the stretch with the most tag "
             "sightings).",
        default=dict(rec="static_pass2/07_S2_tcc-1d-40mm", start=None, dur=10.0)),
    "dados": dict(
        title="One video frame per take", figures=["4-2_dados"], kind="video", takes=C.TAKES,
        hint="Fig. 4.2: a representative video frame of each take.",
        default=dict(pilot_chairs=51.0, static_pass1=243.0, static_pass2=116.0, indoor_course=95.0,
                     outdoor_course=203.0)),
}


def load(path: Path | None = None) -> dict:
    p = Path(path or PICKS)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return dict(version=1, picks={}, history=[])


def save_pick(slot: str, pick: dict, path: Path | None = None) -> dict:
    """Store a pick (replaces the slot's current one, appends to the history). Returns the stored pick."""
    if slot not in SLOTS:
        raise KeyError(slot)
    p = Path(path or PICKS)
    d = load(p)
    pick = dict(pick, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    d["picks"][slot] = pick
    d["history"].append(dict(slot=slot) | pick)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)
    return pick


def current(slot: str, picks: dict | None = None) -> dict:
    """The slot's pick, or its default."""
    d = (picks if picks is not None else load())["picks"]
    return dict(SLOTS[slot]["default"]) | dict(d.get(slot, {}))


def _rec(key: str):
    take = key.split("/")[0]
    recs = C.recordings(take)
    i = next(i for i, r in enumerate(recs) if r.key == key)
    return take, i, recs[i]


def _frame_t(pk: dict, rec) -> tuple[int, float]:
    """(frame index, s after the first radar frame) of a frame pick given by f or by t."""
    import numpy as np
    t = C.radar_times(rec)
    if pk.get("f") is not None:
        f = int(pk["f"])
    else:
        f = int(np.argmin(np.abs(t - (t[0] + float(pk.get("t", 0.0))))))
    return f, float(t[f] - t[0])


def args(slot: str, picks: dict | None = None) -> dict:
    """Keyword arguments of the slot's exporter (fig_quadro, fig_cascata, fig_rotulagem, fig_estatico, f03_dados)."""
    pk = current(slot, picks)
    if slot == "dados":
        return dict(frame_at={t: float(pk[t]) for t in C.TAKES if t in pk})
    take, i, rec = _rec(pk["rec"])
    if slot in ("quadro", "cfar"):
        f, t = _frame_t(pk, rec)
        return dict(take=take, rec_i=i, t_rel=t, name="fq" if slot == "quadro" else "fcf")
    if slot == "rotulagem":
        f, t = _frame_t(pk, rec)
        return dict(take=take, rec_i=i, frame=f)
    if slot == "parado":
        return dict(rec_key=rec.key, start=pk.get("start"), dur=float(pk.get("dur", 10.0)))
    names = dict(visao="fh", cascata_interna="fc", cascata_externa="fco")
    return dict(take=take, rec_i=i, start=float(pk["start"]), dur=float(pk.get("dur", SLOTS[slot]["dur"])),
                name=names[slot])
