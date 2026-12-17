"""Candidate moments for the figure picker: a few different, good-looking choices per slot, found from the data.

    python -m analysis.paper.candidates <slot> [<slot> ...]      (slots: see slots.SLOTS; 'all' = every slot)

Writes analysis/paper/candidates.json ({slot: [{id, pick, why, stats}]}, plus a hand-written "rating" 0-3 and
"review" after looking at the rendered candidates; kept when the same pick is found again); the picker lists them under
the slot ("Candidates", with the previews rendered into work/picker-candidates/thumbs), so a person makes the final
choice after looking. Rules per slot (thresholds in the code):
  quadro           indoor frame, map covers >= 70 % of the beam, 2-4 returns >= 12 dB, the strongest one an obstacle,
                   nearest obstacle 0.7-3 m, walking 0.25-1.2 m/s, returns >= 0.25 m apart, sharp video frame;
                   both outcomes (nearest obstacle with / without a return) kept.
  visao            for each quadro candidate, the 20 s window around it (instant at 25-75 %) with the most walking,
                   the widest change of the nearest-obstacle range and the best map coverage.
  rotulagem        frame with obstacle + floor / nothing returns, 1-3 separate obstacle intervals, a steep-floor
                   interval, and labels that change with the map of another instant (the shifted baseline).
  cascata_*        20 s windows of the Doppler recordings: walking, the obstacle range changing, and (indoor) label
                   shares and recall close to the take's own average so the window is typical; (outdoor) the
                   self-return band (a 'nothing' return < 0.6 m in most frames) with obstacle returns further out.
  parado           10 s windows of the still takes where the person tag is seen most of the time, its distance spans
                   the room, and the strongest moving return follows the tag distance.
  dados            per take, sharp and bright video frames, with many tags in the still takes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .. import common as C
from . import common as P
from . import picker as PK
from . import slots as S
from .fig_rotulagem import intervals

OUT = Path(__file__).with_name("candidates.json")


def _load():
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def _save(slot, items):
    """Store a slot's candidates; a hand-written rating / review of an identical pick is kept."""
    d = _load()
    old = {json.dumps(c["pick"], sort_keys=True): c for c in d.get(slot, [])}
    for c in items:
        o = old.get(json.dumps(c["pick"], sort_keys=True), {})
        for k in ("rating", "review"):
            if k in o:
                c[k] = o[k]
    d[slot] = items
    OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{slot}: {len(items)} candidates")
    for c in items:
        print("  ", c["id"], json.dumps(c["pick"]), "|", c["why"])


def _recs(takes, only2d=False):
    if not PK.RECS:
        PK.RECS.update(PK.all_recs())
    return [k for k, r in PK.RECS.items() if r.take in takes and (r.is2d or not only2d)]


def _per_frame(key):
    """Per frame: list of (r, snr, label) returns >= 12 dB (+ zero-Doppler flag)."""
    Rt = PK.returns_table()
    q = Rt[Rt.rec == key]
    n = PK.meta(key)["n"]
    out = [[] for _ in range(n)]
    zd = q["zero_doppler"].to_numpy() if "zero_doppler" in q else np.zeros(len(q))
    for f, r, s, l, z in zip(q.f.to_numpy(), q.r.to_numpy(), q.snr_db.to_numpy(), q[f"label_{P.CONE}"].to_numpy(), zd):
        out[int(f)].append((float(r), float(s), str(l), bool(z) if z == z else False))
    return out


def _arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def _sharp(take, vts):
    """Laplacian variance (sharpness) and mean brightness of the video at the given video times."""
    import cv2
    cap = cv2.VideoCapture(str(C.DATA / "takes" / take / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    res = []
    for vt in vts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(vt * fps)))
        ok, fr = cap.read()
        if not ok:
            res.append((0.0, 0.0)); continue
        g = cv2.cvtColor(cv2.resize(fr, (640, int(fr.shape[0] * 640 / fr.shape[1]))), cv2.COLOR_BGR2GRAY)
        res.append((float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean())))
    return res


def _spread(cands, key_t, min_gap, n, per_rec=None):
    """Greedy: best score first, at least min_gap s from any chosen one of the same recording."""
    out, cnt = [], {}
    for c in sorted(cands, key=lambda c: -c["score"]):
        rec, t = c["pick"]["rec"], key_t(c)
        if any(o["pick"]["rec"] == rec and abs(key_t(o) - t) < min_gap for o in out):
            continue
        if per_rec and cnt.get(rec, 0) >= per_rec:
            continue
        out.append(c); cnt[rec] = cnt.get(rec, 0) + 1
        if len(out) >= n:
            break
    return out


def _short(key):
    return key.split("/")[1].split("_tcc")[0] + (" 2D" if "2d" in key else " 1D")


# ------------------------------------------------------------------------------------------------ frame slots
def quadro(n=6):
    cands = []
    for key in _recs(["indoor_course"]):
        m = PK.meta(key); pr = PK.profile(key)
        if pr is None:
            continue
        D = pr[P.CONE]; valid = pr["valid"]; t = _arr(m["t"]); sp = _arr(m.get("speed", [None] * m["n"]))
        rets = _per_frame(key)
        dt = np.median(np.diff(t))
        k5 = max(1, int(round(5 / dt)))
        walk = np.convolve(np.nan_to_num(sp) > 0.4, np.ones(2 * k5 + 1) / (2 * k5 + 1), "same")   # walking share +-5 s
        for f in range(m["n"]):
            rr = rets[f]
            no, cov = D["near_obs"][f], D["cover"][f]
            if t[f] < 5 or t[f] > t[-1] - 5 or walk[f] < 0.5:
                continue
            if not valid[f] or cov < 0.7 or not 2 <= len(rr) <= 4 or not (0.7 <= no <= 3.0):
                continue
            if not (0.25 <= sp[f] <= 1.2):
                continue
            best = max(rr, key=lambda x: x[1])
            if best[2] != "obstacle":
                continue
            rs = sorted(x[0] for x in rr)
            if min(np.diff(rs)) < 0.25:
                continue
            labs = {x[2] for x in rr}
            found = any(abs(x[0] - no) <= P.TOL * C.BIN_M + 1e-9 for x in rr)
            score = cov + 0.5 * ("floor_steep" in labs or "floor_grazing" in labs) + 0.3 * min(best[1] - 12, 12) / 12 \
                + 0.2 * ("nothing" in labs)
            cands.append(dict(pick=dict(rec=key, t=round(float(t[f]), 3), f=int(f)), score=score,
                              stats=dict(returns=len(rr), labels=sorted(labs), near_obs=round(float(no), 2),
                                         found=bool(found), cover=round(float(cov), 2), speed=round(float(sp[f]), 2),
                                         max_snr=round(best[1], 1))))
    # sharpness of the video at the 60 best (spread a little first)
    pre = _spread(cands, lambda c: c["pick"]["t"], 4.0, 60)
    for key in {c["pick"]["rec"] for c in pre}:
        m = PK.meta(key); grp = [c for c in pre if c["pick"]["rec"] == key]
        sh = _sharp(m["take"], [m["video_t0"] + c["pick"]["t"] * m["video_rate"] for c in grp])
        for c, (lv, br) in zip(grp, sh):
            c["stats"]["sharp"] = round(lv); c["stats"]["bright"] = round(br)
    good = [c for c in pre if c["stats"].get("sharp", 0) > 0]
    med = np.median([c["stats"]["sharp"] for c in good]) if good else 1
    for c in good:
        c["score"] += 0.6 * min(c["stats"]["sharp"] / med, 1.5)
    chosen = _spread([c for c in good if c["stats"]["found"]], lambda c: c["pick"]["t"], 12, n // 2, per_rec=1) + \
        _spread([c for c in good if not c["stats"]["found"]], lambda c: c["pick"]["t"], 12, n - n // 2, per_rec=1)
    chosen.sort(key=lambda c: (c["pick"]["rec"], c["pick"]["t"]))
    items = []
    for i, c in enumerate(chosen, 1):
        s = c["stats"]
        why = (f"{_short(c['pick']['rec'])} t {c['pick']['t']:.1f} s: {s['returns']} returns ({', '.join(s['labels'])}), "
               f"nearest obstacle {s['near_obs']} m {'WITH' if s['found'] else 'without'} a return, map {int(s['cover'] * 100)} %, "
               f"{s['speed']} m/s, video sharpness {s['sharp']}")
        items.append(dict(id=f"Q{i}", pick=c["pick"], why=why, stats=s))
    _save("quadro", items)


def visao():
    qs = _load().get("quadro") or []
    if not qs:
        raise SystemExit("run the quadro candidates first")
    items = []
    for q in qs:
        key, tq = q["pick"]["rec"], q["pick"]["t"]
        m = PK.meta(key); t = _arr(m["t"]); sp = _arr(m.get("speed", [None] * m["n"]))
        no = _arr(m["near_obs"]); cov = _arr(m["cover"])
        best = None
        for a in np.arange(max(0, tq - 15), min(tq - 5, m["duration"] - 20) + 0.01, 0.5):
            w = (t >= a) & (t < a + 20)
            walk = np.nanmean(sp[w] > 0.4); x = no[w][np.isfinite(no[w]) & (no[w] < 4)]
            span = np.subtract(*np.percentile(x, [95, 5])) if len(x) > 20 else 0
            sc = walk + 0.5 * min(span, 2.5) / 2.5 + np.nanmean(cov[w])
            if best is None or sc > best[0]:
                best = (sc, a, walk, span, np.nanmean(cov[w]))
        if best is None:
            continue
        sc, a, walk, span, cv = best
        items.append(dict(id=f"V{q['id'][1:]}", pick=dict(rec=key, start=round(float(a), 1), dur=20.0),
                          why=f"around {q['id']} ({_short(key)} {a:.1f}-{a + 20:.1f} s): walking {int(walk * 100)} %, "
                              f"nearest obstacle range changes {span:.1f} m, map {int(cv * 100)} %",
                          stats=dict(walking=round(float(walk), 2), span=round(float(span), 2), cover=round(float(cv), 2),
                                     pairs_with=q["id"])))
    _save("visao", items)


def rotulagem(n=6):
    cands = []
    for key in _recs(C.CARRIED):
        m = PK.meta(key); pr = PK.profile(key)
        if pr is None:
            continue
        D = pr[P.CONE]; valid = pr["valid"]; t = _arr(m["t"]); nfr = len(valid)
        rets = _per_frame(key)
        pre = []
        for f in range(m["n"]):
            rr = rets[f]
            if t[f] < 5 or t[f] > t[-1] - 5:
                continue
            if not valid[f] or D["cover"][f] < 0.75 or not 2 <= len(rr) <= 5:
                continue
            labs = {x[2] for x in rr}
            if "obstacle" not in labs or not (labs & {"nothing", "floor_steep", "floor_grazing"}):
                continue
            ob = [iv for iv in intervals(D["obs"][f], P.TOL) if iv[0] < 4.2]
            fs = intervals(D["fs"][f] & ~D["obs"][f], P.TOL)
            if not 1 <= len(ob) <= 3 or not fs:
                continue
            if len(ob) > 1 and min(b[0] - a[1] for a, b in zip(ob, ob[1:])) < 0.3:
                continue
            pre.append((f, rr, labs, ob))
        if not pre:
            continue
        fo = [(f + nfr // 2) % nfr for f, *_ in pre]
        allr = [x[0] for _, rr, _, _ in pre for x in rr]
        allf = [o for o, (_, rr, _, _) in zip(fo, pre) for _ in rr]
        other = P.label_of(pr, allf, allr)
        k = 0
        for (f, rr, labs, ob) in pre:
            oth = other[k: k + len(rr)]; k += len(rr)
            ch = sum(1 for x, o in zip(rr, oth) if (x[2] == "obstacle") != (o == "obstacle"))
            if ch == 0:
                continue
            score = len(labs) + 0.5 * min(ch, 3) + float(D["cover"][f]) - 0.2 * abs(len(ob) - 2)
            cands.append(dict(pick=dict(rec=key, t=round(float(t[f]), 3), f=int(f)), score=score,
                              stats=dict(returns=len(rr), labels=sorted(labs), obstacle_intervals=len(ob), changed=ch,
                                         cover=round(float(D["cover"][f]), 2))))
    chosen = _spread([c for c in cands if c["pick"]["rec"].startswith("indoor")], lambda c: c["pick"]["t"], 10, n // 2) + \
        _spread([c for c in cands if c["pick"]["rec"].startswith("outdoor")], lambda c: c["pick"]["t"], 10, n - n // 2)
    items = []
    for i, c in enumerate(chosen, 1):
        s = c["stats"]
        items.append(dict(id=f"L{i}", pick=c["pick"], stats=s,
                          why=f"{c['pick']['rec'].split('_')[0]} {_short(c['pick']['rec'])} f {c['pick']['f']}: {s['returns']} returns "
                              f"({', '.join(s['labels'])}), {s['obstacle_intervals']} obstacle interval(s), {s['changed']} "
                              f"label(s) change with the other instant's map, map {int(s['cover'] * 100)} %"))
    _save("rotulagem", items)


# ------------------------------------------------------------------------------------------------ windows
def _window_feats(key, dur=20.0, step=1.0):
    m = PK.meta(key); t = _arr(m["t"]); sp = _arr(m.get("speed", [None] * m["n"]))
    no = _arr(m["near_obs"]); cov = _arr(m["cover"]); rets = _per_frame(key)
    tol = P.TOL * C.BIN_M + 1e-9
    found = np.array([np.isfinite(no[f]) and no[f] <= 3 and any(abs(x[0] - no[f]) <= tol for x in rets[f]) for f in range(m["n"])])
    near3 = np.isfinite(no) & (no <= 3)
    selfb = np.array([any(x[2] == "nothing" and x[0] < 0.6 for x in rr) for rr in rets])
    far_ob = np.array([any(x[2] == "obstacle" and x[0] > 1.0 for x in rr) for rr in rets])
    lab = [x[2] for rr in rets for x in rr]; lf = np.array([f for f, rr in enumerate(rets) for _ in rr])
    lab = np.array(lab)
    tot = dict(obstacle=np.mean(lab == "obstacle"), nothing=np.mean(lab == "nothing"), recall=found.sum() / max(near3.sum(), 1))
    out = []
    for a in np.arange(0, m["duration"] - dur, step):
        w = (t >= a) & (t < a + dur)
        fw = np.flatnonzero(w)
        lw = lab[(lf >= fw[0]) & (lf <= fw[-1])]
        if len(lw) < 30:
            continue
        x = no[w][np.isfinite(no[w]) & (no[w] < 4)]
        out.append(dict(start=float(a), walk=float(np.nanmean(sp[w] > 0.4)),
                        span=float(np.subtract(*np.percentile(x, [95, 5]))) if len(x) > 20 else 0.0,
                        cover=float(np.nanmean(cov[w])), obstacle=float(np.mean(lw == "obstacle")),
                        nothing=float(np.mean(lw == "nothing")), floor=float(np.mean(np.char.startswith(lw.astype(str), "floor"))),
                        recall=float(found[w].sum() / max(near3[w].sum(), 1)), self=float(selfb[w].mean()),
                        far_obstacle=float(far_ob[w].mean()), per_frame=len(lw) / w.sum()))
    return out, tot


def _cascata(slot, take, n=5):
    cands, tots = [], {}
    for key in _recs([take], only2d=True):
        feats, tot = _window_feats(key)
        tots[key] = tot
        for w in feats:
            if w["walk"] < 0.5:
                continue
            if take == "indoor_course":
                sc = w["walk"] + 0.5 * min(w["span"], 2.5) / 2.5 + w["cover"] - 2 * abs(w["obstacle"] - tot["obstacle"]) \
                    - abs(w["recall"] - tot["recall"])
            else:
                sc = w["walk"] + 2 * w["self"] + 0.5 * w["far_obstacle"] + 0.5 * w["cover"] - abs(w["obstacle"] - tot["obstacle"])
            cands.append(dict(pick=dict(rec=key, start=round(w["start"], 1), dur=20.0), score=sc, stats=w))
    chosen = _spread(cands, lambda c: c["pick"]["start"], 15, n, per_rec=3)
    chosen.sort(key=lambda c: (c["pick"]["rec"], c["pick"]["start"]))
    items = []
    for i, c in enumerate(chosen, 1):
        s = c["stats"]; tot = tots[c["pick"]["rec"]]; a = c["pick"]["start"]
        why = (f"{_short(c['pick']['rec'])} {a:.0f}-{a + 20:.0f} s: walking {int(s['walk'] * 100)} %, obstacle "
               f"{int(s['obstacle'] * 100)} % (recording {int(tot['obstacle'] * 100)} %), nothing {int(s['nothing'] * 100)} %, "
               f"nearest found {int(s['recall'] * 100)} % (recording {int(tot['recall'] * 100)} %)")
        if take != "indoor_course":
            why += f", floor {int(s['floor'] * 100)} %, a self-return (< 0.6 m) in {int(s['self'] * 100)} % of frames"
        else:
            why += f", nearest-obstacle range changes {s['span']:.1f} m"
        items.append(dict(id=f"{'I' if take == 'indoor_course' else 'O'}{i}", pick=c["pick"], why=why,
                          stats={k: round(v, 2) for k, v in s.items()}))
    _save(slot, items)


def cascata_interna():
    _cascata("cascata_interna", "indoor_course")


def cascata_externa():
    _cascata("cascata_externa", "outdoor_course")


def parado(n=6):
    T = PK.tags_table()
    cands = []
    for key in _recs(C.STATIC):
        rec = PK.RECS[key]
        rd, rng, keep = PK.radar(key)
        L = PK.power(key, "moving")
        use = (rng >= 0.3) & (rng <= 4.5)
        peak = rng[use][np.argmax(L[:, use], 1)]
        t = rd.t - rd.t[0]
        g = T[(T["take"] == rec.take) & (T.kind == "person") & (T.t_host >= rd.t[0]) & (T.t_host <= rd.t[-1]) & (T.reproj_px < 2)]
        if len(g) < 20:
            continue
        tg = g.t_host.to_numpy() - rd.t[0]
        dg = np.sqrt(g.tx ** 2 + g.ty ** 2 + g.tz ** 2).to_numpy()
        o = np.argsort(tg); tg, dg = tg[o], dg[o]
        for a in np.arange(0, t[-1] - 10, 0.5):
            s = (tg >= a) & (tg < a + 10)
            if s.sum() < 10:
                continue
            bins = np.unique(((tg[s] - a) // 0.5).astype(int))
            cover = len(bins) / 20
            span = float(np.ptp(dg[s]))
            fi = np.searchsorted(t, tg[s]).clip(0, len(t) - 1)
            agree = float(np.mean(np.abs(peak[fi] - dg[s]) < 0.2))
            sc = cover + agree + min(span, 2.5) / 2.5
            cands.append(dict(pick=dict(rec=key, start=round(float(a), 1), dur=10.0), score=sc,
                              stats=dict(tag_cover=round(cover, 2), agree=round(agree, 2), span=round(span, 2),
                                         dist=[round(float(dg[s].min()), 2), round(float(dg[s].max()), 2)])))
    chosen = _spread(cands, lambda c: c["pick"]["start"], 12, n, per_rec=1)
    items = []
    for i, c in enumerate(chosen, 1):
        s = c["stats"]; a = c["pick"]["start"]
        items.append(dict(id=f"P{i}", pick=c["pick"], stats=s,
                          why=f"{c['pick']['rec'].split('/')[0]} {_short(c['pick']['rec'])} {a:.1f}-{a + 10:.1f} s: person tag seen "
                              f"in {int(s['tag_cover'] * 100)} % of the window, {s['dist'][0]}-{s['dist'][1]} m, the strongest "
                              f"moving return within 20 cm of the tag in {int(s['agree'] * 100)} % of the sightings"))
    _save("parado", items)


def dados(takes=None, per_take=3, every_s=2.0):
    import cv2
    T = PK.tags_table()
    cur = S.current("dados")
    takes = takes or C.TAKES
    items = [c for c in _load().get("dados", []) if c["take"] not in takes]
    for take in takes:
        cap = cv2.VideoCapture(str(C.DATA / "takes" / take / "video.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        dur = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps
        rows = []
        for v in np.arange(5.0, dur - 5, every_s):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(v * fps)))
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(cv2.resize(fr, (480, int(fr.shape[0] * 480 / fr.shape[1]))), cv2.COLOR_BGR2GRAY)
            rows.append((float(v), float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean())))
        vt = np.array([r[0] for r in rows]); lv = np.array([r[1] for r in rows]); br = np.array([r[2] for r in rows])
        tt = T[T["take"] == take]
        ntag = np.array([tt[np.abs(tt.t_video - v) < 0.2].id.nunique() for v in vt])
        person = np.array([bool(((np.abs(tt.t_video - v) < 0.2) & (tt.kind == "person")).any()) for v in vt])
        ok = (br > 60) & (br < 200)
        sc = np.where(ok, np.minimum(lv / np.median(lv), 2) + (0.25 * np.minimum(ntag, 6) if take in C.STATIC else 0)
                      + 0.5 * person, -9)
        chosen = []
        for i in np.argsort(-sc):
            if sc[i] < 0 or any(abs(vt[i] - vt[j]) < 30 for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) >= per_take:
                break
        tag = {"pilot_chairs": "PC", "static_pass1": "S1", "static_pass2": "S2", "indoor_course": "IN",
               "outdoor_course": "OUT"}[take]
        for n_, i in enumerate(sorted(chosen, key=lambda i: vt[i]), 1):
            items.append(dict(id=f"{tag}-{n_}", pick={take: round(float(vt[i]), 1)}, take=take,
                              stats=dict(sharp=round(lv[i]), bright=round(br[i]), tags=int(ntag[i]), person=bool(person[i])),
                              why=f"{take} {vt[i]:.0f} s: sharpness {lv[i]:.0f} (take median {np.median(lv):.0f}), "
                                  f"{int(ntag[i])} tag(s){', person tag' if person[i] else ''}"))
        if take in cur:
            items.append(dict(id=f"{tag}-now", pick={take: float(cur[take])}, take=take, stats={},
                              why=f"{take} {float(cur[take]):.0f} s: the frame in the current figure"))
    order = {t: i for i, t in enumerate(C.TAKES)}
    _save("dados", sorted(items, key=lambda c: (order[c["take"]], c["id"])))


SLOT_FUN = dict(quadro=quadro, visao=visao, rotulagem=rotulagem, cascata_interna=cascata_interna,
                cascata_externa=cascata_externa, parado=parado, dados=dados)


def main(argv=None):
    if not PK.RECS:
        PK.RECS.update(PK.all_recs())
    names = (argv if argv is not None else sys.argv[1:]) or ["all"]
    if names == ["all"]:
        names = list(SLOT_FUN)
    for s in names:
        if s.startswith("dados:"):
            dados(takes=s[6:].split(","))
        else:
            SLOT_FUN[s]()


if __name__ == "__main__":
    main()
