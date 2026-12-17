"""A learned obstacle detector for the radar, trained with the phone-made ground truth ("the phone teaches the radar").

Three steps (make detector-data / detector-train / detector-validate):

  export     per carried recording: the range profile of every frame (dB over the frame's median, the same front end
             as the classical detectors: Doppler summed, receivers averaged), the ground-truth profile of the analysis-v6
             labels (obstacle first surfaces in the +-45 deg cone, per 4 cm bin) and the detections of the classical
             baselines (12 dB threshold, CA-CFAR) -> results/analysis-v6/detector/data/<rec>.npz
             needs the analysis environment (make data-analysis), not torch
  train      a small 1D convolutional network over range answers "how far is the nearest obstacle?". Input: the last
             K range profiles (causal) and the range itself; output: a probability per range bin (the nearest obstacle
             of the beam is here) plus one for "no obstacle up to 4.1 m". Target: the thesis' nearest obstacle (first
             surface above the floor in the +-45 deg cone). Two cross-validation schemes, each recording predicted once
             by a model that never saw it:
               pass   test one pass of a route, train on the other five recordings (same routes, other passes)
               env    train on one environment (indoor / outdoor), test on the other (scene never seen)
             -> results/analysis-v6/detector/pred_<scheme>.npz (+ weights). Needs torch only (CPU, minutes)
  validate   the network's answer (one return per frame at the most probable bin) is labelled and scored exactly
             as the returns of the classical detectors in the thesis (analysis/labels.py: precision, map of another
             moment, lift, nearest-obstacle recall, frame alarms, 95 % block bootstrap), next to the nearest return
             of the 6 / 12 / 18 dB thresholds and of CA-CFAR on the same frames -> results/analysis-v6/detector/DETECTOR.md + detector_scores.csv

    python -m analysis.detector export | train [--scheme pass env] [--epochs 25] | validate [--thr 0.5]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis-v6" / "detector"
PROF_RUN = "analysis-v6/profiles"
K_FRAMES = 8              # frames of history given to the network (causal)
CONE, TOL = 45, 2         # the thesis' main cone and tolerance (+-2 bins = +-8 cm)
DB_LO, DB_HI = -5.0, 35.0
SCHEMES = ("pass", "env")
CARRIED = ("indoor_course", "outdoor_course")
BASELINES = {"raw6": "limiar 6 dB", "raw12": "limiar 12 dB", "raw18": "limiar 18 dB", "ca_cfar": "CA-CFAR"}


# ----------------------------------------------------------------------------------------------------------- export
def export():
    from . import common as C
    from . import geometry as G
    from . import labels as L
    from . import pipeline as PL
    from .radar import features
    d_out = OUT / "data"
    d_out.mkdir(parents=True, exist_ok=True)
    for take in CARRIED:
        for rec in C.recordings(take):
            prof = L.load_profile(PROF_RUN, rec.key)
            if prof is None:
                C.log(f"  {rec.key}: no ground-truth profile ({PROF_RUN}), skipped")
                continue
            F = features(rec)
            n = min(F.n, len(prof["valid"]))
            X = 10 * np.log10(np.maximum(F.P[:n], 1e-30) / np.maximum(F.noise[:n, None], 1e-30))
            lb = L._bins(F.r)                                   # network column -> label bin (4 cm)
            use = (F.r >= G.R_MIN) & (F.r <= G.R_MAX)
            D = prof[CONE]
            base = {}
            for name, fam, prm in (("raw6", "thr", {"k_db": 6.0}), ("raw12", "thr", {"k_db": 12.0}),
                                    ("raw18", "thr", {"k_db": 18.0}), ("ca_cfar", "ca_cfar", {})):
                d, _, _ = PL.detect(rec, fam, prm, None)
                keep = d["f"] < n
                base[f"{name}_f"], base[f"{name}_r"] = d["f"][keep].astype(np.int32), d["r"][keep].astype(np.float32)
            np.savez_compressed(
                d_out / (rec.key.replace("/", "__") + ".npz"),
                key=rec.key, take=take, config=rec.config, t=prof["t"][:n], r=F.r.astype(np.float32),
                X=X.astype(np.float16), lb=lb.astype(np.int16), use=use,
                valid=prof["valid"][:n], obs=np.packbits(D["obs"][:n], axis=1), fs=np.packbits(D["fs"][:n], axis=1),
                fg=np.packbits(D["fg"][:n], axis=1), cover=D["cover"][:n], near_obs=D["near_obs"][:n],
                near_floor=D["near_floor"][:n], **base)
            C.log(f"  {rec.key}: {n} frames, {int(prof['valid'][:n].sum())} with ground truth")


def load_data():
    recs = []
    for p in sorted((OUT / "data").glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        for k in ("obs", "fs", "fg"):
            d[k] = np.unpackbits(d[k], axis=1, count=128).astype(bool)
        d["key"], d["take"], d["config"] = str(d["key"]), str(d["take"]), str(d["config"])
        d["X"] = d["X"].astype(np.float32)
        recs.append(d)
    if not recs:
        raise SystemExit(f"no data in {OUT / 'data'}: run `make detector-data` first")
    return recs


# ------------------------------------------------------------------------------------------------------ the network
def _inputs(d):
    """(n, K + 1, B): the last K profiles (scaled, oldest first; the first frames repeat frame 0) + the range."""
    X = (np.clip(d["X"], DB_LO, DB_HI) - DB_LO) / (DB_HI - DB_LO)
    n, B = X.shape
    idx = np.clip(np.arange(n)[:, None] - np.arange(K_FRAMES)[::-1][None], 0, n - 1)
    rr = np.broadcast_to((d["r"] / 4.1).astype(np.float32), (n, 1, B))
    return np.concatenate([X[idx], rr], 1).astype(np.float32)


def _targets(d):
    """Per frame: a distribution over the B range columns + 'none' -- the nearest obstacle of the beam (the thesis'
    nearest obstacle, +-45 deg cone) within the usable range, spread over +-1 bin, or 'none' when there is no obstacle
    up to 4.1 m. Frames without ground truth are dropped by the caller."""
    r = d["r"]
    n, B = len(d["near_obs"]), len(r)
    T = np.zeros((n, B + 1), np.float32)
    no = d["near_obs"]
    has = np.isfinite(no) & (no <= r[d["use"]].max())
    j = np.argmin(np.abs(r[None, :] - np.nan_to_num(no, nan=-9)[:, None]), 1)
    rows = np.flatnonzero(has)
    for dj, w in ((-1, 0.25), (0, 0.5), (1, 0.25)):
        T[rows, np.clip(j[rows] + dj, 0, B - 1)] += w
    T[~has, B] = 1.0
    return T


def _net(c_in):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        """1D CNN over range. Output (N, B + 1): one logit per range bin ('the nearest obstacle is here') and one for
        'no obstacle in range' (from the pooled features)."""
        def __init__(self):
            super().__init__()
            def blk(a, b, dil):
                return [nn.Conv1d(a, b, 5, padding=2 * dil, dilation=dil), nn.BatchNorm1d(b), nn.ReLU()]
            self.body = nn.Sequential(*blk(c_in, 32, 1), *blk(32, 32, 2), *blk(32, 64, 4), *blk(64, 64, 8),
                                      nn.Dropout(0.1))
            self.head = nn.Conv1d(64, 1, 1)
            self.none = nn.Linear(64, 1)

        def forward(self, x):
            h = self.body(x)
            return torch.cat([self.head(h)[:, 0], self.none(h.mean(2))], 1)
    return Net()


def _fit(train, epochs, seed, log):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xs, Ts = [], []
    for d in train:
        ok = np.flatnonzero(d["valid"])
        Xs.append(_inputs(d)[ok]); Ts.append(_targets(d)[ok])
    X, T = torch.from_numpy(np.concatenate(Xs)), torch.from_numpy(np.concatenate(Ts))
    use = torch.from_numpy(np.r_[train[0]["use"], True])
    net = _net(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            xb = X[b]
            if np.random.rand() < 0.5:                      # gain jitter: the absolute level varies per scene
                xb = xb.clone(); xb[:, :-1] = (xb[:, :-1] + 0.05 * torch.randn(len(b), 1, 1)).clamp(0, 1)
            logit = net(xb).masked_fill(~use, -1e4)
            loss = -(T[b] * torch.log_softmax(logit, 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        sched.step()
        if ep == 0 or (ep + 1) % 5 == 0:
            log(f"      epoch {ep + 1:3d}/{epochs}  loss {tot / n:.4f}")
    return net


def _predict(net, d):
    import torch
    net.eval()
    with torch.no_grad():
        X = torch.from_numpy(_inputs(d))
        use = torch.from_numpy(np.r_[d["use"], True])
        p = torch.cat([torch.softmax(net(X[i:i + 1024]).masked_fill(~use, -1e4), 1) for i in range(0, len(X), 1024)])
    return p.numpy().astype(np.float16)


def folds(recs, scheme):
    if scheme == "pass":
        return [(f"test {d['key']}", [i for i in range(len(recs)) if i != j], [j]) for j, d in enumerate(recs)]
    if scheme == "env":
        idx = {t: [i for i, d in enumerate(recs) if d["take"] == t] for t in CARRIED}
        return [(f"train {a} -> test {b}", idx[a], idx[b]) for a, b in (CARRIED, CARRIED[::-1])]
    raise ValueError(scheme)


def train(schemes=SCHEMES, epochs=25, seed=0):
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    recs = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    for scheme in schemes:
        log(f"scheme {scheme}")
        pred = {}
        for name, tr, te in folds(recs, scheme):
            log(f"  fold {name}: train {len(tr)} recordings, test {len(te)}")
            net = _fit([recs[i] for i in tr], epochs, seed, log)
            for j in te:
                pred[recs[j]["key"]] = _predict(net, recs[j])
            torch.save(net.state_dict(), OUT / f"weights_{scheme}_{name.split()[-1].replace('/', '__')}.pt")
        np.savez_compressed(OUT / f"pred_{scheme}.npz", **{k.replace("/", "__"): v for k, v in pred.items()})
        log(f"  -> {OUT / f'pred_{scheme}.npz'}")
    (OUT / "train.json").write_text(json.dumps(dict(schemes=list(schemes), epochs=epochs, seed=seed, k_frames=K_FRAMES,
                                                    cone=CONE, tol_bins=TOL), indent=1))


# ------------------------------------------------------------------------------------------------------- validation
def detections(p, d, thr):
    """The network's answer per frame: one return at the most probable range bin, kept when the probability mass
    within +-1 bin of it reaches thr (thr = 0 keeps every frame whose answer is not 'none')."""
    p = p.astype(np.float32)
    pb, pnone = p[:, :-1], p[:, -1]
    j = np.argmax(pb, 1)
    k = np.arange(len(p))
    mass = pb[k, j] + pb[k, np.clip(j - 1, 0, pb.shape[1] - 1)] + pb[k, np.clip(j + 1, 0, pb.shape[1] - 1)]
    keep = (mass >= thr) & (mass > pnone)
    return dict(f=k[keep], r=d["r"][j[keep]])


def nearest_only(f, r):
    """The nearest return of each frame (a detector used as an obstacle-distance sensor)."""
    if not len(f):
        return dict(f=f, r=r)
    o = np.lexsort((r, f))
    f, r = f[o], r[o]
    first = np.r_[True, f[1:] != f[:-1]]
    return dict(f=f[first], r=r[first])


def _prof(d):
    return {"valid": d["valid"], "t": d["t"],
            CONE: {k: d[k] for k in ("obs", "fs", "fg", "cover", "near_obs", "near_floor")}}


def _score(recs, dets, seed=0):
    from . import labels as L
    rng = np.random.default_rng(seed)
    cs, ts = [], []
    for d, det in zip(recs, dets):
        cs.append(L.frame_counts(_prof(d), det, CONE, TOL))
        ts.append(d["t"])
    c = L._cat(cs) if len(cs) > 1 else dict(cs[0], rec_id=np.zeros(len(ts[0]), int))
    return L._summ(c, np.concatenate(ts), rng, True)


def validate(thr=0.0, sweep=(0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    import pandas as pd
    recs = load_data()
    rows = []
    groups = [("as duas caminhadas", CARRIED)] + [(t, (t,)) for t in CARRIED]
    for gname, takes in groups:
        sel = [d for d in recs if d["take"] in takes]
        for b, bname in BASELINES.items():
            if f"{b}_f" not in sel[0]:
                continue
            dets = [nearest_only(d[f"{b}_f"], d[f"{b}_r"]) for d in sel]
            rows.append(dict(group=gname, method=bname + " (mais próximo)", scheme="-", thr=np.nan)
                        | _score(sel, dets))
        for scheme in SCHEMES:
            pf = OUT / f"pred_{scheme}.npz"
            if not pf.exists():
                continue
            P = np.load(pf)
            for th in sorted(set(sweep) | {thr}):
                dets = [detections(P[d["key"].replace("/", "__")], d, th) for d in sel]
                rows.append(dict(group=gname, method="rede", scheme=scheme, thr=th) | _score(sel, dets))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "detector_scores.csv", index=False)
    cols = ["returns_per_frame", "share_obstacle", "shift_obstacle", "lift_obstacle", "share_nothing",
            "recall_nearest", "alarm1.5_precision", "alarm1.5_recall", "alarm1.5_fp_rate"]

    def ci(r, k):
        lo, hi = r.get(f"{k}_lo", np.nan), r.get(f"{k}_hi", np.nan)
        return f"{r[k]:.2f} [{lo:.2f}; {hi:.2f}]" if np.isfinite(lo) else f"{r[k]:.2f}"

    md = ["# Detector aprendido (o celular ensina o radar)", "",
          f"Rótulos do analysis-v6 (cone ±{CONE}°, tolerância ±{TOL * 4} cm). Rede: últimos {K_FRAMES} perfis de "
          "distância -> distância do obstáculo mais próximo (uma resposta por quadro); os detectores clássicos entram "
          "com o seu retorno mais próximo.",
          "pass = teste em uma passada, treino nas outras cinco gravações (mesmos percursos); "
          "env = treino em um ambiente, teste no outro (cena nunca vista). Intervalos de 95 % por bootstrap em "
          "blocos de 5 s.", ""]
    for gname, _ in groups:
        G_ = T[(T.group == gname) & ((T.method != "rede") | (T.thr == thr))]
        md += [f"## {gname} (limiar da rede {thr})", "",
               "| método | esquema | ret./q | precisão | outro inst. | ganho | nada | rev. mais próximo | "
               "alarme 1,5 m P/R/TFP |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in G_.iterrows():
            md.append(f"| {r.method} | {r.scheme} | {r.returns_per_frame:.2f} | {ci(r, 'share_obstacle')} | "
                      f"{r.shift_obstacle:.2f} | {ci(r, 'lift_obstacle')} | {r.share_nothing:.2f} | "
                      f"{ci(r, 'recall_nearest')} | {r['alarm1.5_precision']:.2f}/{r['alarm1.5_recall']:.2f}/"
                      f"{r['alarm1.5_fp_rate']:.2f} |")
        md.append("")
    md += ["## Varredura do limiar da rede (as duas caminhadas)", "", "| esquema | limiar | ret./q | precisão | ganho | "
           "rev. mais próximo |", "|---|---|---|---|---|---|"]
    for _, r in T[(T.group == "as duas caminhadas") & (T.method == "rede")].iterrows():
        md.append(f"| {r.scheme} | {r.thr:.1f} | {r.returns_per_frame:.2f} | {r.share_obstacle:.2f} | "
                  f"{r.lift_obstacle:+.2f} | {r.recall_nearest:.2f} |")
    (OUT / "DETECTOR.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m analysis.detector", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["export", "train", "validate"])
    ap.add_argument("--scheme", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.step == "export":
        export()
    elif a.step == "train":
        train(a.scheme, a.epochs, a.seed)
    else:
        validate(a.thr)


if __name__ == "__main__":
    main()
