"""Figure picker: browse the recordings, see live what each thesis figure would show at any moment, render the real
figure for a candidate, and save the chosen moments (with a note) to analysis/paper/picks.json.

    make figure-picker          (= uv run --group analysis --with typst python -m analysis.paper.picker)
    options: --port 8765 --thesis ../../UTFPR/tcc1 --no-browser

Opens http://127.0.0.1:<port> in the browser. Everything runs on this PC; nothing is uploaded. The live view uses the
recordings, the analysis-v6 map profiles and labels (results/analysis-v6) and the map windows; "Render figure" runs the
figure's own exporter and Typst in a scratch folder (analysis/paper/preview.py), so the real figures are not touched.
After saving picks: make paper-figures (the build reads picks.json)."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .. import common as C, geometry as G, radar as R
from . import common as P
from . import slots as S

HERE = Path(__file__).resolve().parent
RMIN, RMAX = 0.2, 4.1
LAB_INDEX = {"unmapped": 0, "nothing": 1, "floor_grazing": 2, "floor_steep": 3, "obstacle": 4}
LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------------ data
def all_recs():
    return {r.key: r for t in C.available_takes() for r in C.recordings(t)}


RECS: dict = {}


@lru_cache(maxsize=12)
def radar(key):
    rec = RECS[key]
    rd = C.load_radar(rec)
    rng = rd.range_m - R.range_bias()
    keep = (rng >= RMIN) & (rng <= RMAX)
    return rd, rng, keep


def _db(Pw, keep):
    L = 10 * np.log10(np.maximum(Pw, 1e-30))
    return L - np.median(L[:, keep], 1, keepdims=True)


@lru_cache(maxsize=12)
def power(key, mode):
    """(n, B) dB over each frame's median: raw, or 'moving' (the recording's complex mean removed)."""
    rd, rng, keep = radar(key)
    x = rd.cube.astype(np.complex64)
    if mode == "moving":
        x = x - x.mean(0, keepdims=True)
    Pw = (np.abs(x) ** 2).mean(2).sum(1)                       # (n, B)
    return _db(Pw.astype(np.float64), keep)


@lru_cache(maxsize=12)
def rt_png(key, mode):
    import cv2
    import matplotlib
    rd, rng, keep = radar(key)
    L = power(key, mode)[:, keep]
    _, a = P.on_time_grid(rd.t - rd.t[0], np.clip((L - 3) / (25 - 3), 0, 1))   # columns uniform in time
    rgb = (matplotlib.colormaps["magma_r"](a.T[::-1])[..., :3] * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


@lru_cache(maxsize=1)
def returns_table():
    return P.table(P.V6, "labels", "labels_returns_raw12")


@lru_cache(maxsize=12)
def profile(key):
    try:
        return P.profile(key)
    except SystemExit:
        return None


@lru_cache(maxsize=4)
def takemaps(take):
    from ..maps import TakeMaps
    tm = TakeMaps(take, "pi3x")
    tm.fit_scale(C.load_tags())
    return tm


@lru_cache(maxsize=4)
def speed_of(take):
    """(t_host, forward walking speed m/s) along the fused map trajectory (as fig_cascata)."""
    from scipy.ndimage import uniform_filter1d
    from ..maps import interp_poses
    tm = takemaps(take)
    tr = tm.trajectory()
    if tr is None:
        return None
    ts = np.arange(tr[0].min(), tr[0].max(), 0.1)
    Tt = interp_poses(tr[0], tr[1], ts)
    vel = uniform_filter1d(np.gradient(Tt[:, :3, 3], ts, axis=0), 5, axis=0)
    return ts, (vel * Tt[:, :3, 2]).sum(1)


@lru_cache(maxsize=1)
def tags_table():
    return C.load_tags(required=False)


def _nan(a, nd=3):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


@lru_cache(maxsize=12)
def meta(key):
    rec = RECS[key]
    rd, rng, keep = radar(key)
    t = rd.t
    sync = C.sync_of(rec.take)
    out = dict(key=key, take=rec.take, config=rec.config, is2d=rec.is2d, n=int(len(t)), t=_nan(t - t[0]),
               duration=float(t[-1] - t[0]), video_t0=float(sync.host_to_video(t[0])),
               video_rate=float(1 / sync.a), rmin=float(rng[keep][0]), rmax=float(rng[keep][-1]))
    pr = profile(key)
    if pr is not None:
        D = pr[P.CONE]
        out["near_obs"] = _nan(D["near_obs"]); out["near_floor"] = _nan(D["near_floor"])
        out["cover"] = _nan(D["cover"], 2)
    Rt = returns_table()
    q = Rt[Rt.rec == key]
    out["returns"] = [[int(f), round(float(r), 3), LAB_INDEX.get(l, 0)] for f, r, l in zip(q.f, q.r, q[f"label_{P.CONE}"])]
    if rec.take in C.CARRIED:
        sp = speed_of(rec.take)
        if sp is not None:
            out["speed"] = _nan(np.interp(t, sp[0], sp[1]), 2)
    T = tags_table()
    if T is not None and len(T):
        g = T[(T["take"] == rec.take) & (T.t_host >= t[0]) & (T.t_host <= t[-1]) & (T.reproj_px < 2)]
        out["tags"] = sorted(set(np.round(g.t_host.to_numpy() - t[0], 1).tolist()))
        out["tags_person"] = sorted(set(np.round(g[g.kind == "person"].t_host.to_numpy() - t[0], 1).tolist()))
    return out


def frame(key, f, mode):
    from .fig_rotulagem import intervals
    rd, rng, keep = radar(key)
    f = int(np.clip(f, 0, len(rd.t) - 1))
    L = power(key, mode)[f]
    use = (rng >= G.R_MIN) & (rng <= G.R_MAX)
    out = dict(f=f, t=float(rd.t[f] - rd.t[0]), profile=[[round(float(a), 3), round(float(b), 2)] for a, b in zip(rng[use], L[use])])
    pr = profile(key)
    Rt = returns_table()
    q = Rt[(Rt.rec == key) & (Rt.f == f)]
    if pr is not None:
        n = len(pr["valid"]); fo = (f + n // 2) % n
        D = pr[P.CONE]
        inst = lambda g: dict(obs=intervals(D["obs"][g], P.TOL), fs=intervals(D["fs"][g] & ~D["obs"][g], P.TOL),
                              fg=intervals(D["fg"][g], P.TOL), near_obs=_nan([D["near_obs"][g]])[0],
                              near_floor=_nan([D["near_floor"][g]])[0], cover=_nan([D["cover"][g]], 2)[0],
                              valid=bool(pr["valid"][g]))
        out["now"], out["other"], out["f_other"] = inst(f), inst(fo), int(fo)
        other = P.label_of(pr, [fo] * len(q), q.r) if len(q) else []
    else:
        other = [None] * len(q)
    out["returns"] = [dict(r=round(float(r), 3), snr=round(float(s), 1), now=l, other=o)
                      for r, s, l, o in zip(q.r, q.snr_db, q[f"label_{P.CONE}"], other)]
    return out


class Video:
    """Sequential-friendly frame reader of a take's video (playing forward reads on; a jump seeks)."""
    def __init__(self, take):
        import cv2
        self.cap = cv2.VideoCapture(str(C.DATA / "takes" / take / "video.mp4"))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos = -1
        self.lock = threading.Lock()

    def get(self, vt, width=520):
        import cv2
        k = int(round(vt * self.fps))
        k = int(np.clip(k, 0, max(self.n - 1, 0)))
        with self.lock:
            if not (self.pos < k <= self.pos + 45):
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                self.pos = k - 1
            fr = None
            while self.pos < k:
                ok, fr = self.cap.read()
                if not ok:
                    break
                self.pos += 1
            if fr is None:
                return None
        h, w = fr.shape[:2]
        fr = cv2.resize(fr, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes()


VIDEOS: dict = {}


def video(take):
    if take not in VIDEOS:
        VIDEOS[take] = Video(take)
    return VIDEOS[take]


def dirmap(key, f):
    import cv2
    from .fig_rotulagem import first_surfaces, raster
    rec = RECS[key]
    if rec.take not in C.CARRIED:
        return None
    rd, _, _ = radar(key)
    tm = takemaps(rec.take)
    with LOCK:
        na, surf, cls, steep, kf, h = first_surfaces(tm, rec.take, float(rd.t[int(f)]), P.CONE)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(raster(na, surf, cls), cv2.COLOR_RGB2BGR))
    return buf.tobytes()


CAND_FILE = HERE / "candidates.json"
CAND_THUMBS = C.ROOT / "work" / "picker-candidates" / "thumbs"     # rendered previews (not in git)


def candidates():
    """analysis/paper/candidates.json (python -m analysis.paper.candidates) with the rendered previews found."""
    d = json.loads(CAND_FILE.read_text(encoding="utf-8")) if CAND_FILE.exists() else {}
    have = sorted(p.name for p in CAND_THUMBS.glob("*")) if CAND_THUMBS.exists() else []
    for slot, items in d.items():
        for c in items:
            c["thumbs"] = [f"/cand/{n}" for n in have if n.startswith((f"{slot}__{c['id']}__", f"{slot}__{c['id']}."))]
    return d


def slots_info():
    recs = [dict(key=k, take=r.take, config=r.config, is2d=r.is2d) for k, r in RECS.items()]
    sl = {k: {kk: vv for kk, vv in v.items()} for k, v in S.SLOTS.items()}
    videos = {}
    for t in C.available_takes():
        v = video(t)
        videos[t] = dict(duration=v.n / v.fps, fps=v.fps)
    return dict(slots=sl, recs=recs, videos=videos, cone=P.CONE, tol_m=P.TOL * C.BIN_M, picks_file=str(S.PICKS))


# ------------------------------------------------------------------------------------------------ server
class Handler(BaseHTTPRequestHandler):
    server_version = "picker"
    thesis: Path = None
    work: Path = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (HERE / "picker.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/info":
                return self._send(200, slots_info())
            if u.path == "/api/picks":
                return self._send(200, S.load() | dict(effective={k: S.current(k) for k in S.SLOTS}))
            if u.path == "/api/candidates":
                return self._send(200, candidates())
            if u.path.startswith("/cand/"):
                f = (CAND_THUMBS / u.path[len("/cand/"):]).resolve()
                if CAND_THUMBS.resolve() not in f.parents or not f.exists():
                    return self._send(404, "")
                return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "image/png")
            if u.path == "/api/meta":
                return self._send(200, meta(q["rec"]))
            if u.path == "/api/rt.png":
                return self._send(200, rt_png(q["rec"], q.get("mode", "raw")), "image/png")
            if u.path == "/api/frame":
                return self._send(200, frame(q["rec"], int(q["f"]), q.get("mode", "raw")))
            if u.path == "/api/camera.jpg":
                img = video(q["take"]).get(float(q["vt"]), int(q.get("w", 520)))
                return self._send(200 if img else 404, img or b"", "image/jpeg")
            if u.path == "/api/dirmap.png":
                img = dirmap(q["rec"], int(q["f"]))
                return self._send(200 if img else 404, img or b"", "image/png")
            if u.path.startswith("/work/"):
                p = (self.work / u.path[len("/work/"):]).resolve()
                if self.work.resolve() not in p.parents or not p.exists():
                    return self._send(404, "")
                return self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            return self._send(404, {"error": "not found"})
        except Exception as e:                                   # noqa: BLE001
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        u = urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if u.path == "/api/pick":
                slot, pick = body["slot"], body["pick"]
                if slot == "dados":                              # one video time per take: merge with the others
                    pick = {k: v for k, v in S.current("dados").items() if k in C.TAKES} | pick
                return self._send(200, dict(saved=S.save_pick(slot, pick), file=str(S.PICKS)))
            if u.path == "/api/render":
                return self._send(200, render(body["slot"], body["pick"], self.thesis, self.work))
            return self._send(404, {"error": "not found"})
        except Exception as e:                                   # noqa: BLE001
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})


RENDER_LOCK = threading.Lock()


def render(slot, pick, thesis, work):
    if slot == "dados":
        pick = {k: v for k, v in S.current("dados").items() if k in C.TAKES} | pick
    t0 = time.time()
    with RENDER_LOCK:
        cmd = [sys.executable, "-m", "analysis.paper.preview", slot, "--pick", json.dumps(pick), "--thesis", str(thesis),
               "--work", str(work)]
        p = subprocess.run(cmd, cwd=C.ROOT, capture_output=True, text=True, env=dict(os.environ))
    imgs = [Path(l[6:].strip()) for l in p.stdout.splitlines() if l.startswith("IMAGE ")]
    stamp = int(time.time() * 1000)
    return dict(ok=p.returncode == 0, seconds=round(time.time() - t0, 1),
                images=[f"/work/{i.relative_to(work).as_posix()}?v={stamp}" for i in imgs],
                log=(p.stdout + p.stderr)[-4000:])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m analysis.paper.picker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--thesis", default=str(C.ROOT.parent.parent / "UTFPR" / "tcc1"))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    thesis = Path(a.thesis).resolve()
    if not (thesis / "figures" / "build.py").exists():
        raise SystemExit(f"{thesis} does not look like the thesis folder (figures/build.py): pass --thesis")
    for need in [C.RESULTS / P.V6 / "labels" / "tables" / "labels_returns_raw12.parquet", C.DATA / "takes"]:
        if not Path(need).exists():
            raise SystemExit(f"{need} missing (make data-analysis, make analysis-v6)")
    RECS.update(all_recs())
    Handler.thesis = thesis
    Handler.work = Path(tempfile.mkdtemp(prefix="figure-picker-"))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"figure picker: {url}  (picks: {S.PICKS}; thesis: {thesis}; Ctrl+C stops)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
