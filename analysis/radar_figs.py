"""analysis-v7: figures of "the radar as a ruler" (Pi3X, indoor walk) and the selection tables used to pick their
frames.

    python -m analysis.radar_figs --select          # selection tables (selecao/selecao.html + CSVs), no figure

The tables read the main radar_scale run (windows.csv, sightings.csv) and redo only light geometry per window (the
large planes of the map and their perpendicular feet in the radar beam, matched against the strong radar peaks). The
final radar scale of each window is the walk's single plane vote (P1G). The tags are only the judge here too.

Figure plan (reading order of the chapter; the number is the figure, the letter the selection table):
  1  still radar vs tags (Bland-Altman): the radar is a ruler you can trust             no choice
  2  the principle: one wall, two measurements (image + one radar frame)                table B
  3  why vote: one frame can fool, the right scale follows the echo over time          table C
  4  the whole walk votes together (P1G): windows x scale, sum, g                       no choice
  5  result of every window: network -> radar, error against the tags                   no choice
  6  one window before and after: distance of each tag, ruler / map / map + radar       table A
"""
from __future__ import annotations

import argparse
import html
import json
import os

import numpy as np

from . import common as C
from . import geometry as G
from . import radar_scale as RS

TAKE, MODEL = "indoor_course", "pi3x"
SRC = RS.OUT                                   # main run of radar_scale
SEL = SRC / "selecao"
TOL_SEL = 0.05                                 # m: a peak within this of the expected range counts as "on the plane"
S_GRID = np.exp(np.linspace(np.log(0.7), np.log(1.5), 321))


def _img(i):
    return C.DATA / "derived" / "maps-v1" / "frames" / TAKE / "rgb" / f"{int(i):06d}.jpg"


def _geom(tm, k):
    P, tk, t_w, c2w, pl = RS.window_unit(tm, TAKE, k)
    planes = RS.window_planes(P)
    up = pl[0] / np.linalg.norm(pl[0])
    vert = [abs(n @ up) < 0.5 for n, *_ in planes]
    return dict(P=P, t_w=t_w, idx=tm.window(k)["idx"], poses=RS._Poses(t_w, c2w), planes=planes, vert=vert)


def _feet(g, tau):
    """Planes whose perpendicular foot falls on the plane and inside the radar beam at time tau:
    [(plane, distance in map units, azimuth, elevation)]."""
    Tw = g["poses"](tau)
    if Tw is None:
        return []
    c, out = Tw[:3, 3], []
    for j, (n, d, tree, near) in enumerate(g["planes"]):
        dist = float(c @ n + d)
        if tree.query(c - dist * n)[0] > near:
            continue
        _, az, el = G.polar((Tw[:3, :3].T @ (-np.sign(dist) * n))[None, :])
        if abs(az[0]) <= RS.CONE and abs(el[0]) <= RS.CONE:
            out.append((j, abs(dist), float(az[0]), float(el[0])))
    return out


def _recording(radar, t0, t1):
    best = max(radar, key=lambda pr: int(((pr["t"] >= t0) & (pr["t"] <= t1)).sum()))
    fr = np.flatnonzero((best["t"] >= t0) & (best["t"] <= t1))
    byf = {}
    for j, f in enumerate(best["f"]):
        byf.setdefault(int(f), []).append(j)
    return best, fr, byf


def _keyframe(tm, g, t):
    return int(g["idx"][np.argmin(np.abs(tm.t[g["idx"]] - t))])


def select(models_note=""):
    import pandas as pd
    from .maps import TakeMaps
    W = pd.read_csv(SRC / "windows.csv")
    S = pd.read_csv(SRC / "sightings.csv")
    W = W[(W.model == MODEL) & (W["take"] == TAKE)].set_index("window")
    S = S[(S.model == MODEL) & (S["take"] == TAKE)]
    SEL.mkdir(parents=True, exist_ok=True)
    tm = TakeMaps(TAKE, MODEL)
    # ---- table A: one window before and after (keyframes with >= 2 tags)
    rows = []
    for (k, i), q in S.groupby(["window", "keyframe"]):
        if len(q) < 2 or k not in W.index:
            continue
        w = W.loc[k]
        e_net, e_rad = q.err_cm_rede.abs(), q["err_cm_P1G"].abs()
        rows.append(dict(janela=int(k), quadro_chave=int(i), tags=len(q), lado_min_px=float(q.side_px.min()),
                         dist_min_m=float(q.tag_z.min()), dist_max_m=float(q.tag_z.max()),
                         erro_rede_cm=float(e_net.median()), erro_radar_cm=float(e_rad.median()),
                         ganho_cm=float(e_net.median() - e_rad.median()),
                         erro_escala_rede_pct=float(w.err_net), erro_escala_radar_pct=float(w.err_P1G),
                         codigo=f"--a {int(k)}:{int(i)}"))
    A = pd.DataFrame(rows).sort_values(["ganho_cm", "tags"], ascending=False)
    # ---- tables B and C: radar against the planes, window by window
    radar = RS.radar_side(TAKE)
    rb, rc = [], []
    for k in C.bar(list(W.index[W.judged]), desc="  janelas", unit="janela"):
        w = W.loc[k]
        s_w, s_tag = float(w.s_P1G), float(w.s_tag)
        if not np.isfinite(s_w):
            continue
        g = _geom(tm, int(k))
        t0, t1 = float(g["t_w"].min()), float(g["t_w"].max())
        pr, fr, byf = _recording(radar, t0, t1)
        seq = {}                                   # plane -> [(t, d, peaks r, peaks db)]
        for f in fr:
            tau = float(pr["t"][f])
            pk = byf.get(int(f), [])
            r_pk, db_pk = pr["r"][pk], pr["db"][pk]
            for j, d, az, el in _feet(g, tau):
                seq.setdefault(j, []).append((tau, d, r_pk, db_pk, az, el))
                if not len(r_pk):
                    continue
                m = np.argmin(np.abs(r_pk - s_w * d))
                if abs(r_pk[m] - s_w * d) > TOL_SEL:
                    continue
                others = np.delete(db_pk, m)
                rb.append(dict(janela=int(k), plano=j, tipo="parede" if g["vert"][j] else "horizontal",
                               t_s=round(tau - t0, 2), quadro_chave=_keyframe(tm, g, tau), az_deg=az, el_deg=el,
                               dist_mapa=d, dist_radar_m=float(r_pk[m]), escala_quadro=float(r_pk[m] / d),
                               escala_radar=s_w, escala_tags=s_tag,
                               erro_quadro_pct=float((r_pk[m] / d) / s_tag - 1) * 100,
                               desloc_cm=float((s_w - 1) * d * 100), eco_db=float(db_pk[m]),
                               margem_db=float(db_pk[m] - (others.max() if len(others) else RS.THR_DB)),
                               outros_ecos=int(len(others)), codigo=f"--b {int(k)}:{tau - t0:.2f}"))
        for j, q in seq.items():
            ts = np.array([x[0] for x in q])
            cut = np.flatnonzero(np.diff(ts) > 0.3) + 1
            for seg in np.split(np.arange(len(q)), cut):
                if len(seg) < 10 or ts[seg[-1]] - ts[seg[0]] < 1.0:
                    continue
                d = np.array([q[x][1] for x in seg])
                hit = np.zeros(len(S_GRID))
                for x, dd in zip(seg, d):
                    r_pk = q[x][2]
                    if len(r_pk):
                        hit += (np.abs(r_pk[None, :] - S_GRID[:, None] * dd) <= RS.TOL).any(1)
                hit /= len(seg)

                def at(s):
                    return float(np.mean([bool(len(q[x][2])) and bool((np.abs(q[x][2] - s * dd) <= RS.TOL).any())
                                          for x, dd in zip(seg, d)]))
                far = np.abs(np.log(S_GRID / s_w)) > np.log(1.05)
                ia = int(np.argmax(np.where(far, hit, -1)))
                h_rad, h_net = at(s_w), at(1.0)
                tm_ = float(ts[seg].mean())
                rc.append(dict(janela=int(k), plano=j, tipo="parede" if g["vert"][j] else "horizontal",
                               t_ini_s=round(ts[seg[0]] - t0, 2), t_fim_s=round(ts[seg[-1]] - t0, 2),
                               quadros=len(seg), dist_min=float(d.min()), dist_max=float(d.max()),
                               variacao_dist=float(d.max() - d.min()), acerto_radar=h_rad, acerto_rede=h_net,
                               escala_alternativa=float(S_GRID[ia]), acerto_alternativa=float(hit[ia]),
                               contraste=h_rad - max(h_net, float(hit[ia])), escala_radar=s_w, escala_tags=s_tag,
                               erro_escala_rede_pct=float(w.err_net), quadro_chave=_keyframe(tm, g, tm_),
                               codigo=f"--c {int(k)}:{j}:{ts[seg[0]] - t0:.1f}-{ts[seg[-1]] - t0:.1f}"))
    B = pd.DataFrame(rb)
    if len(B):
        B["seg"] = (B.t_s // 1.0).astype(int)
        B = (B.sort_values("margem_db", ascending=False).drop_duplicates(["janela", "plano", "seg"])
             .drop(columns="seg"))
        B["ok"] = (B.erro_quadro_pct.abs() <= 3) & (B.desloc_cm.abs() >= 5)
        B = B.sort_values(["ok", "margem_db"], ascending=False)
    Cc = pd.DataFrame(rc)
    if len(Cc):
        Cc = Cc.sort_values(["contraste", "variacao_dist"], ascending=False)
    for name, df in (("A_antes_depois", A), ("B_principio", B), ("C_votacao", Cc)):
        df.to_csv(SEL / f"selecao_{name}.csv", index=False)
    write_html(A, B, Cc)
    C.log(f"  selection tables: {C.rel(SEL / 'selecao.html')}")


# ------------------------------------------------------------------------------------------------------------ html
PLAN = [
    ("1", "O radar parado é uma régua confiável", None,
     "Antes de usar o radar como régua, mostrar que ele mede distância bem: diferença radar menos tag contra a média "
     "das duas (Bland e Altman), com o viés e os limites de 95 %.",
     "Pontos, linha do viés e linhas dos limites, com os valores escritos ao lado.",
     "Nada a escolher. Mantida como está, só com rótulos dos limites na própria figura."),
    ("2", "O princípio: uma parede, duas medidas", "B",
     "Num instante, a mesma parede aparece no mapa a uma distância em unidades da rede e no radar como um eco forte "
     "em metros. A razão entre as duas é a escala.",
     "(a) imagem da câmera com a parede pintada e o ponto mais próximo dela marcado. (b) perfil do radar nesse quadro "
     "(intensidade × distância), com duas marcas: a distância do mapa (×1, onde a rede põe a parede) e o eco do "
     "radar, ligadas por uma seta com a conta escrita (2,51 m ÷ 2,23 = ×1,127).",
     "Sai a vista de cima com todos os planos, a linha de limiar, o jargão 'dB sobre a mediana do quadro' (vira "
     "'intensidade do eco') e os outros planos do quadro."),
    ("3", "Por que votar: um quadro só pode enganar", "C",
     "Num quadro isolado, mais de uma escala põe a parede sobre algum eco. Ao longo do tempo, só a escala certa "
     "acompanha o mesmo eco enquanto a câmera anda.",
     "(a) recorte do mapa de calor distância × tempo do radar, só no trecho em que a parede está no feixe, com a "
     "distância prevista da parede para três escalas: ×1 (rede), a escolhida e a segunda mais votada. (b) a "
     "votação da janela, com as mesmas três escalas marcadas e a escala das tags (juiz) em verde.",
     "Sai a nuvem de pontos de todos os planos, a barra de cores e a figura em quatro painéis. O trecho escolhido "
     "deve ter a parede se aproximando (variação de distância grande), porque uma distância constante não separa "
     "escala de deslocamento."),
    ("4", "O percurso inteiro vota junto", None,
     "As janelas com uma boa parede concordam numa mesma escala do percurso, e o grafo de poses leva essa escala às "
     "janelas sem parede.",
     "Mapa de calor: uma linha por janela, a escala comum do percurso no eixo x, a cor é o voto. Marca verde em cada "
     "linha onde as tags (juiz) põem aquela janela. Embaixo, a soma das linhas e a escala g escolhida.",
     "Sai o eixo 'metros por unidade do grafo de poses' (vira 'escala comum do percurso') e as curvas cinzas "
     "sobrepostas, que não deixam ver quais janelas votaram."),
    ("5", "Resultado de todas as janelas", None,
     "O radar tira o erro de escala de quase todas as janelas, e onde a rede já acertava ele não estraga muito.",
     "Uma linha por janela: ponto cinza no erro da rede, ponto laranja no erro com o radar (P1G), seta entre os dois, "
     "faixa de ±2 % em volta do zero.",
     "Sai a barra do P1 (voto por janela) e o texto 'absteve' (vão para a tabela), e o gráfico de dispersão com R0, "
     "R1, P1 e P1G lado a lado."),
    ("6", "Uma janela antes e depois", "A",
     "Na mesma imagem, o mapa sem ajuste põe as tags perto demais. Com a escala do radar elas caem onde a régua "
     "(o tamanho impresso da tag) diz que estão.",
     "(a) quadro-chave com as tags rotuladas A, B, C. (b) uma linha por tag, distância à câmera no eixo x: × verde "
     "pela régua, ponto cinza pelo mapa sem ajuste, ponto laranja pelo mapa com o radar, seta entre os pontos e o "
     "erro em cm escrito.",
     "Sai a nuvem de pontos vista de cima (era quase só o piso e não ajudava a ler) e o mapa de calor do radar "
     "(já está na Figura 3)."),
]

COLS = {
    "A": [("janela", "janela"), ("quadro_chave", "quadro-chave"), ("tags", "tags"), ("lado_min_px", "menor tag (px)"),
          ("dist_min_m", "dist. mín. (m)"), ("dist_max_m", "dist. máx. (m)"), ("erro_rede_cm", "erro rede (cm)"),
          ("erro_radar_cm", "erro radar (cm)"), ("ganho_cm", "ganho (cm)"),
          ("erro_escala_rede_pct", "escala rede (%)"), ("erro_escala_radar_pct", "escala radar (%)")],
    "B": [("janela", "janela"), ("t_s", "t (s)"), ("quadro_chave", "quadro-chave"), ("tipo", "plano"),
          ("dist_mapa", "mapa (un.)"), ("dist_radar_m", "radar (m)"), ("escala_quadro", "escala do quadro"),
          ("escala_tags", "escala tags"), ("erro_quadro_pct", "erro (%)"), ("desloc_cm", "desloc. (cm)"),
          ("eco_db", "eco (dB)"), ("margem_db", "margem (dB)"), ("outros_ecos", "outros ecos"),
          ("az_deg", "az. (°)")],
    "C": [("janela", "janela"), ("tipo", "plano"), ("t_ini_s", "início (s)"), ("t_fim_s", "fim (s)"),
          ("quadros", "quadros"), ("variacao_dist", "variação dist. (un.)"), ("acerto_radar", "acerto radar"),
          ("acerto_rede", "acerto ×1"), ("escala_alternativa", "2ª escala"), ("acerto_alternativa", "acerto 2ª"),
          ("contraste", "contraste"), ("escala_radar", "escala radar"), ("escala_tags", "escala tags"),
          ("erro_escala_rede_pct", "erro rede (%)")],
}
HELP = {
    "A": "Ordenada pelo ganho (erro mediano das tags com a rede menos com o radar). Prefira 3 ou mais tags, tags "
         "grandes (menor tag ≥ 24 px) e distâncias diferentes entre elas.",
    "B": "Um quadro por segundo por plano (o de maior margem). 'margem' = eco do plano menos o eco mais forte de outra "
         "coisa no mesmo quadro: quanto maior, mais limpo o perfil. 'desloc.' = quanto a escala move a parede (cm). "
         "No topo, os quadros em que a escala desse quadro sozinho fica a até 3 % das tags e a parede anda ≥ 5 cm.",
    "C": "Trechos contínuos em que o mesmo plano fica no feixe. 'acerto' = fração dos quadros com um eco forte a "
         "até 3 cm da distância prevista para aquela escala. 'contraste' = acerto do radar menos o maior entre ×1 e a "
         "2ª escala. Prefira contraste alto e variação de distância grande.",
}


def write_html(A, B, Cc, top=30):
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "sim" if v else "não"
        if isinstance(v, (float, np.floating)):
            return "-" if not np.isfinite(v) else f"{v:.3f}".replace(".", ",") if abs(v) < 2 else \
                f"{v:.1f}".replace(".", ",")
        return html.escape(str(v))

    def table(key, df):
        if df is None or not len(df):
            return "<p>(sem candidatos)</p>"
        cols = COLS[key]
        h = ["<table><tr><th>#</th><th>imagem</th>" + "".join(f"<th>{l}</th>" for _, l in cols) +
             "<th>código</th></tr>"]
        for n, (_, r) in enumerate(df.head(top).iterrows(), 1):
            src = os.path.relpath(_img(r.quadro_chave), SEL).replace(os.sep, "/")
            h.append(f"<tr><td>{n}</td><td><a href='{src}'><img src='{src}' loading='lazy'></a></td>" +
                     "".join(f"<td>{fmt(r[c])}</td>" for c, _ in cols) + f"<td><code>{r.codigo}</code></td></tr>")
        return "\n".join(h) + "</table>"

    tabs = {"A": A, "B": B, "C": Cc}
    out = ["<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Figuras: plano e seleção</title>",
           "<style>body{font-family:system-ui,sans-serif;max-width:1500px;margin:24px auto;padding:0 16px;color:#222}"
           "h2{margin-top:40px;border-top:2px solid #ddd;padding-top:16px}table{border-collapse:collapse;font-size:13px}"
           "td,th{border:1px solid #ddd;padding:3px 6px;text-align:right}th{background:#f4f4f4}img{width:150px;"
           "display:block}.plan{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;max-width:1100px}"
           ".plan b{color:#555}code{font-size:12px}</style></head><body>",
           "<h1>O radar como régua: plano das figuras e tabelas de seleção</h1>",
           "<p>Pi3X, caminhada interna. Escala do radar = voto único do percurso (P1G). As tags só julgam. Escolha uma "
           "linha de cada tabela e passe o código ao gerador das figuras.</p>"]
    for num, title, key, msg, content, removed in PLAN:
        out += [f"<h2>Figura {num}: {title}</h2>", "<div class='plan'>",
                f"<b>Mensagem</b><span>{msg}</span>", f"<b>O que entra</b><span>{content}</span>",
                f"<b>O que sai</b><span>{removed}</span>",
                f"<b>Escolha</b><span>{'Tabela ' + key + ' abaixo. ' + HELP[key] if key else 'nenhuma'}</span></div>"]
        if key:
            out.append(table(key, tabs[key]))
    out.append("</body></html>")
    (SEL / "selecao.html").write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- figures
FIG = SRC / "figuras"
CAND = FIG / "candidatos"
GREY, ORANGE, GREEN, BLUE, SKY = "0.45", "#E69F00", "#009E73", "#0072B2", "#56B4E9"
PAINT = "solid"                                   # how the wall is painted in figure 2: "solid" or "stripes"
WALL = (0.0, 0.447, 0.698)                        # colour of the wall painted on images (style hook, analysis/fig_style.py)
VOTE_CMAP = "Blues"                               # colour map of the vote image in figure 4 (style hook)
STYLE_RC: dict = {}                               # extra matplotlib settings of the current style (style hook)
BEFORE = dict(marker="o", ls="none", mfc="w", mec="0.6", mew=1.4, alpha=0.8)   # "without the radar": light, hollow
_RAD: dict = {}


def _pt(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    plt.rcParams.update(STYLE_RC)
    return plt


def _comma(*axes, which="xy"):
    import matplotlib.pyplot as plt
    f = plt.FuncFormatter(lambda v, _: f"{v:.10g}".replace(".", ",").replace("-", "−"))
    for ax in axes:
        if "x" in which:
            ax.xaxis.set_major_formatter(f)
        if "y" in which:
            ax.yaxis.set_major_formatter(f)


def _save(fig, path, pdf=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    if pdf:
        fig.savefig(path.with_suffix(".pdf"))
    import matplotlib.pyplot as plt
    plt.close(fig)


def _radar_profiles(t0, t1):
    """(t, r, dB) of the recording that covers [t0, t1] best; dB = power over the frame median."""
    from .radar import features
    if not _RAD:
        for rec in C.recordings(TAKE):
            F = features(rec)
            _RAD[rec.key] = (F.t, np.asarray(F.r),
                             10 * np.log10(np.maximum(F.P, 1e-30) / np.maximum(F.noise[:, None], 1e-30)))
    t, r, X = max(_RAD.values(), key=lambda v: int(((v[0] >= t0) & (v[0] <= t1)).sum()))
    sel = (t >= t0) & (t <= t1)
    return t[sel], r, X[sel]


_SIDE: list = []


def _peaks_side():
    if not _SIDE:
        _SIDE.extend(RS.radar_side(TAKE))
    return _SIDE


def _wall_mask(tm, k, i, plane):
    """Pixels of keyframe i (window k's own depth) that lie on the plane: (mask res x res, foot pixel or None)."""
    w = tm.window(k)
    j = int(np.flatnonzero(w["idx"] == i)[0])
    d = w["depth"][j].astype(float)
    H = d.shape[0]
    vv, uu = np.mgrid[0:H:2, 0:H:2]
    z = d[vv, uu]
    K = tm.K_of(i)
    X = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1).reshape(-1, 3)
    T = w["c2w"][j]
    Xw = X @ T[:3, :3].T + T[:3, 3]
    n, dd, tree, near = plane
    on = (np.abs(Xw @ n + dd) < near / 2) & np.isfinite(Xw).all(1)
    on[on] = tree.query(Xw[on])[0] < near
    m = np.repeat(np.repeat(on.reshape(vv.shape), 2, 0), 2, 1)[:H, :H]
    c = T[:3, 3]
    foot = c - float(c @ n + dd) * n
    q = T[:3, :3].T @ (foot - c)
    uv = None if q[2] <= 0 else (K[0, 0] * q[0] / q[2] + K[0, 2], K[1, 1] * q[1] / q[2] + K[1, 2])
    return m, uv


def _show_img(ax, i, mask=None):
    plt = _mpl()
    img = plt.imread(_img(i)).astype(float)
    img = img / 255 if img.max() > 1 else img
    if mask is not None:
        col = np.array(WALL)
        img = img.copy()
        if PAINT == "stripes":                    # diagonal stripes + outline: the wall stays visible underneath
            from scipy.ndimage import binary_erosion
            H, Wd = mask.shape
            vv, uu = np.mgrid[0:H, 0:Wd]
            stripe = ((uu + vv) // 7) % 2 == 0
            edge = mask & ~binary_erosion(mask, iterations=2)
            sel = (mask & stripe) | edge
            img[sel] = 0.25 * img[sel] + 0.75 * col
        else:
            img[mask] = 0.45 * img[mask] + 0.55 * col
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig1(path):
    plt = _mpl()
    tab, ba = RS.bland_altman()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.scatter(tab["mean"], tab["diff"] * 100, s=5, c="0.35", alpha=0.45, lw=0)
    tr = ax.get_yaxis_transform()
    for y, ls, lab in ((ba["bias_cm"], "-", "viés"), (ba["loa_lo_cm"], "--", "limite inferior de 95 %"),
                       (ba["loa_hi_cm"], "--", "limite superior de 95 %")):
        ax.axhline(y, color="k", ls=ls, lw=0.9)
        ax.text(1.01, y, f"{lab}\n{_pt(y, 1).replace('-', '−')} cm", transform=tr, va="center", fontsize=8,
                clip_on=False)
    ax.set(xlabel="média entre radar e tag (m)", ylabel="radar − tag (cm)")
    _comma(ax)
    _save(fig, path, pdf=True)
    return (f"Radar parado contra as tags (Bland e Altman). Cada ponto é um avistamento de uma tag carregada por uma "
            f"pessoa diante do radar fixo ({ba['n']} avistamentos, de {_pt(ba['range_m'][0])} a "
            f"{_pt(ba['range_m'][1])} m). O eixo vertical é a distância medida pelo radar menos a medida pela tag, e o "
            f"horizontal a média das duas. O viés é de {_pt(ba['bias_cm'], 1)} cm e 95 % das diferenças ficam entre "
            f"{_pt(ba['loa_lo_cm'], 1)} e {_pt(ba['loa_hi_cm'], 1)} cm, o que inclui a distância entre a tag e a "
            f"parte do corpo que mais reflete.")


def fig1(path):
    """The thread of the work as a flow: camera -> map (shape, no size) -> planes; radar -> strong echoes (metres);
    both -> the vote -> the walk's vote -> map in metres; the tags beside it, only judging."""
    plt = _mpl()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set(xlim=(0, 100), ylim=(0, 46)); ax.axis("off")
    W_, H_ = 19, 9

    def box(cx, cy, name, line, ec="0.35", fc="w", ls="-", lw=1.1, bold=False):
        ax.add_patch(FancyBboxPatch((cx - W_ / 2, cy - H_ / 2), W_, H_, boxstyle="round,pad=0.2,rounding_size=1.2",
                                    ec=ec, fc=fc, ls=ls, lw=lw))
        ax.text(cx, cy + 1.6, name, ha="center", va="center", fontsize=9.5, fontweight="bold")
        ax.text(cx, cy - 2.0, line, ha="center", va="center", fontsize=8, color="0.25", linespacing=1.15)

    def arrow(x0, y0, x1, y1, color="0.35", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))

    c1, c2, c3, c4 = 11, 36, 61, 87
    rA, rB, rV, rC = 38, 22, 30, 8
    box(c1, rA, "Vídeo do celular", "câmera calibrada")
    box(c2, rA, "Mapa em janelas", "rede: forma certa,\ntamanho errado", ec=BLUE)
    box(c3, rA, "Planos grandes", "RANSAC: distância\nem unidades da rede", ec=BLUE)
    box(c1, rB, "Radar de 60 GHz", "perfil de distância\na cada quadro", ec=ORANGE)
    box(c2, rB, "Ecos fortes", "distância em metros", ec=ORANGE)
    box(c4, rV, "Votação na janela", "escala = metros ÷\nunidades, no tempo", ec=ORANGE, fc="#FDF3E1", lw=1.8)
    box(c4, rC, "Votação global", "o grafo de poses leva\na escala às janelas", ec=ORANGE)
    box(c3, rC, "Mapa em metros", "um fator por janela")
    box(c2, rC, "AprilTags", "referência de\nvalidação", ec=GREEN, ls="--", lw=1.4)
    arrow(c1 + W_ / 2, rA, c2 - W_ / 2, rA); arrow(c2 + W_ / 2, rA, c3 - W_ / 2, rA)
    arrow(c1 + W_ / 2, rB, c2 - W_ / 2, rB)
    ax.plot([c3 + W_ / 2, 74.5, 74.5], [rA, rA, rV + 2], color="0.35", lw=1.1)
    arrow(74.5, rV + 2, c4 - W_ / 2, rV + 2)
    ax.plot([c2 + W_ / 2, 74.5, 74.5], [rB, rB, rV - 2], color="0.35", lw=1.1)
    arrow(74.5, rV - 2, c4 - W_ / 2, rV - 2)
    arrow(c4, rV - H_ / 2, c4, rC + H_ / 2)
    arrow(c4 - W_ / 2, rC, c3 + W_ / 2, rC)
    arrow(c2 + W_ / 2, rC, c3 - W_ / 2, rC, color=GREEN, ls="--")
    ax.text((c2 + c3) / 2, rC + 1.2, "valida", ha="center", va="bottom", fontsize=8, color=GREEN)
    _save(fig, path, pdf=True)


def fig2(tm, W, row, path, pdf=False):
    """The principle on one radar frame: the wall in the image, the profile, the ratio."""
    plt = _mpl()
    k, plane, i = int(row.janela), int(row.plano), int(row.quadro_chave)
    g = _geom(tm, k)
    t0 = float(g["t_w"].min())
    tt, rr, X = _radar_profiles(t0, float(g["t_w"].max()))
    jf = int(np.argmin(np.abs((tt - t0) - row.t_s)))
    d, r = float(row.dist_mapa), float(row.dist_radar_m)
    m, uv = _wall_mask(tm, k, i, g["planes"][plane])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1.45]))
    _show_img(a0, i, m)
    if uv is not None and 0 <= uv[0] < tm.res and 0 <= uv[1] < tm.res:
        a0.plot(*uv, "o", ms=9, mfc="none", mec="w", mew=2)
        a0.plot(*uv, "o", ms=3, color="w")
    a0.set_title("(a) a parede no mapa (azul)")
    y = X[jf]
    a1.plot(rr, y, color="k", lw=1.1)
    a1.set(xlim=(0.3, 4.1), ylim=(-5, max(35, float(y.max()) + 6)), xlabel="distância à câmera (m no radar, unidades da rede no mapa)",
           ylabel="intensidade do eco (dB)")
    top = a1.get_ylim()[1]
    yr = float(np.interp(r, rr, y))
    a1.plot(d, yr, ms=9, zorder=3, **BEFORE)
    a1.text(d - 0.06, yr, f"mapa:\n{_pt(d, 3)} unidades", ha="right", va="center", color="0.45", fontsize=9)
    a1.plot(r, yr, "o", color=ORANGE, ms=10, zorder=3)
    a1.text(r + 0.06, yr, f"radar:\n{_pt(r, 3)} m", ha="left", va="center", color=ORANGE, fontsize=9,
            fontweight="bold")
    a1.annotate("", xy=(r, yr), xytext=(d, yr), arrowprops=dict(arrowstyle="->", color="k", lw=1.4,
                                                                  shrinkA=6, shrinkB=6))
    a1.text(0.98, 0.97, f"escala = {_pt(r, 3)} ÷ {_pt(d, 3)} = ×{_pt(r / d, 3)}", transform=a1.transAxes, ha="right",
            va="top", fontsize=10, fontweight="bold", bbox=dict(fc="w", ec="0.7", pad=4))
    _comma(a1)
    a1.set_title("(b) um quadro do radar")
    fig.tight_layout()
    _save(fig, path, pdf)
    return (f"O princípio, num único instante da janela {k}. (a) Imagem da câmera com a parede encontrada no "
            f"mapa 3D (azul) e o ponto dela mais próximo da câmera (círculo branco). (b) Intensidade do eco do radar "
            f"ao longo da distância nesse instante. O mapa põe a parede a {_pt(d)} unidades da rede (círculo vazio), "
            f"e o radar mostra um eco forte a {_pt(r)} m (ponto laranja). A razão entre as duas, ×{_pt(r / d, 3)}, é a escala que transforma "
            f"as unidades da rede em metros (pelas tags, a escala desta janela é ×{_pt(row.escala_tags, 3)}). O "
            "quadro é ilustrativo: um quadro sozinho pode enganar, e por isso o método vota ao longo do tempo.")


def _segment(tm, row):
    k, plane = int(row.janela), int(row.plano)
    g = _geom(tm, k)
    t0 = float(g["t_w"].min())
    a, b = t0 + float(row.t_ini_s), t0 + float(row.t_fim_s)
    tt, rr, X = _radar_profiles(a - 1.0, b + 1.0)
    dd = np.full(len(tt), np.nan)
    for n_, tau in enumerate(tt):
        for j, d, *_ in _feet(g, float(tau)):
            if j == plane:
                dd[n_] = d
    dd[(tt < a) | (tt > b)] = np.nan
    pr, fr, byf = _recording(_peaks_side(), a, b)
    hit, n = np.zeros(len(S_GRID)), 0
    for f in fr:
        tau = float(pr["t"][f])
        ds = [d for j, d, *_ in _feet(g, tau) if j == plane]
        if not ds:
            continue
        n += 1
        r_pk = pr["r"][byf.get(int(f), [])]
        if len(r_pk):
            hit += (np.abs(r_pk[None, :] - S_GRID[:, None] * ds[0]) <= RS.TOL).any(1)
    return g, t0, tt, rr, X, dd, hit / max(n, 1) * 100


def fig_iso(tm, W, row, path, stride=2):
    """One map window of the network in an oblique (isometric-like) view, coloured by the video: the wall found by
    RANSAC painted in blue stripes, the camera path, the radar at one instant and its perpendicular to the wall."""
    from .paper.iso import Iso
    plt = _mpl()
    k, plane_j, i0 = int(row.janela), int(row.plano), int(row.quadro_chave)
    g = _geom(tm, k)
    t0 = float(g["t_w"].min())
    tau = t0 + float(row.t_s)
    w = tm.window(k)
    n, dd_, tree, near = g["planes"][plane_j]
    pts, cols = [], []
    for j, i in enumerate(w["idx"]):
        i = int(i)
        d = w["depth"][j].astype(float); cf = w["conf"][j].astype(float)
        H = d.shape[0]
        b = int(0.03 * H)
        vv, uu = np.mgrid[b:H - b:stride, b:H - b:stride]
        z = d[vv, uu]; c = cf[vv, uu]
        ok = np.isfinite(z) & (z > 0)
        if ok.sum() < 10:
            continue
        ok &= c >= np.percentile(c[ok], 30)
        K = tm.K_of(i)
        X = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)[ok]
        T = w["c2w"][j]
        Xw = X @ T[:3, :3].T + T[:3, 3]
        img = plt.imread(_img(i)).astype(float)
        img = img / 255 if img.max() > 1 else img
        rgb = img[np.clip(vv[ok], 0, img.shape[0] - 1), np.clip(uu[ok], 0, img.shape[1] - 1), :3]
        on = (np.abs(Xw @ n + dd_) < near / 2)
        on[on] = tree.query(Xw[on])[0] < near
        stripe = ((uu[ok] + vv[ok]) // 6) % 2 == 0
        paint = on & stripe
        rgb[paint] = 0.25 * rgb[paint] + 0.75 * np.array(WALL)
        pts.append(Xw); cols.append(rgb)
    P = np.concatenate(pts); RGB = (np.clip(np.concatenate(cols), 0, 1) * 255).astype(np.uint8)
    # frame: up from gravity, forward = camera heading at tau projected on the floor, origin under the camera
    Tw = g["poses"](tau)
    up = np.asarray(_geom_up(tm, k), float)
    fwd = Tw[:3, :3] @ np.array([0, 0, 1.0]); fwd -= (fwd @ up) * up; fwd /= np.linalg.norm(fwd)
    lat = np.cross(fwd, up)
    c = Tw[:3, 3]
    floor_h = float(c @ up - _floor_height(tm, k, up, c))
    def to3(Q):
        Q = np.atleast_2d(Q) - c
        return np.c_[Q @ lat, Q @ fwd, Q @ up + floor_h]
    P3 = to3(P)
    keep = (np.abs(P3[:, 0]) < 3.5) & (P3[:, 1] > -1.5) & (P3[:, 1] < 4.5) & (P3[:, 2] < 2.6) & (P3[:, 2] > -0.2)
    iso = Iso(P3[keep], yaw_deg=-30, elev_deg=28, W=1100, H=760)
    im = iso.render(P3[keep], RGB[keep], splat=2)
    fig, ax = plt.subplots(figsize=(8.5, 8.5 * iso.H / iso.W))
    ax.imshow(im, extent=[0, 1, 1, 0]); ax.set(xlim=(0, 1), ylim=(1, 0)); ax.axis("off")
    cam = np.array([g["poses"](t)[:3, 3] for t in np.linspace(float(g["t_w"].min()), float(g["t_w"].max()), 200)
                    if g["poses"](t) is not None])
    uv, _ = iso.project(to3(cam))
    ax.plot(uv[:, 0], uv[:, 1], color="k", lw=1.2, ls=":")
    dist = float(c @ n + dd_)
    foot = c - dist * n
    uvr, _ = iso.project(to3(c)); uvf, _ = iso.project(to3(foot))
    ax.plot([uvr[0, 0], uvf[0, 0]], [uvr[0, 1], uvf[0, 1]], color=ORANGE, lw=2.2)
    ax.plot(*uvr[0], marker="^", color="k", ms=10)
    ax.plot(*uvf[0], "o", color=ORANGE, ms=7)
    ax.text(uvr[0, 0] - 0.02, uvr[0, 1] - 0.03, "radar", ha="right", fontsize=9, bbox=dict(fc="w", ec="none", pad=1))
    mid = (uvr[0] + uvf[0]) / 2
    ax.text(mid[0] + 0.012, mid[1] - 0.012, f"{_pt(abs(dist), 3)} unid. no mapa\n{_pt(float(row.dist_radar_m), 3)} m no radar",
            fontsize=9, color="k", bbox=dict(fc="w", ec="0.7", pad=2))
    _save(fig, path, pdf=True)


def _geom_up(tm, k):
    P, tk, t_w, c2w, pl = RS.window_unit(tm, TAKE, k)
    return pl[0] / np.linalg.norm(pl[0])


def _floor_height(tm, k, up, c):
    P, tk, t_w, c2w, pl = RS.window_unit(tm, TAKE, k)
    n, d = pl
    nn = np.linalg.norm(n)
    return float(c @ up - (c @ n + d) / nn * np.sign(n @ up))


def fig_parado(path):
    """Still radar against the tags: (a) radar range vs tag range, one colour per tag; (b) the differences per tag."""
    import pandas as pd
    plt = _mpl()
    c = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "calib_moving.parquet")
    d = (c.r_meas - c.r_true) * 100
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.1]))
    cols = {0: BLUE, 1: ORANGE}
    for t, q in c.groupby("id"):
        a0.scatter(q.r_true, q.r_meas, s=7, alpha=0.5, lw=0, color=cols.get(int(t), GREY), label=f"tag {int(t) + 1}")
    lim = (0.4, 4.0)
    a0.plot(lim, lim, "k--", lw=0.9)
    a0.set(xlim=lim, ylim=lim, aspect="equal", xlabel="distância pela AprilTag (m)", ylabel="distância pelo radar (m)")
    a0.legend(fontsize=8, loc="upper left", markerscale=2)
    a0.set_title("(a) radar contra AprilTag")
    _comma(a0)
    bins = np.arange(-20, 20.1, 1)
    for t, q in c.groupby("id"):
        dq = (q.r_meas - q.r_true) * 100
        a1.hist(dq, bins=bins, histtype="step", lw=1.8, color=cols.get(int(t), GREY),
                label=f"tag {int(t) + 1}: mediana {_pt(float(np.median(dq)), 1)} cm")
    a1.axvline(0, color="k", lw=0.8)
    a1.axvspan(-2, 2, color="0.92", lw=0, zorder=0)
    a1.set(xlabel="radar − AprilTag (cm)", ylabel="avistamentos")
    a1.legend(fontsize=8, loc="upper left")
    a1.set_title("(b) diferença, por tag")
    _comma(a1)
    fig.tight_layout()
    _save(fig, path, pdf=True)
    return dict(n=len(c), within8=float((np.abs(d - d.mean()) <= 8).mean()))


def fig_metodos(W, path):
    """Mean and worst scale error of the evaluated Pi3X windows, per method, with how many windows each decided."""
    plt = _mpl()
    w = W[W.judged]
    rows = [("Rede", w.err_net, len(w)), ("R0", w.err_R0.dropna(), w.ok_R0.sum()), ("R1", w.err_R1.dropna(), w.ok_R1.sum()),
            ("P1", w.err_P1.dropna(), w.ok_P1.sum()), ("P1G", w.err_P1G, len(w))]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(rows))
    mean = [float(np.abs(e).mean()) for _, e, _ in rows]; mx = [float(np.abs(e).max()) for _, e, _ in rows]
    colors = ["w", "0.75", "0.75", "0.55", ORANGE]
    ax.bar(x - 0.2, mean, 0.38, color=colors, edgecolor="0.4", lw=1, label="erro médio")
    ax.bar(x + 0.2, mx, 0.38, color=colors, edgecolor="0.4", lw=1, hatch="///", label="pior janela")
    for xi, m_, M_, (_, _, nd) in zip(x, mean, mx, rows):
        ax.text(xi - 0.2, m_ + 0.6, _pt(m_, 1), ha="center", fontsize=8)
        ax.text(xi + 0.2, M_ + 0.6, _pt(M_, 1), ha="center", fontsize=8)
    labs = ["rede sozinha", "R0: eco\nmais forte", "R1: superfície\nmais próxima", "P1: planos,\npor janela",
            "P1G: votação\nglobal"]
    ax.set(xticks=x, xticklabels=[f"{l}\n({int(nd)}/{len(w)} janelas)" for l, (_, _, nd) in zip(labs, rows)],
           ylabel="erro de escala (%)", ylim=(0, max(mx) * 1.15))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.legend(fontsize=8, loc="upper right")
    _comma(ax, which="y")
    fig.tight_layout()
    _save(fig, path, pdf=True)


def fig_cdf(S, W, path):
    """Fraction of the tag sightings within a depth error, network alone vs radar scale vs the tags' own limit."""
    plt = _mpl()
    j = W[W.judged].window
    q = S[S.window.isin(j)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.linspace(0, 30, 301)
    for col, lab, kw in (("err_cm_rede", "rede sozinha", dict(color=GREY, ls="--", lw=2)),
                         ("err_cm_P1G", "escala do radar (P1G)", dict(color=ORANGE, lw=2.6)),
                         ("err_cm_tags_sem_a_tag", "escala das outras tags", dict(color=GREEN, lw=1.6, ls=":"))):
        e = q[col].abs().dropna().to_numpy()
        ax.plot(x, [(e <= v).mean() * 100 for v in x], label=lab, **kw)
    ax.axvline(8, color="0.5", lw=0.8)
    ax.text(8.3, 4, "±8 cm", fontsize=8, color="0.4")
    ax.set(xlim=(0, 30), ylim=(0, 100), xlabel="erro de distância da tag no mapa (cm)",
           ylabel="avistamentos com erro menor (%)")
    ax.legend(fontsize=8, loc="lower right")
    _comma(ax)
    fig.tight_layout()
    _save(fig, path, pdf=True)


def fig_redes(Wall, path):
    """The same method on four networks: mean and worst scale error, network alone -> radar (P1G)."""
    plt = _mpl()
    names = [("pi3x", "Pi3X"), ("mapanything", "MapAnything"), ("da3", "Depth Anything 3"), ("vggt", "VGGT")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, fn, title in ((axs[0], np.mean, "(a) erro médio"), (axs[1], np.max, "(b) pior janela")):
        for yi, (m, nm) in enumerate(names[::-1]):
            w = Wall[(Wall.model == m) & Wall.judged]
            r = float(fn(np.abs(w.err_P1G)))
            if m != "vggt":
                n_ = float(fn(np.abs(w.err_net)))
                ax.annotate("", xy=(r, yi), xytext=(n_, yi),
                            arrowprops=dict(arrowstyle="->", color="0.75", lw=1, shrinkA=5, shrinkB=5))
                ax.plot(n_, yi, ms=8, **BEFORE)
                ax.text(n_, yi + 0.22, _pt(n_, 1), ha="center", fontsize=8, color="0.45")
            ax.plot(r, yi, "o", color=ORANGE, ms=9)
            ax.text(r, yi - 0.38, _pt(r, 1), ha="center", fontsize=8, fontweight="bold")
        ax.set(yticks=range(len(names)), yticklabels=[nm for _, nm in names[::-1]], xlabel="erro de escala (%)",
               ylim=(-0.7, len(names) - 0.4))
        ax.set_xlim(left=0)
        ax.set_title(title)
        _comma(ax, which="x")
    axs[0].plot([], [], ms=7, label="rede sozinha", **BEFORE)
    axs[0].plot([], [], "o", color=ORANGE, ms=7, label="escala do radar (P1G)")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    _save(fig, path, pdf=True)


def fig0(tm, W, row, path):
    """The work at a glance, on real data (introduction): four keyframes of a window while the camera walks towards a
    wall (the wall found in the map, striped), the radar echoes over the same seconds with that wall's distance at the
    network's scale and at the radar's, and the scale error of every evaluated window, network vs radar."""
    global PAINT
    plt = _mpl()
    g, t0, tt, rr, X, dd, hit = _segment(tm, row)
    k, plane, s_r = int(row.janela), int(row.plano), float(row.escala_radar)
    a_s, b_s = float(row.t_ini_s), float(row.t_fim_s)
    kf = [int(i) for i in g["idx"] if a_s <= tm.t[int(i)] - t0 <= b_s]
    tk_ = np.array([tm.t[i] - t0 for i in kf])
    sel = [kf[int(np.argmin(np.abs(tk_ - x)))] for x in np.linspace(a_s, b_s, 4)]      # evenly spread in time
    fig = plt.figure(figsize=(12, 6.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.32, wspace=0.12)
    gb = gs[1, :].subgridspec(1, 2, width_ratios=[3, 1], wspace=0.28)
    PAINT = "stripes"
    for n, i in enumerate(sel):
        ax = fig.add_subplot(gs[0, n])
        m, _ = _wall_mask(tm, k, i, g["planes"][plane])
        _show_img(ax, i, m)
        ax.set_title(f"({'abcd'[n]}) t = {_pt(tm.t[i] - t0 - a_s, 1)} s", fontsize=9.5)
    PAINT = "solid"
    ax = fig.add_subplot(gb[0, 0])
    x = tt - (t0 + a_s)
    ax.imshow(np.clip(X, 0, 30).T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=30,
              extent=[x[0], x[-1], rr[0], rr[-1]], interpolation="nearest")
    ax.plot(x, dd, color=GREY, ls="--", lw=2.4, label="parede no mapa da rede (×1)")
    ax.plot(x, dd * s_r, color=ORANGE, lw=3, label=f"parede com a escala do radar (×{_pt(s_r, 3)})")
    for n, i in enumerate(sel):
        xi = tm.t[i] - t0 - a_s
        ax.axvline(xi, color=BLUE, lw=0.8, ls=":")
        ax.text(xi, 0.98, "abcd"[n], transform=ax.get_xaxis_transform(), ha="center", va="top", color=BLUE,
                fontsize=9, fontweight="bold", bbox=dict(fc="w", ec="none", pad=0.5))
    ax.set(xlim=(max(-0.4, x[0]), min(b_s - a_s + 0.4, x[-1])),
           ylim=(max(0.3, np.nanmin(dd) - 0.5), min(4.1, np.nanmax(dd) * s_r + 0.5)),
           xlabel="tempo (s)", ylabel="distância à câmera (m)")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="w", edgecolor="0.8", framealpha=0.95)
    _comma(ax)
    ax.set_title("(e) ecos do radar (mais escuro, mais forte) e a parede prevista pelo mapa", fontsize=10)
    ax2 = fig.add_subplot(gb[0, 1])
    w = W[W.judged]
    vals = [(w.err_net.abs().mean(), w.err_P1G.abs().mean()), (w.err_net.abs().max(), w.err_P1G.abs().max())]
    xs = np.arange(2)
    ax2.bar(xs - 0.18, [v[0] for v in vals], 0.34, color="w", edgecolor="0.6", lw=1.4, label="rede sozinha")
    ax2.bar(xs + 0.18, [v[1] for v in vals], 0.34, color=ORANGE, label="escala do radar")
    for xi, (a_, b_) in zip(xs, vals):
        ax2.text(xi - 0.18, a_ + 0.3, _pt(a_, 1), ha="center", fontsize=8.5, color="0.4")
        ax2.text(xi + 0.18, b_ + 0.3, _pt(b_, 1), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set(xticks=xs, xticklabels=["média", "pior janela"], ylabel="erro de escala (%)",
            ylim=(0, max(v[0] for v in vals) * 1.25))
    _comma(ax2, which="y")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title(f"(f) as {len(w)} janelas avaliadas", fontsize=10)
    _save(fig, path, pdf=True)


def fig3(tm, W, row, path, pdf=False):
    plt = _mpl()
    g, t0, tt, rr, X, dd, hit = _segment(tm, row)
    s_r, s_a, s_t = float(row.escala_radar), float(row.escala_alternativa), float(row.escala_tags)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    x = tt - tt[0]
    a0.imshow(np.clip(X, 0, 30).T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=30,
              extent=[x[0], x[-1], rr[0], rr[-1]], interpolation="nearest")
    a0.plot(x, dd * 1.0, color=GREY, ls="--", lw=2.6, label=f"×1 (escala da rede)")
    a0.plot(x, dd * s_a, color=SKY, ls="-.", lw=2.8, label=f"×{_pt(s_a, 3)} (2ª mais votada)")
    a0.plot(x, dd * s_r, color=ORANGE, lw=3.2, label=f"×{_pt(s_r, 3)} (escala escolhida)")
    lo = np.nanmin(dd) * min(1.0, s_a) - 0.4
    hi = np.nanmax(dd) * max(s_r, s_a) + 0.4
    a0.set(ylim=(max(0.3, lo), min(4.1, hi)), xlim=(x[0], x[-1]), xlabel="tempo (s)",
           ylabel="distância à câmera (m)")
    a0.legend(loc="upper right", fontsize=8, handlelength=3.5)
    _comma(a0)
    a0.set_title("(a) ecos do radar ao longo do tempo e a parede prevista")
    a1.fill_between(S_GRID, hit, color="0.82", lw=0)
    a1.plot(S_GRID, hit, color="0.3", lw=1.6)
    ymax = max(float(hit.max()) * 1.15, 10)
    a1.axvline(1.0, color=GREY, ls="--", lw=2.6, label="rede")
    a1.axvline(s_a, color=SKY, ls="-.", lw=2.8, label="2ª mais votada")
    a1.axvline(s_r, color=ORANGE, lw=4.0, label="escolhida")
    a1.axvline(s_t, color=GREEN, lw=2.2, dashes=(3, 2.5), label="AprilTags (validação)")      # dashed: the orange shows through
    a1.legend(loc="upper right", fontsize=8, handlelength=3.5)
    a1.set(xlim=(0.8, 1.4), ylim=(0, ymax), xlabel="escala candidata",
           ylabel="quadros com eco sobre a parede (%)")
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "×" + _pt(v, 1)))
    _comma(a1, which="y")
    a1.set_title("(b) votação")
    fig.tight_layout()
    _save(fig, path, pdf)
    k = int(row.janela)
    return (f"Por que votar, na janela {k}. (a) Intensidade dos ecos do radar (mais escuro = mais forte) enquanto a "
            f"câmera se aproxima de uma parede durante {_pt(row.t_fim_s - row.t_ini_s, 1)} s. As linhas são a "
            f"distância da parede tirada do mapa e multiplicada por três escalas: a da rede (×1), a escolhida "
            f"(×{_pt(s_r, 3)}) e a segunda mais votada (×{_pt(s_a, 3)}). Só a escolhida segue o mesmo eco durante "
            f"todo o trecho. (b) Para cada escala candidata, a fração dos "
            f"quadros do trecho com um eco forte a até 3 cm da parede prevista. A escala escolhida acerta "
            f"{_pt(row.acerto_radar * 100, 0)} % dos quadros, a da rede {_pt(row.acerto_rede * 100, 0)} % e a segunda "
            f"{_pt(row.acerto_alternativa * 100, 0)} %. As tags, que não entram no cálculo, dão ×{_pt(s_t, 3)}.")


def fig4(tm, W, path):
    plt = _mpl()
    ws = np.asarray(tm.fused["window_s"], float)
    ks = []
    for p in sorted((SRC / "cache").glob(f"{MODEL}__{TAKE}__*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        RS.estimate(meta | dict(frames=z["frames"], peaks=z["peaks"], covs=z["covs"], covsP=z["covsP"]), 1.0)
        ks.append(int(meta["k"]))
    sc = np.exp(RS.LOG_LO + (np.arange(RS.NBIN) + 0.5) * RS.DL)
    rows = np.array([RS._smooth(RS._shift(RS.HIST[(MODEL, TAKE, k)]["P1"], -int(round(np.log(ws[k]) / RS.DL))))
                     for k in ks])
    Hg = rows.sum(0)
    gsc, ok, ratio = RS.decide(_global_hist(ks, ws))
    xs = (sc >= 0.75) & (sc <= 1.35)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    edges = np.exp(RS.LOG_LO + np.arange(RS.NBIN + 1) * RS.DL)          # bins are uniform in log scale
    ib = np.flatnonzero(xs)
    a0.pcolormesh(edges[ib[0]:ib[-1] + 2], np.arange(len(ks) + 1) - 0.5, rows[:, xs], cmap=VOTE_CMAP,
                  vmin=0, vmax=np.percentile(rows[rows > 0], 99), shading="flat")
    a0.set_ylim(len(ks) - 0.5, -0.5)
    Wi = W.set_index("window")
    for y, k in enumerate(ks):
        if k in Wi.index and bool(Wi.loc[k, "judged"]):
            xt = float(Wi.loc[k, "s_tag"]) / ws[k]
            a0.plot([xt, xt], [y - 0.42, y + 0.42], color=GREEN, lw=2.2)
    a0.axvline(gsc, color=ORANGE, lw=1.4)
    a0.set(yticks=range(len(ks)), yticklabels=[str(k) for k in ks], ylabel="janela do mapa")
    a0.set_title("(a) votos de cada janela, levados à escala comum do percurso")
    a1.fill_between(sc[xs], Hg[xs], color=BLUE, alpha=0.25, lw=0)
    a1.plot(sc[xs], Hg[xs], color=BLUE, lw=1.2)
    a1.axvline(gsc, color=ORANGE, lw=1.6)
    a1.text(gsc, Hg[xs].max(), f"  g = ×{_pt(gsc, 3)}", color=ORANGE, va="top", fontweight="bold")
    a1.set(xlabel="escala comum do percurso", ylabel="soma dos votos")
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "×" + _pt(v, 2)))
    _comma(a1, which="y")
    a1.set_title("(b) soma de todas as janelas")
    fig.tight_layout()
    _save(fig, path, pdf=True)
    n_vote = int((rows.max(1) > 0.05 * rows.max()).sum())
    return (f"O percurso inteiro vota junto. O grafo de poses do mapa fundido, que só usa geometria, diz o tamanho "
            f"de cada janela em relação às outras, e com isso os votos de todas as janelas podem ser postos numa "
            f"escala comum. (a) Uma linha por janela, mais escuro = mais votos. As janelas que viram uma parede de "
            f"frente ({n_vote} de {len(ks)}) concordam na mesma faixa, e as linhas vazias são janelas sem parede no "
            f"feixe. Os traços verdes marcam onde as tags põem cada janela avaliada (referência de validação). (b) A "
            f"soma das linhas tem um pico único em g = ×{_pt(gsc, 3)}, e a escala de cada janela passa a ser g vezes o "
            f"tamanho dela no grafo de poses.")


def _global_hist(ks, ws):
    H = np.zeros(RS.NBIN)
    for k in ks:
        H += RS._shift(RS.HIST[(MODEL, TAKE, k)]["P1"], -int(round(np.log(ws[k]) / RS.DL)))
    return H


def fig5(W, path):
    plt = _mpl()
    g = W[W.judged].sort_values("window", ascending=False)
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axvspan(-2, 2, color="0.93", lw=0)
    ax.axvline(0, color="k", lw=0.8)
    for yi, (_, w) in zip(y, g.iterrows()):
        ax.annotate("", xy=(w.err_P1G, yi), xytext=(w.err_net, yi),
                    arrowprops=dict(arrowstyle="->", color="0.75", lw=1, shrinkA=5, shrinkB=5))
    ax.plot(g.err_net, y, ms=7, label="Pi3X sem ajuste", **BEFORE)
    ax.plot(g.err_P1G, y, "o", color=ORANGE, ms=9, label="com a escala do radar")
    ax.set(yticks=y, yticklabels=[str(int(k)) for k in g.window], ylabel="janela do mapa",
           xlabel="erro de escala contra as tags (%)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.0f}".replace("+0", "0").replace("-", "−")))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    fig.tight_layout()
    _save(fig, path, pdf=True)
    en, er = g.err_net.abs(), g.err_P1G.abs()
    worse = int((er > en).sum())
    return (f"Erro de escala de cada janela do mapa Pi3X contra as tags, sem ajuste (círculos vazios) e com a escala "
            f"do radar (pontos laranja). A faixa cinza marca ±2 %. Sem ajuste, o erro médio é de {_pt(en.mean(), 1)} % e o maior de "
            f"{_pt(en.max(), 1)} %. Com o radar, {_pt(er.mean(), 1)} % e {_pt(er.max(), 1)} %. O radar piora "
            f"{worse} das {len(g)} janelas, todas em que a rede já errava pouco.")


def fig6(tm, W, row, S, tags, path, pdf=False):
    import cv2
    plt = _mpl()
    k, i = int(row.janela), int(row.quadro_chave)
    s_r = float(W.set_index("window").loc[k, "s_P1G"])
    q = S[(S.window == k) & (S.keyframe == i)].sort_values("tag_z").reset_index(drop=True)
    T = tags[(tags["take"] == TAKE) & (tags.frame == int(tm.vf[i]))].drop_duplicates("id").set_index("id")
    Kd, Dd, Wd = C.camera_K()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(width_ratios=[1, 1.45]))
    _show_img(a0, i)
    labels = [chr(65 + n) for n in range(len(q))]
    for lab, (_, r) in zip(labels, q.iterrows()):
        if int(r["id"]) in T.index:
            t = T.loc[int(r["id"])]
            uv = cv2.undistortPoints(np.array([[[t.u, t.v]]], np.float64), Kd, Dd, P=Kd).reshape(2) * tm.res / Wd
            a0.plot(*uv, "o", ms=13, mfc="none", mec=GREEN, mew=2)
            a0.text(uv[0] + 9, uv[1] - 9, lab, color="w", fontsize=11, fontweight="bold",
                    bbox=dict(fc=GREEN, ec="none", pad=1.5))
    a0.set_title("(a) quadro-chave e tags")
    y = np.arange(len(q))[::-1]
    for yi, lab, (_, r) in zip(y, labels, q.iterrows()):
        x0, x1 = r.map_z, r.map_z * s_r
        a1.annotate("", xy=(x1, yi), xytext=(x0, yi),
                    arrowprops=dict(arrowstyle="->", color="0.75", lw=1, shrinkA=5, shrinkB=5))
        a1.plot(x0, yi, ms=8, **BEFORE)
        a1.plot(x1, yi, "o", color=ORANGE, ms=10)
        a1.plot(r.tag_z, yi, "x", color=GREEN, ms=11, mew=2.4)
        cm = lambda v: "0" if round(v) == 0 else f"{v:+.0f}".replace("-", "−")
        a1.text(1.02, yi, f"{cm((x0 - r.tag_z) * 100)} → {cm((x1 - r.tag_z) * 100)} cm",
                transform=a1.get_yaxis_transform(), va="center", fontsize=9)
    a1.plot([], [], "x", color=GREEN, ms=9, mew=2, label="AprilTag (pose pelo tamanho conhecido)")
    a1.plot([], [], ms=7, label="mapa sem ajuste", **BEFORE)
    a1.plot([], [], "o", color=ORANGE, ms=7, label="mapa com a escala do radar")
    lo = min(q.map_z.min(), q.tag_z.min()) - 0.25
    hi = max((q.map_z * s_r).max(), q.tag_z.max()) + 0.25
    a1.set(yticks=y, yticklabels=labels, ylim=(-0.7, len(q) - 0.3 + 0.9), xlim=(lo, hi),
           xlabel="distância da tag à câmera (m)")
    a1.legend(loc="upper left", fontsize=8, ncol=1)
    _comma(a1, which="x")
    a1.set_title("(b) distância de cada tag")
    fig.tight_layout()
    _save(fig, path, pdf)
    e0 = float(np.median(np.abs(q.map_z - q.tag_z)) * 100)
    e1 = float(np.median(np.abs(q.map_z * s_r - q.tag_z)) * 100)
    return (f"Uma janela antes e depois do radar (janela {k}). (a) Quadro-chave com as tags rotuladas. (b) Distância "
            f"de cada tag à câmera pela AprilTag (pose pelo tamanho conhecido, ×), pelo mapa Pi3X sem ajuste (círculo vazio) e pelo "
            f"mesmo mapa multiplicado pela escala que o radar escolheu, ×{_pt(s_r, 3)} (laranja). À direita, o erro de "
            f"cada tag antes e depois. A mediana cai de {_pt(e0, 1)} cm para {_pt(e1, 1)} cm. A escala não move nada "
            f"na imagem, só muda a que distância o mapa põe cada ponto.")


def _pick(df, n, by=None, per=2):
    out, cnt = [], {}
    for _, r in df.iterrows():
        key = r[by] if by else None
        if by and cnt.get(key, 0) >= per:
            continue
        cnt[key] = cnt.get(key, 0) + 1
        out.append(r)
        if len(out) >= n:
            break
    return out


CHOICE = {"fig2": 2, "fig3": 3, "fig6": 2}         # options picked in the gallery (Rafael, 3 Dec)
FINAL = {"fig2": "fig2_principio", "fig3": "fig3_por_que_votar", "fig6": "fig6_antes_depois"}


def all_figures(n=8, choice=None):
    choice = dict(CHOICE, **(choice or {}))
    import pandas as pd
    from .maps import TakeMaps
    if not (SEL / "selecao_A_antes_depois.csv").exists():
        select()
    A = pd.read_csv(SEL / "selecao_A_antes_depois.csv")
    B = pd.read_csv(SEL / "selecao_B_principio.csv")
    Cc = pd.read_csv(SEL / "selecao_C_votacao.csv")
    W = pd.read_csv(SRC / "windows.csv")
    W = W[(W.model == MODEL) & (W["take"] == TAKE)]
    S = pd.read_csv(SRC / "sightings.csv")
    S = S[(S.model == MODEL) & (S["take"] == TAKE)]
    tags = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "tags.parquet")
    tm = TakeMaps(TAKE, MODEL)
    cap = {}
    C.log("  figures 4, 5")
    fig1(FIG / "fig1_fluxo")
    fig_parado(FIG / "fig_radar_parado")
    fig_metodos(W, FIG / "fig_metodos")
    fig_cdf(S, W, FIG / "fig_cdf_tags")
    Wall = pd.read_csv(SRC / "windows.csv")
    fig_redes(Wall[Wall["take"] == TAKE], FIG / "fig_redes")
    cap["fig4"] = fig4(tm, W, FIG / "fig4_percurso_vota")
    cap["fig5"] = fig5(W, FIG / "fig5_erro_por_janela")
    cands = {"fig2": [], "fig3": [], "fig6": []}
    Bc = B[(B.tipo == "parede")]
    Bc = Bc.assign(vis=Bc.desloc_cm.abs() >= 15).sort_values(["ok", "vis", "margem_db"], ascending=False)
    Cw = Cc[(Cc.tipo == "parede") & (Cc.variacao_dist >= 0.3) & (Cc.acerto_radar >= 0.15) & (Cc.contraste >= 0.08)
            & (Cc.escala_alternativa > S_GRID[0] * 1.01) & (Cc.escala_alternativa < S_GRID[-1] / 1.01)]
    Aw = A[A.tags >= 2]
    jobs = ([("fig2", r) for r in _pick(Bc, n, "janela", 2)] + [("fig3", r) for r in _pick(Cw, n, "janela", 3)] +
            [("fig6", r) for r in _pick(Aw, n, "janela", 2)])
    for fig, r in C.bar(jobs, desc="  candidatos", unit="fig"):
        m = len(cands[fig]) + 1
        path = CAND / f"{fig}_opcao{m}"
        try:
            c = (fig2(tm, W, r, path) if fig == "fig2" else fig3(tm, W, r, path) if fig == "fig3"
                 else fig6(tm, W, r, S, tags, path))
        except Exception as ex:                                   # one bad candidate must not stop the gallery
            C.log(f"    {fig} {r.codigo}: {ex}")
            continue
        cands[fig].append(dict(opcao=m, codigo=r.codigo, legenda=c, png=path.with_suffix(".png").name))
        if m == choice[fig]:                                      # the chosen option, again as the final figure
            fn = dict(fig2=lambda: fig2(tm, W, r, FIG / FINAL[fig], pdf=True),
                      fig3=lambda: fig3(tm, W, r, FIG / FINAL[fig], pdf=True),
                      fig6=lambda: fig6(tm, W, r, S, tags, FIG / FINAL[fig], pdf=True))[fig]
            cap[fig] = fn()
            if fig == "fig3":                                     # the introduction's figure uses the same stretch
                fig0(tm, W, r, FIG / "fig0_visao_geral")
            if fig == "fig2":
                fig_iso(tm, W, r, FIG / "fig_iso_janela")
            if fig == "fig2":                                     # A/B: the same figure with a striped wall
                global PAINT
                PAINT = "stripes"
                fig2(tm, W, r, FIG / (FINAL[fig] + "_listras"), pdf=True)
                PAINT = "solid"
    (CAND / "candidatos.json").write_text(json.dumps(dict(cands=cands, caps=cap), ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    CHOICE_USED.update(choice)
    gallery(cap, cands)
    C.log(f"  gallery: {C.rel(FIG / 'galeria.html')}")


TITLES = {"fig2": "Figura 2: o princípio",
          "fig3": "Figura 3: por que votar", "fig4": "Figura 4: o percurso inteiro vota junto",
          "fig5": "Figura 5: resultado de todas as janelas", "fig6": "Figura 6: uma janela antes e depois"}
FILES = {"fig4": "fig4_percurso_vota.png", "fig5": "fig5_erro_por_janela.png", "fig2": FINAL["fig2"] + ".png",
         "fig3": FINAL["fig3"] + ".png", "fig6": FINAL["fig6"] + ".png"}


CHOICE_USED: dict = {}


def gallery(cap, cands):
    out = ["<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Figuras da estimação de escala pelo radar</title>",
           "<style>body{font-family:system-ui,sans-serif;max-width:1700px;margin:20px auto;padding:0 16px;color:#222}"
           "h2{margin-top:36px;border-top:2px solid #ddd;padding-top:14px}.grid{display:grid;"
           "grid-template-columns:repeat(2,1fr);gap:18px}.card{border:1px solid #ddd;border-radius:6px;padding:8px}"
           ".card img,.one img{width:100%}.one{max-width:950px}.cap{font-size:13px;line-height:1.4;color:#333}"
           ".tag{font-weight:bold;font-size:15px}code{background:#f3f3f3;padding:1px 4px}</style></head><body>",
           "<h1>Estimação de escala pelo radar: figuras e legendas</h1>",
           "<p>Pi3X, caminhada interna. A Figura 1 é a Figura 18 do TCC (radar parado, pessoa com tag). Nas "
           "Figuras 2, 3 e 6, a versão final usa a opção escolhida, e as outras ficam abaixo para comparar "
           "(make radar-figs RF_ARGS='--fig2 N --fig3 N --fig6 N').</p>"]
    for f in ("fig2", "fig3", "fig4", "fig5", "fig6"):
        out.append(f"<h2>{TITLES[f]}</h2>")
        if f in cap:
            out.append(f"<div class='one'><img src='{FILES[f]}'><p class='cap'>{html.escape(cap[f])}</p></div>")
        if f in cands:
            out.append(f"<h3>Opções (final = opção {CHOICE_USED.get(f, '-')})</h3><div class='grid'>")
            for c in cands[f]:
                out.append(f"<div class='card'><div class='tag'>Opção {c['opcao']} <code>{c['codigo']}</code></div>"
                           f"<img src='candidatos/{c['png']}'><p class='cap'>{html.escape(c['legenda'])}</p></div>")
            out.append("</div>")
    out.append("</body></html>")
    (FIG / "galeria.html").write_text("\n".join(out), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m analysis.radar_figs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", action="store_true", help="write the selection tables (selecao/selecao.html)")
    ap.add_argument("--all", action="store_true", help="every figure, with the candidates of 2, 3 and 6 "
                                                        "(figuras/galeria.html)")
    ap.add_argument("-n", type=int, default=8, help="candidates per figure")
    for f in ("fig2", "fig3", "fig6"):
        ap.add_argument(f"--{f}", type=int, default=None, help=f"option of the gallery used as the final {f}")
    a = ap.parse_args(argv)
    if a.select:
        select()
    if a.all:
        all_figures(a.n, {f: getattr(a, f) for f in ("fig2", "fig3", "fig6") if getattr(a, f)})
    if not (a.select or a.all):
        ap.print_help()


if __name__ == "__main__":
    main()
