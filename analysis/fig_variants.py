"""Variant gallery for the thesis' new figures: several visual styles of the same data, side by side, so the author
can pick one per figure. Colours are Okabe-Ito (safe for colour-blind readers) and every series also differs in
marker or line style.

    python -m analysis.fig_variants stats      # radar vs tag, methods, tag-error distribution, networks
    python -m analysis.fig_variants maps-prep  # renders the map windows (slow) -> variantes/cache_maps.pkl
    python -m analysis.fig_variants maps       # layouts of the map figure from the cache
    python -m analysis.fig_variants hero-prep  # data of the introduction figure (slow) -> variantes/cache_hero.pkl
    python -m analysis.fig_variants hero       # layouts of the introduction figure from the cache

Output: results/analysis-v7/radar_scale/figuras/variantes/<fig>_<A..>.png/.pdf and <fig>_grade.png."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import radar_figs as F
from . import radar_scale as RS

OUT = F.FIG / "variantes"
NET, RAD, REF, SKY, BLUE, VERM, PINK = "#7F7F7F", "#E69F00", "#009E73", "#56B4E9", "#0072B2", "#D55E00", "#CC79A7"
HOLLOW = dict(marker="o", ls="none", mfc="w", mec=NET, mew=1.5)
L_NET, L_RAD, L_REF = "rede sozinha", "escala do radar (P1G)", "escala das tags (ground truth)"
pt = F._pt
SNR_CMAP = "cividis"
HATCH = None             # style hook: hatch of shaded areas, so they survive a grey print
LANE: dict = {}          # style hook: edge colours of the boxes of figure 1 and of the flow chart (cam, radar, tags, fill)
CACHE = OUT              # the slow caches stay here whatever the output folder of a style run is


def _lane(key, default):
    return LANE.get(key, default)
NL = "\n"


def _data():
    Wall = pd.read_csv(F.SRC / "windows.csv")
    Wall = Wall[Wall["take"] == F.TAKE]
    W = Wall[Wall.model == F.MODEL]
    S = pd.read_csv(F.SRC / "sightings.csv")
    S = S[(S.model == F.MODEL) & (S["take"] == F.TAKE)]
    c = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "calib_moving.parquet")
    return W, Wall, S, c


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def grid(fig_name, letters, cols=2, title=""):
    """All variants of one figure in one image, each under a large letter."""
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(OUT / f"{fig_name}_{l}.png").convert("RGB") for l in letters]
    w = max(i.width for i in ims)
    ims = [i.resize((w, int(i.height * w / i.width))) if i.width != w else i for i in ims]
    rows = (len(ims) + cols - 1) // cols
    hs = [max(ims[r * cols + c].height for c in range(cols) if r * cols + c < len(ims)) for r in range(rows)]
    pad, top = 40, 110
    G = Image.new("RGB", (cols * (w + pad) + pad, top + sum(h + 90 for h in hs) + pad), "white")
    d = ImageDraw.Draw(G)
    try:
        f1 = ImageFont.truetype("DejaVuSans-Bold.ttf", 64); f2 = ImageFont.truetype("DejaVuSans.ttf", 44)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((pad, 25), title, fill="black", font=f2)
    y = top
    for r in range(rows):
        for c_ in range(cols):
            n = r * cols + c_
            if n >= len(ims):
                continue
            x = pad + c_ * (w + pad)
            d.text((x, y), letters[n], fill=(213, 94, 0), font=f1)
            G.paste(ims[n], (x, y + 80))
            d.rectangle([x - 8, y + 72, x + w + 8, y + 80 + hs[r] + 8], outline=(200, 200, 200), width=3)
        y += hs[r] + 90
    G.save(OUT / f"{fig_name}_grade.png")
    sm = min(1.0, 2200 / G.width, 3800 / G.height)
    G.resize((int(G.width * sm), int(G.height * sm))).save(OUT / f"{fig_name}_grade_small.png")


# ----------------------------------------------------------------------------------- Fig. 16: radar parado x tag
def f16(c):
    plt = F._mpl()
    rt, rm = c.r_true.to_numpy(), c.r_meas.to_numpy()
    d = (rm - rt) * 100
    mean = (rt + rm) / 2
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    medabs, w8 = float(np.median(np.abs(d))), float((np.abs(d) <= 8).mean() * 100)
    lim = (0.4, 4.0)
    cm = lambda v: pt(v, 1).replace("-", "−")

    def scatter(ax, **kw):
        ax.scatter(rt, rm, s=6, alpha=0.45, lw=0, color=BLUE, **kw)
        ax.plot(lim, lim, "k--", lw=0.9)
        ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="distância pela AprilTag (m)",
               ylabel="distância pelo radar (m)")
        F._comma(ax)

    # A: scatter + Bland-Altman
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    scatter(a0); a0.set_title("(a) radar contra AprilTag")
    a1.scatter(mean, d, s=6, alpha=0.45, lw=0, color=BLUE)
    for y, ls, lab in ((bias, "-", f"viés {cm(bias)} cm"), (lo, "--", f"limite inferior {cm(lo)} cm"),
                       (hi, "--", f"limite superior {cm(hi)} cm")):
        a1.axhline(y, color="k", ls=ls, lw=0.9)
        a1.text(0.99, y + 0.6, lab, transform=a1.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5,
                bbox=dict(fc="w", ec="none", pad=0.5, alpha=0.8))
    a1.set(xlim=lim, ylim=(-28, 24), xlabel="média entre radar e AprilTag (m)", ylabel="radar − AprilTag (cm)")
    a1.set_title("(b) diferença contra a média (Bland e Altman)")
    F._comma(a1)
    fig.tight_layout(); _save(fig, "f16_A")

    # B: density + difference along the distance (median and quartiles per 0.25 m)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    hb = a0.hexbin(rt, rm, gridsize=32, extent=(*lim, *lim), cmap="Blues", mincnt=1, lw=0.1)
    a0.plot(lim, lim, "k--", lw=0.9)
    a0.set(xlim=lim, ylim=lim, aspect="equal", xlabel="distância pela AprilTag (m)", ylabel="distância pelo radar (m)")
    cb = fig.colorbar(hb, ax=a0, shrink=0.8, pad=0.02); cb.set_label("avistamentos", fontsize=8)
    F._comma(a0); a0.set_title("(a) radar contra AprilTag")
    a1.axhspan(-4, 4, color="0.92", lw=0, zorder=0)
    a1.text(0.62, 4.6, "± 1 célula de distância (4 cm)", fontsize=7.5, color="0.35")
    a1.scatter(rt, d, s=5, alpha=0.3, lw=0, color="0.55")
    e = np.arange(0.5, 3.81, 0.25); xc = (e[:-1] + e[1:]) / 2
    q = [np.percentile(d[(rt >= a) & (rt < b)], [25, 50, 75]) if ((rt >= a) & (rt < b)).sum() >= 10
         else [np.nan] * 3 for a, b in zip(e[:-1], e[1:])]
    q = np.array(q)
    a1.fill_between(xc, q[:, 0], q[:, 2], color=RAD, alpha=0.35, lw=0, label="metade central")
    a1.plot(xc, q[:, 1], color=VERM, lw=2, marker="o", ms=4, label="mediana")
    a1.axhline(0, color="k", lw=0.8)
    a1.set(xlim=lim, ylim=(-25, 25), xlabel="distância pela AprilTag (m)", ylabel="radar − AprilTag (cm)")
    a1.legend(fontsize=7.5, loc="lower left")
    F._comma(a1); a1.set_title("(b) diferença ao longo da distância")
    fig.tight_layout(); _save(fig, "f16_B")

    # C: one panel, coloured by SNR, histogram of the difference as an inset
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    sc = ax.scatter(rt, rm, s=8, alpha=0.7, lw=0, c=np.clip(c.snr_db, 10, 40), cmap=SNR_CMAP)
    ax.plot(lim, lim, "k--", lw=0.9)
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="distância pela AprilTag (m)", ylabel="distância pelo radar (m)")
    F._comma(ax)
    cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02); cb.set_label("relação sinal-ruído (dB)", fontsize=8)
    ins = ax.inset_axes([0.58, 0.12, 0.4, 0.3])
    ins.hist(d, bins=np.arange(-20, 20.1, 1), color="0.5")
    ins.axvline(0, color="k", lw=0.8)
    ins.set_xlabel("radar − tag (cm)", fontsize=6.5, labelpad=1); ins.tick_params(labelsize=6.5); ins.set_yticks([])
    ins.set_title(f"|diferença| mediana {pt(medabs, 1)} cm", fontsize=7, fontweight="normal", loc="center")
    fig.tight_layout(); _save(fig, "f16_C")

    # D: scatter + pooled histogram with the numbers written in
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    scatter(a0); a0.set_title("(a) radar contra AprilTag")
    a1.axvspan(-8, 8, color="#E8F4FB", lw=0, zorder=0)
    a1.hist(d, bins=np.arange(-24, 24.1, 1), color=BLUE, alpha=0.85)
    a1.axvline(bias, color="k", lw=1.2)
    a1.text(0.99, 0.97, f"{len(d)} avistamentos\nviés {cm(bias)} cm\ndesvio-padrão {pt(sd, 1)} cm\n"
            f"{pt(w8, 0)} % entre ±8 cm\n(faixa azul)", transform=a1.transAxes, va="top", ha="right", fontsize=7.5,
            bbox=dict(fc="w", ec="0.8", pad=2))
    a1.set(xlim=(-24, 30), xlabel="radar − AprilTag (cm)", ylabel="avistamentos")
    F._comma(a1); a1.set_title("(b) distribuição da diferença")
    fig.tight_layout(); _save(fig, "f16_D")
    grid("f16", "ABCD", 2, "Figura 16: distância do radar parado contra as AprilTags (todas as tomadas juntas)")
    return dict(bias=bias, sd=sd, lo=lo, hi=hi, medabs=medabs, w8=w8, n=len(d))


# ----------------------------------------------------------------------------------- Fig. 20: methods
def f20(W):
    plt = F._mpl()
    w = W[W.judged]
    n = len(w)
    M = [("rede sozinha", w.err_net.abs(), NET), ("R0: eco mais forte", w.err_R0.abs(), "#BBBBBB"),
         ("R1: superfície mais próxima", w.err_R1.abs(), "#BBBBBB"), ("P1: planos, por janela", w.err_P1.abs(), SKY),
         ("P1G: votação global", w.err_P1G.abs(), RAD)]
    stats = [(lab, e.dropna().to_numpy(), col) for lab, e, col in M]

    # A: grouped bars
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(len(stats))
    for xi, (lab, e, col) in zip(x, stats):
        ax.bar(xi - 0.2, e.mean(), 0.38, color=col, edgecolor="0.3", lw=0.8)
        ax.bar(xi + 0.2, e.max(), 0.38, color="w", edgecolor=col if col != "#BBBBBB" else "0.5", lw=1.6, hatch="////")
        ax.text(xi - 0.2, e.mean() + 0.6, pt(e.mean(), 1), ha="center", fontsize=7.5)
        ax.text(xi + 0.2, e.max() + 0.6, pt(e.max(), 1), ha="center", fontsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="0.6", ec="0.3", label="erro médio"), Patch(fc="w", ec="0.4", hatch="////", label="pior janela")],
              fontsize=7.5)
    ax.set(xticks=x, xticklabels=[l.replace(": ", NL) + NL + f"({len(e)}/{n} janelas)" for l, e, _ in stats],
           ylabel="erro de escala (%)", ylim=(0, 44))
    ax.tick_params(axis="x", labelsize=7.5)
    F._comma(ax, which="y"); fig.tight_layout(); _save(fig, "f20_A")

    # B: every window as a dot, mean as a bar
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    rng = np.random.default_rng(0)
    MK = {"rede sozinha": ("o", "w", NET), "R0: eco mais forte": ("^", "0.7", "0.15"), "R1: superfície mais próxima": ("s", "0.7", "0.15"),
          "P1: planos, por janela": ("D", SKY, "0.15"), "P1G: votação global": ("o", RAD, "0.15")}
    for yi, (lab, e, col) in enumerate(stats[::-1]):
        mk, fc, ec = MK.get(lab, ("o", col, "0.15"))
        ax.scatter(e, yi + rng.uniform(-0.15, 0.15, len(e)), s=26, marker=mk, color=fc, edgecolor=ec, lw=0.9,
                   zorder=3)
        ax.plot([e.mean()] * 2, [yi - 0.32, yi + 0.32], color="k", lw=2.2, zorder=4)
        ax.text(41.5, yi, f"média {pt(e.mean(), 1)} %\n{len(e)}/{n} janelas", va="center", fontsize=7.5)
    ax.set(yticks=range(len(stats)), yticklabels=[l for l, _, _ in stats[::-1]], xlim=(0, 41),
           xlabel="erro de escala de cada janela (%)")
    ax.axvspan(0, 2, color="0.93", lw=0, zorder=0)
    F._comma(ax, which="x"); fig.tight_layout(); _save(fig, "f20_B")

    # C: dumbbell mean -> worst
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    for yi, (lab, e, col) in enumerate(stats[::-1]):
        c_ = col if col not in ("#BBBBBB",) else "0.55"
        ax.plot([e.mean(), e.max()], [yi, yi], color=c_, lw=2.5, solid_capstyle="round")
        ax.plot(e.mean(), yi, "o", color=c_, ms=9, mec="k", mew=0.6)
        ax.plot(e.max(), yi, "D", color="w", mec=c_, mew=2, ms=8)
        ax.text(e.mean(), yi + 0.28, pt(e.mean(), 1), ha="center", fontsize=7.5)
        ax.text(e.max(), yi + 0.28, pt(e.max(), 1), ha="center", fontsize=7.5)
    ax.plot([], [], "o", color="0.5", mec="k", ms=7, label="erro médio")
    ax.plot([], [], "D", color="w", mec="0.4", mew=2, ms=6, label="pior janela")
    ax.set(yticks=range(len(stats)), yticklabels=[f"{l} ({len(e)}/{n})" for l, e, _ in stats[::-1]],
           xlim=(0, 43), ylim=(-0.5, len(stats) - 0.3), xlabel="erro de escala (%)")
    ax.legend(fontsize=7.5, loc="lower right")
    F._comma(ax, which="x"); fig.tight_layout(); _save(fig, "f20_C")

    # D: table-like heat map, method x window
    ks = list(w.window.astype(int))
    A = np.array([[np.nan if pd.isna(v) else abs(v) for v in w[col]] for col in
                  ("err_net", "err_R0", "err_R1", "err_P1", "err_P1G")])
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    im = ax.imshow(np.where(np.isnan(A), np.nan, np.minimum(A, 15)), cmap="cividis_r", vmin=0, vmax=15, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="w", ec="0.85", hatch="///", lw=0))
                ax.text(j, i, "—", ha="center", va="center", fontsize=7, color="0.5")
            else:
                ax.text(j, i, pt(v, 1), ha="center", va="center", fontsize=7, color="w" if v > 7 else "k")
    ax.set(xticks=range(len(ks)), xticklabels=ks, yticks=range(5),
           yticklabels=[l.split(":")[0] for l, _, _ in stats], xlabel="janela do mapa avaliada")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02, extend="max"); cb.set_label("erro de escala (%)", fontsize=8)
    ax.text(1.0, -0.32, "— : o método não decide a janela", transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.tight_layout(); _save(fig, "f20_D")
    grid("f20", "ABCD", 2, "Figura 20: erro de escala por método (Pi3X, 11 janelas avaliadas)")


# ----------------------------------------------------------------------------------- Fig. 21: error at the tags
def f21(S):
    plt = F._mpl()
    ser = [("err_cm_rede", L_NET, dict(color=NET, ls="--", lw=2)),
           ("err_cm_P1G", L_RAD, dict(color=RAD, ls="-", lw=2.6)),
           ("err_cm_tags_sem_a_tag", L_REF, dict(color=REF, ls=":", lw=2.2))]
    E = {col: S[col].abs().dropna().to_numpy() for col, _, _ in ser}
    x = np.linspace(0, 30, 301)
    cdf = lambda e: np.array([(e <= v).mean() * 100 for v in x])
    out = {lab: (float(np.median(E[c])), float(np.percentile(E[c], 90)), float((E[c] <= 8).mean() * 100), len(E[c]))
           for c, lab, _ in ser}

    # A: ECDF, names written at the end of each line
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    at = {L_REF: (2.6, 89, "left"), L_RAD: (9.6, 76, "left"), L_NET: (16.5, 70, "left")}
    for c, lab, kw in ser:
        y = cdf(E[c]); ax.plot(x, y, **kw)
        xi, yi, ha = at[lab]
        ax.text(xi, yi, lab.replace(" (", "\n("), color=kw["color"] if lab != L_NET else "0.3", fontsize=8, fontweight="bold", ha=ha)
    ax.axvline(8, color="0.6", lw=0.8); ax.text(8.3, 3, "±8 cm", fontsize=7.5, color="0.4")
    ax.set(xlim=(0, 30), ylim=(0, 100), xlabel="erro de distância da tag no mapa (cm)",
           ylabel="avistamentos com erro menor (%)")
    F._comma(ax); fig.tight_layout(); _save(fig, "f21_A")

    # B: box plot with the points
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    rng = np.random.default_rng(1)
    for yi, (c, lab, kw) in enumerate(ser[::-1]):
        e = E[c]
        ax.boxplot(np.minimum(e, 40), positions=[yi], vert=False, widths=0.5, showfliers=False,
                   medianprops=dict(color="k", lw=2), boxprops=dict(color=kw["color"], lw=1.6),
                   whiskerprops=dict(color=kw["color"]), capprops=dict(color=kw["color"]), whis=(5, 95))
        ax.scatter(np.minimum(e, 40), yi + rng.uniform(-0.22, 0.22, len(e)), s=4, alpha=0.35, color=kw["color"], lw=0)
        ax.text(41, yi, f"mediana {pt(out[lab][0], 1)} cm", va="center", fontsize=7.5)
    ax.set(yticks=range(3), yticklabels=[lab for _, lab, _ in ser[::-1]], xlim=(0, 40),
           xlabel="erro de distância da tag no mapa (cm)")
    ax.text(1.0, -0.3, "caixa com a metade central, hastes de 5 % a 95 %", transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    F._comma(ax, which="x"); fig.tight_layout(); _save(fig, "f21_B")

    # C: three histograms on one scale
    fig, axs = plt.subplots(3, 1, figsize=(6.4, 4.4), sharex=True, sharey=True)
    for ax, (c, lab, kw) in zip(axs, ser):
        ax.hist(np.minimum(E[c], 30), bins=np.arange(0, 30.1, 1), color=kw["color"], alpha=0.85)
        ax.axvline(out[lab][0], color="k", lw=1.2)
        ax.text(0.99, 0.85, f"{lab}\nmediana {pt(out[lab][0], 1)} cm, {pt(out[lab][2], 0)} % até 8 cm",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
        ax.set_ylabel("avist.")
    axs[-1].set(xlim=(0, 30), xlabel="erro de distância da tag no mapa (cm; a última barra junta os maiores que 30)")
    F._comma(*axs, which="x"); fig.tight_layout(); _save(fig, "f21_C")

    # D: ECDF with the gain shaded, median and P90 marked
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    yN, yR = cdf(E["err_cm_rede"]), cdf(E["err_cm_P1G"])
    ax.fill_between(x, yN, yR, where=yR >= yN, color=RAD, alpha=0.12, lw=0)
    if HATCH:
        ax.fill_between(x, yN, yR, where=yR >= yN, facecolor="none", edgecolor=RAD, alpha=0.35, hatch=HATCH, lw=0)
    for c, lab, kw in ser:
        ax.plot(x, cdf(E[c]), label=lab, **kw)
        for p, mk in ((50, "o"), (90, "s")):
            v = np.percentile(E[c], p)
            if v <= 30:
                ax.plot(v, p, mk, color=kw["color"], ms=5, mec="k", mew=0.5)
    ax.axhline(50, color="0.85", lw=0.7, zorder=0); ax.axhline(90, color="0.85", lw=0.7, zorder=0)
    ax.text(30, 51, "mediana ", ha="right", fontsize=7, color="0.45"); ax.text(30, 91, "90 % ", ha="right", fontsize=7, color="0.45")
    ax.set(xlim=(0, 30), ylim=(0, 100), xlabel="erro de distância da tag no mapa (cm)",
           ylabel="avistamentos com erro menor (%)")
    ax.legend(fontsize=7.5, loc="lower right")
    F._comma(ax); fig.tight_layout(); _save(fig, "f21_D")
    grid("f21", "ABCD", 2, "Figura 21: erro de distância nas tags (Pi3X, 262 avistamentos)")
    return out


# ----------------------------------------------------------------------------------- Fig. 23: networks
NETS = [("pi3x", "Pi3X"), ("mapanything", "MapAnything"), ("da3", "Depth Anything 3"), ("vggt", "VGGT")]


def f23(Wall):
    plt = F._mpl()
    V = {}
    for m, nm in NETS:
        w = Wall[(Wall.model == m) & Wall.judged]
        V[nm] = dict(nm=(w.err_net.abs().mean(), w.err_net.abs().max()) if m != "vggt" else (np.nan, np.nan),
                     r=(w.err_P1G.abs().mean(), w.err_P1G.abs().max()))
    names = [nm for _, nm in NETS]
    XL = (0, 42)

    # A: one panel, mean (circle) and worst window (diamond)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for yi, nm in enumerate(names[::-1]):
        for off, j, mk in ((0.17, 0, "o"), (-0.17, 1, "D")):
            a, b = V[nm]["nm"][j], V[nm]["r"][j]
            y = yi + off
            if not np.isnan(a):
                ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="->", color="0.7", lw=1, shrinkA=5, shrinkB=5))
                ax.plot(a, y, marker=mk, ls="none", mfc="w", mec=NET, mew=1.5, ms=7)
                ax.text(a + 0.7, y, pt(a, 1), va="center", fontsize=7, color="0.4")
            ax.plot(b, y, marker=mk, ls="none", color=RAD, mec="k", mew=0.5, ms=8)
            ax.text(b - 0.7, y, pt(b, 1), va="center", ha="right", fontsize=7, fontweight="bold")
    ax.plot([], [], "o", color="0.6", ms=6, label="erro médio"); ax.plot([], [], "D", color="0.6", ms=6, label="pior janela")
    ax.plot([], [], ms=7, label=L_NET, **HOLLOW); ax.plot([], [], "o", color=RAD, mec="k", ms=7, label="com a escala do radar")
    ax.set(yticks=range(4), yticklabels=names[::-1], xlim=(-1.5, XL[1]), xlabel="erro de escala (%)")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    ax.text(V["VGGT"]["r"][1] + 1.5, 0, "sem escala própria", va="center", fontsize=7, color="0.4")
    F._comma(ax, which="x"); fig.tight_layout(); _save(fig, "f23_A")

    # B: grouped horizontal bars on one axis
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    h = 0.19
    for yi, nm in enumerate(names[::-1]):
        vals = [(V[nm]["nm"][0], "w", NET, "", "rede: média"), (V[nm]["r"][0], RAD, "k", "", "radar: média"),
                (V[nm]["nm"][1], "w", NET, "////", "rede: pior"), (V[nm]["r"][1], "#F5D79E", RAD, "////", "radar: pior")]
        for n_, (v, fc, ec, ht, _) in enumerate(vals):
            y = yi + (1.5 - n_) * h
            if np.isnan(v):
                ax.text(0.4, y, "sem escala própria", va="center", fontsize=6.5, color="0.5")
                continue
            ax.barh(y, v, h * 0.92, color=fc, edgecolor=ec, hatch=ht, lw=1)
            ax.text(v + 0.4, y, pt(v, 1), va="center", fontsize=6.5)
    from matplotlib.patches import Patch
    hs = [Patch(fc=fc, ec=ec, hatch=ht, label=lab) for fc, ec, ht, lab in
          (("w", NET, "", "rede sozinha, média"), (RAD, "k", "", "radar, média"),
           ("w", NET, "////", "rede sozinha, pior janela"), ("#F5D79E", RAD, "////", "radar, pior janela"))]
    ax.set(yticks=range(4), yticklabels=names[::-1], xlim=XL, xlabel="erro de escala (%)")
    ax.legend(handles=hs, fontsize=7, loc="lower right")
    F._comma(ax, which="x"); fig.tight_layout(); _save(fig, "f23_B")

    # C: the current two panels, now on the same scale
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True, sharex=True)
    for ax, j, title in ((axs[0], 0, "(a) erro médio"), (axs[1], 1, "(b) pior janela")):
        for yi, nm in enumerate(names[::-1]):
            a, b = V[nm]["nm"][j], V[nm]["r"][j]
            if not np.isnan(a):
                ax.annotate("", xy=(b, yi), xytext=(a, yi), arrowprops=dict(arrowstyle="->", color="0.7", lw=1, shrinkA=5, shrinkB=5))
                ax.plot(a, yi, ms=7, **HOLLOW); ax.text(a, yi + 0.25, pt(a, 1), ha="center", fontsize=7, color="0.4")
            ax.plot(b, yi, "o", color=RAD, mec="k", mew=0.5, ms=8)
            ax.text(b, yi - 0.4, pt(b, 1), ha="center", fontsize=7, fontweight="bold")
        ax.set(yticks=range(4), yticklabels=names[::-1], xlim=XL, ylim=(-0.7, 3.5), xlabel="erro de escala (%)")
        ax.set_title(title); F._comma(ax, which="x")
    axs[0].plot([], [], ms=6, label=L_NET, **HOLLOW); axs[0].plot([], [], "o", color=RAD, mec="k", ms=6, label="com o radar")
    axs[1].legend(*axs[0].get_legend_handles_labels(), fontsize=7, loc="lower right")
    fig.tight_layout(); _save(fig, "f23_C")

    # D: slope chart, before -> after, one colour per network
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    colors = dict(zip(names, (RAD, BLUE, REF, PINK)))
    marks = dict(zip(names, ("o", "s", "^", "D")))
    for ax, j, title in ((axs[0], 0, "(a) erro médio"), (axs[1], 1, "(b) pior janela")):
        for nm in names:
            a, b = V[nm]["nm"][j], V[nm]["r"][j]
            col, mk = colors[nm], marks[nm]
            if not np.isnan(a):
                ax.plot([0, 1], [a, b], color=col, lw=1.8, marker=mk, ms=6, mec="k", mew=0.4)
                ax.text(-0.06, a, pt(a, 1), ha="right", va="center", fontsize=7, color="0.3")
            else:
                ax.plot(1, b, marker=mk, color=col, ms=6, mec="k", mew=0.4)
        ys = sorted(((V[nm]["r"][j], nm) for nm in names))
        pos, last = [], -1e9
        for v, nm in ys:
            y_ = max(v, last + 2.2); pos.append((y_, v, nm)); last = y_
        for y_, v, nm in pos:
            ax.text(1.06, y_, f"{pt(v, 1)} {nm}", va="center", fontsize=7, color="0.15")
        ax.set(xticks=[0, 1], xticklabels=["rede\nsozinha", "com a escala\ndo radar"], xlim=(-0.3, 1.9), ylim=(0, 41),
               ylabel="erro de escala (%)")
        ax.set_title(title); F._comma(ax, which="y")
    fig.tight_layout(); _save(fig, "f23_D")
    grid("f23", "ABCD", 2, "Figura 23: o mesmo método em quatro redes (mesma escala no eixo do erro)")
    return V


def stats():
    W, Wall, S, c = _data()
    print("f16", f16(c))
    f20(W)
    print("f21", f21(S))
    print("f23", f23(Wall))




# ----------------------------------------------------------------------------------- map windows (3D renders)
PICKS = [("indoor_course/02_D1_tcc-2d-40mm-12fps", 5.176, "L3"), ("indoor_course/02_D1_tcc-2d-40mm-12fps", 37.0, "I1"),
         ("indoor_course/02_D1_tcc-2d-40mm-12fps", 69.866, "Q3"), ("indoor_course/03_D1_tcc-2d-40mm", 66.889, "Q5")]


def _cloud(tm, k, plane=None, stride=2):
    """Coloured points of map window k (network units); points on `plane` painted in blue stripes."""
    import matplotlib.pyplot as plt
    w = tm.window(k)
    pts, cols = [], []
    for j, i in enumerate(w["idx"]):
        i = int(i)
        d = w["depth"][j].astype(float); cf = w["conf"][j].astype(float)
        H = d.shape[0]; b = int(0.03 * H)
        vv, uu = np.mgrid[b:H - b:stride, b:H - b:stride]
        z = d[vv, uu]; c = cf[vv, uu]
        gy, gx = np.gradient(d)
        edge = (np.maximum(np.abs(gx), np.abs(gy)) / np.maximum(d, 1e-6))[vv, uu]
        ok = np.isfinite(z) & (z > 0) & (edge < 0.04)
        if ok.sum() < 10:
            continue
        ok &= c >= np.percentile(c[ok], 30)
        K = tm.K_of(i)
        X = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)[ok]
        T = w["c2w"][j]
        Xw = X @ T[:3, :3].T + T[:3, 3]
        img = plt.imread(F._img(i)).astype(float)
        img = img / 255 if img.max() > 1 else img
        rgb = img[np.clip(vv[ok], 0, img.shape[0] - 1), np.clip(uu[ok], 0, img.shape[1] - 1), :3]
        if plane is not None:
            n, dd_, tree, near = plane
            on = (np.abs(Xw @ n + dd_) < near / 2)
            on[on] = tree.query(Xw[on])[0] < near
            paint = on & (((uu[ok] + vv[ok]) // 6) % 2 == 0)
            rgb[paint] = 0.25 * rgb[paint] + 0.75 * np.array(F.WALL)
        pts.append(Xw); cols.append(rgb)
    return np.concatenate(pts), (np.clip(np.concatenate(cols), 0, 1) * 255).astype(np.uint8)


def _frame(tm, k, g, tau, s):
    """Local metric frame at time tau: x lateral, y forward (camera heading on the floor), z up from the floor."""
    Tw = g["poses"](tau)
    up = np.asarray(F._geom_up(tm, k), float)
    fwd = Tw[:3, :3] @ np.array([0, 0, 1.0]); fwd -= (fwd @ up) * up; fwd /= np.linalg.norm(fwd)
    lat = np.cross(fwd, up)
    c = Tw[:3, 3]
    floor_h = float(c @ up - F._floor_height(tm, k, up, c))

    def to3(Q):
        Q = np.atleast_2d(Q) - c
        return np.c_[Q @ lat, Q @ fwd, Q @ up + floor_h] * s
    return to3, c


def _render(tm, k, tau, s, plane=None, yaw=-30, elev=28, box=(3.5, -1.5, 4.5, 2.6), W_=1100, H_=760, extras=()):
    from .paper.iso import Iso
    g = F._geom(tm, k)
    P, RGB = _cloud(tm, k, plane)
    to3, c = _frame(tm, k, g, tau, s)
    P3 = to3(P)
    keep = (np.abs(P3[:, 0]) < box[0]) & (P3[:, 1] > box[1]) & (P3[:, 1] < box[2]) & (P3[:, 2] < box[3]) & (P3[:, 2] > -0.2)
    iso = Iso(P3[keep], yaw_deg=yaw, elev_deg=elev, W=W_, H=H_)
    im = iso.render(P3[keep], RGB[keep], splat=2)
    tw = np.linspace(float(g["t_w"].min()), float(g["t_w"].max()), 200)
    cam = np.array([g["poses"](t)[:3, 3] for t in tw if g["poses"](t) is not None])
    out = dict(img=im, W=iso.W, H=iso.H, cam=iso.project(to3(cam))[0], radar=iso.project(to3(c))[0][0],
               bar=iso.project(np.array([[0.3, -0.6, 0.0], [1.3, -0.6, 0.0]]))[0])
    # bird's-eye raster of the same points (1 cm), for the plan view
    Q = P3[keep & (P3[:, 2] < 2.0)]
    C_ = RGB[keep & (P3[:, 2] < 2.0)]
    res = 0.01
    ij = np.c_[((box[2] - Q[:, 1]) / res).astype(int), ((Q[:, 0] + box[0]) / res).astype(int)]
    Hh, Ww = int((box[2] - box[1]) / res), int(2 * box[0] / res)
    bev = np.full((Hh, Ww, 3), 255, np.uint8)
    o = np.argsort(Q[:, 2])
    m = (ij[:, 0] >= 0) & (ij[:, 0] < Hh - 1) & (ij[:, 1] >= 0) & (ij[:, 1] < Ww - 1)
    for di in (0, 1):
        for dj in (0, 1):
            bev[ij[o][m[o], 0] + di, ij[o][m[o], 1] + dj] = C_[o][m[o]]
    out.update(bev=bev, bev_extent=(-box[0], box[0], box[1], box[2]), cam_bev=to3(cam)[:, :2])
    for name, X in extras:
        out[name] = iso.project(to3(X))[0]
    return out


def maps_prep():
    """Windows 4 and 7 (evaluated by the tags; 7 had the largest error of the network) and the two windows of the
    pre-pivot picks Q3 and Q5; plus the whole fused map of the walk."""
    from .maps import TakeMaps, MAPS
    W, _, _, _ = _data()
    Wi = W.set_index("window")
    tm = TakeMaps(F.TAKE, F.MODEL)
    recs = {r.key: r for r in C.recordings(F.TAKE)}
    jobs = [(4, None), (7, None)]
    for key, t_rel, code in PICKS:
        if code in ("Q3", "Q5"):
            rd = C.load_radar(recs[key])
            tt = float(rd.t[0] + t_rel)
            i = int(tm.kf[np.argmin(np.abs(tm.t[tm.kf] - tt))])
            jobs.append((int(tm.owner[i][0]), tt))
    res = []
    for k, tt in jobs:
        g = F._geom(tm, k)
        if tt is None:
            tt = float(np.median(g["t_w"]))
        i = int(g["idx"][np.argmin(np.abs(tm.t[g["idx"]] - tt))])
        s_ = float(Wi.loc[k, "s_P1G"])
        r = _render(tm, k, tt, s_)
        import matplotlib.pyplot as plt
        r.update(k=k, i=i, s=s_, s_tag=float(Wi.loc[k, "s_tag"]), judged=bool(Wi.loc[k, "judged"]),
                 err_net=float(Wi.loc[k, "err_net"]), err=float(Wi.loc[k, "err_P1G"]), kf=plt.imread(F._img(i)))
        res.append(r)
        print("window", k, "scale", s_, flush=True)
    # whole walk: fused map (global units) x g = metres
    ws = np.asarray(tm.fused["window_s"], float)
    gg = float(np.median(W.s_P1G.to_numpy() / ws[W.window.to_numpy().astype(int)]))
    z = np.load(MAPS / "fused" / F.MODEL / F.TAKE / "fused.npz")
    X = z["xyz"].astype(float) * gg
    RGB = z["rgb"].astype(np.uint8) if z["rgb"].max() > 1 else (z["rgb"] * 255).astype(np.uint8)
    up = np.asarray(tm.fused["window_R"][4], float) @ np.asarray(F._geom_up(tm, 4), float)
    up /= np.linalg.norm(up)
    T = tm.fused["c2w"]
    cam = T[:, :3, 3] * gg
    camt = tm.t[tm.fused["keyframes"]]
    h = cam @ up
    fl = X @ up
    floor = float(np.percentile(fl[fl < np.median(h)], 3))
    C2 = cam - np.outer(h, up)
    Cc = C2 - C2.mean(0)
    _, _, Vt = np.linalg.svd(Cc, full_matrices=False)
    e1 = Vt[0] - (Vt[0] @ up) * up; e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    o = C2.mean(0)
    to3 = lambda Q: np.c_[(Q - o) @ e1, (Q - o) @ e2, Q @ up - floor]
    P3, cam3 = to3(X), to3(cam)
    keep = (P3[:, 2] > -0.3) & (P3[:, 2] < 2.3)
    kw = {}
    for k in range(len(ws)):
        sel = np.array([tm.owner[int(i)][0] == k for i in tm.fused["keyframes"]])
        if sel.any():
            kw[k] = cam3[sel].mean(0)
    whole = dict(P=P3[keep].astype(np.float32), rgb=RGB[keep], cam=cam3, camt=camt, kwin=kw, g=gg,
                 judged={int(k): bool(v) for k, v in Wi.judged.items()}, err={int(k): float(v) for k, v in Wi.err_P1G.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(win=res, whole=whole), open(OUT / "cache_maps.pkl", "wb"))
    print("g", gg, "points", int(keep.sum()))


def _iso_ax(ax, r, title=None, bar=True, path=True):
    ax.imshow(r["img"], extent=[0, 1, 1, 0]); ax.set(xlim=(0, 1), ylim=(1, 0)); ax.axis("off")
    if path:
        ax.plot(r["cam"][:, 0], r["cam"][:, 1], color="k", lw=1, ls=":")
        ax.plot(*r["radar"], marker="^", color="k", ms=7)
    if bar:
        b = r["bar"]
        ax.plot(b[:, 0], b[:, 1], color=VERM, lw=3, solid_capstyle="butt")
        ax.text(b[:, 0].mean(), b[:, 1].mean() + 0.04, "1 m", color=VERM, ha="center", va="top", fontsize=8,
                fontweight="bold", bbox=dict(fc="w", ec="none", pad=0.5, alpha=0.8))
    if title:
        ax.set_title(title, fontsize=8.5)


def _maps_title(r):
    tag = f"tags ×{pt(r['s_tag'], 3)}" if r["judged"] else "sem tags suficientes"
    return f"janela {r['k']}\nradar ×{pt(r['s'], 3)}, {tag}"


def maps():
    plt = F._mpl()
    Z = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))
    R, Wh = Z["win"], Z["whole"]
    n = len(R)
    # A: one row of oblique views
    fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 2.4))
    for ax, r, l in zip(axs, R, "abcd"):
        _iso_ax(ax, r, f"({l}) " + _maps_title(r))
    fig.tight_layout(); _save(fig, "fmap_A")
    # B: camera keyframe above, oblique view below
    fig, axs = plt.subplots(2, n, figsize=(2.6 * n, 4.6), gridspec_kw=dict(height_ratios=[1, 1.05]))
    for j, (r, l) in enumerate(zip(R, "abcd")):
        axs[0, j].imshow(r["kf"]); axs[0, j].axis("off"); axs[0, j].set_title(f"({l}) janela {r['k']}", fontsize=8.5)
        _iso_ax(axs[1, j], r, f"radar ×{pt(r['s'], 3)}" + (f", tags ×{pt(r['s_tag'], 3)}" if r["judged"] else ""))
    fig.tight_layout(); _save(fig, "fmap_B")
    # C: plan view with a 1 m grid
    fig, axs = plt.subplots(1, n, figsize=(2.3 * n, 2.9))
    for ax, r, l in zip(axs, R, "abcd"):
        x0, x1, y0, y1 = r["bev_extent"]
        ax.imshow(r["bev"], extent=[x0, x1, y0, y1])
        ax.plot(r["cam_bev"][:, 0], r["cam_bev"][:, 1], color="k", lw=1, ls=":")
        ax.plot(0, 0, "^", color="k", ms=7)
        ax.set_xticks(np.arange(-3, 3.1, 1)); ax.set_yticks(np.arange(-1, 4.1, 1))
        ax.grid(color="0.75", lw=0.5); ax.set_axisbelow(False)
        ax.set(xlim=(x0, x1), ylim=(y0, y1)); ax.tick_params(labelsize=7)
        ax.set_title(f"({l}) " + _maps_title(r), fontsize=7.5)
        F._comma(ax)
    axs[0].set_ylabel("à frente (m)", fontsize=8)
    for ax in axs:
        ax.set_xlabel("lateral (m)", fontsize=8)
    fig.tight_layout(); _save(fig, "fmap_C")
    # D: one large view and the others small beside it
    fig = plt.figure(figsize=(7.6, 4.0))
    gs = fig.add_gridspec(n - 1, 2, width_ratios=[2.2, 1], wspace=0.02, hspace=0.12)
    big = R[1]
    _iso_ax(fig.add_subplot(gs[:, 0]), big, "(a) " + _maps_title(big))
    for j, (r, l) in enumerate(zip([r for r in R if r is not big], "bcd")):
        _iso_ax(fig.add_subplot(gs[j, 1]), r, f"({l}) janela {r['k']}, ×{pt(r['s'], 3)}", bar=False)
    _save(fig, "fmap_D")
    _whole(plt, Wh)
    grid("fmap", "ABCDEF", 1, "Nova figura nos resultados: o mapa Pi3X em metros, com a escala do radar")


def _whole(plt, Wh):
    from .paper.iso import Iso
    P, rgb, cam = Wh["P"].astype(float), Wh["rgb"], Wh["cam"]
    lo, hi = cam[:, :2].min(0) - 1.8, cam[:, :2].max(0) + 1.8
    box = (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1])
    P, rgb = P[box], rgb[box]
    # E: plan view of the whole walk, 1 m grid, windows numbered (evaluated ones in green)
    m = P[:, 2] < 1.9
    Q, Cq = P[m], rgb[m]
    o = np.argsort(Q[:, 2])
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.scatter(Q[o, 0], Q[o, 1], c=Cq[o] / 255, s=1.2, lw=0, rasterized=True)
    ax.plot(cam[:, 0], cam[:, 1], color="k", lw=0.9, ls=":")
    for k, c in Wh["kwin"].items():
        ev = Wh["judged"].get(k, False)
        ax.text(c[0], c[1], str(k), fontsize=7, ha="center", va="center", color="w" if ev else "k",
                bbox=dict(boxstyle="circle,pad=0.2", fc=REF if ev else "w", ec="k", lw=0.5))
    ax.set_aspect("equal"); ax.grid(color="0.85", lw=0.5)
    ax.xaxis.set_major_locator(plt.MultipleLocator(1)); ax.yaxis.set_major_locator(plt.MultipleLocator(1))
    ax.set(xlabel="m", ylabel="m"); ax.tick_params(labelsize=7)
    ax.set_title(f"mapa fundido do percurso interno, vista de cima, escala do radar (g = ×{pt(Wh['g'], 3)})", fontsize=9)
    ax.text(0.0, -0.12, "círculos: centro de cada janela; verdes, as 11 avaliadas pelas tags", transform=ax.transAxes,
            fontsize=7.5, color="0.35")
    F._comma(ax); fig.tight_layout(); _save(fig, "fmap_E")
    # F: oblique view of the whole walk
    keep = P[:, 2] < 1.6
    iso = Iso(P[keep], yaw_deg=-35, elev_deg=45, W=1500, H=1000)
    im = iso.render(P[keep], rgb[keep], splat=2)
    fig, ax = plt.subplots(figsize=(7.6, 7.6 * iso.H / iso.W))
    ax.imshow(im, extent=[0, 1, 1, 0]); ax.set(xlim=(0, 1), ylim=(1, 0)); ax.axis("off")
    uv = iso.project(cam)[0]
    ax.plot(uv[:, 0], uv[:, 1], color="k", lw=0.9, ls=":")
    b = iso.project(np.array([[cam[0, 0], cam[0, 1], 0.0], [cam[0, 0] + 1, cam[0, 1], 0.0]]))[0]
    ax.plot(b[:, 0], b[:, 1], color=VERM, lw=3)
    ax.text(b[:, 0].mean(), b[:, 1].mean() - 0.02, "1 m", color=VERM, ha="center", fontsize=8, fontweight="bold")
    ax.set_title("mapa fundido do percurso interno em metros (escala do radar)", fontsize=9)
    _save(fig, "fmap_F")




# ----------------------------------------------------------------------------------- introduction figure (real data)
def _paint(img, mask):
    from scipy.ndimage import binary_erosion
    img = img.copy()
    H, Wd = mask.shape
    vv, uu = np.mgrid[0:H, 0:Wd]
    sel = (mask & (((uu + vv) // 7) % 2 == 0)) | (mask & ~binary_erosion(mask, iterations=2))
    img[sel] = 0.25 * img[sel] + 0.75 * np.array(F.WALL)
    return img


def _tag_pose(tm, i):
    """AprilTags in keyframe i (rectified, intrinsics K_of(i)): corners, the pose axes projected, distance."""
    import cv2
    import matplotlib.pyplot as plt
    im = plt.imread(F._img(i))
    im = (im * 255).astype(np.uint8) if im.max() <= 1 else im.astype(np.uint8)
    g = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    up = 2
    g2 = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(g2)
    K = np.asarray(tm.K_of(i), float)
    sizes = C.tag_sizes()
    out = []
    for cn, tid in zip(corners or [], (ids.ravel() if ids is not None else [])):
        tid = int(tid)
        if tid not in sizes:
            continue
        sz = sizes[tid]
        cn = cn.reshape(4, 2).astype(np.float64) / up
        obj = np.array([[-sz / 2, sz / 2, 0], [sz / 2, sz / 2, 0], [sz / 2, -sz / 2, 0], [-sz / 2, -sz / 2, 0]])
        ok, rv, tv = cv2.solvePnP(obj, cn, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        ax3 = np.array([[0, 0, 0], [sz, 0, 0], [0, sz, 0], [0, 0, -sz]], float)
        ax2, _ = cv2.projectPoints(ax3, rv, tv, K, None)
        out.append(dict(id=tid, corners=cn, axes=ax2.reshape(4, 2), dist=float(np.linalg.norm(tv)), size=sz))
    print("tags in keyframe", i, [(o["id"], round(o["dist"], 3)) for o in out], flush=True)
    return out


def hero_prep():
    import json
    import matplotlib.pyplot as plt
    from .maps import TakeMaps
    W, _, _, _ = _data()
    tm = TakeMaps(F.TAKE, F.MODEL)
    B = pd.read_csv(F.SEL / "selecao_B_principio.csv"); Cc = pd.read_csv(F.SEL / "selecao_C_votacao.csv")
    Bc = B[(B.tipo == "parede")]
    Bc = Bc.assign(vis=Bc.desloc_cm.abs() >= 15).sort_values(["ok", "vis", "margem_db"], ascending=False)
    Cw = Cc[(Cc.tipo == "parede") & (Cc.variacao_dist >= 0.3) & (Cc.acerto_radar >= 0.15) & (Cc.contraste >= 0.08)
            & (Cc.escala_alternativa > F.S_GRID[0] * 1.01) & (Cc.escala_alternativa < F.S_GRID[-1] / 1.01)]
    row2 = list(F._pick(Bc, 8, "janela", 2))[F.CHOICE["fig2"] - 1]
    row3 = list(F._pick(Cw, 8, "janela", 3))[F.CHOICE["fig3"] - 1]
    print("rows", row2.codigo, row3.codigo, flush=True)
    g, t0, tt, rr, X, dd, hit = F._segment(tm, row3)
    k3, pl3, s_r = int(row3.janela), int(row3.plano), float(row3.escala_radar)
    a_s, b_s = float(row3.t_ini_s), float(row3.t_fim_s)
    kf = [int(i) for i in g["idx"] if a_s <= tm.t[int(i)] - t0 <= b_s]
    tk_ = np.array([tm.t[i] - t0 for i in kf])
    sel = [kf[int(np.argmin(np.abs(tk_ - x)))] for x in np.linspace(a_s, b_s, 4)]
    imgs = []
    for i in sel:
        m, _ = F._wall_mask(tm, k3, i, g["planes"][pl3])
        im = plt.imread(F._img(i)).astype(float); im = im / 255 if im.max() > 1 else im
        imgs.append((tm.t[i] - t0 - a_s, _paint(im[..., :3], m)))
    # the map window with the wall and the perpendicular (figure 13's instant)
    k2, pl2 = int(row2.janela), int(row2.plano)
    g2 = F._geom(tm, k2)
    tau = float(g2["t_w"].min()) + float(row2.t_s)
    n, dd_, tree, near = g2["planes"][pl2]
    c = g2["poses"](tau)[:3, 3]
    foot = c - float(c @ n + dd_) * n
    iso = _render(tm, k2, tau, 1.0, plane=g2["planes"][pl2], extras=[("foot", foot[None, :])])
    # one radar frame at that instant
    t2, r2, X2 = F._radar_profiles(tau - 0.2, tau + 0.2)
    prof = X2[int(np.argmin(np.abs(t2 - tau)))]
    # the global vote (figure 18)
    ws = np.asarray(tm.fused["window_s"], float)
    ks = []
    for p in sorted((F.SRC / "cache").glob(f"{F.MODEL}__{F.TAKE}__*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        RS.estimate(meta | dict(frames=z["frames"], peaks=z["peaks"], covs=z["covs"], covsP=z["covsP"]), 1.0)
        ks.append(int(meta["k"]))
    sc = np.exp(RS.LOG_LO + (np.arange(RS.NBIN) + 0.5) * RS.DL)
    rows = np.array([RS._smooth(RS._shift(RS.HIST[(F.MODEL, F.TAKE, k)]["P1"], -int(round(np.log(ws[k]) / RS.DL))))
                     for k in ks])
    gsc, ok, ratio = RS.decide(F._global_hist(ks, ws))
    # a keyframe with tags on the floor (validation)
    recs = {r.key: r for r in C.recordings(F.TAKE)}
    rd = C.load_radar(recs[PICKS[0][0]])
    ttag = float(rd.t[0] + PICKS[0][1])
    itag = int(tm.kf[np.argmin(np.abs(tm.t[tm.kf] - ttag))])
    imtag = plt.imread(F._img(itag))
    tagpose = _tag_pose(tm, itag)
    w = W[W.judged]
    D = dict(imgs=imgs, tt=tt - (t0 + a_s), rr=rr, X=X, dd=dd, s_r=s_r, dur=b_s - a_s, iso=iso,
             d_map=float(row2.dist_mapa), d_rad=float(row2.dist_radar_m), r2=r2, prof=prof, sc=sc, rows=rows,
             Hg=rows.sum(0), g=float(gsc), imtag=imtag, win=w.window.astype(int).to_numpy(),
             e_net=w.err_net.to_numpy(), e_rad=w.err_P1G.to_numpy(), kf_sel=sel, raw=[plt.imread(F._img(i)) for i in sel],
             tagpose=tagpose, itag=itag)
    pickle.dump(D, open(OUT / "cache_hero.pkl", "wb"))
    print("ok g", gsc, flush=True)


def _p_cam(ax, D, n=1):
    ax.imshow(D["imgs"][n][1]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("0.6")


def _p_iso(ax, D, labels=True):
    r = D["iso"]
    ax.imshow(r["img"], extent=[0, 1, 1, 0]); ax.set(xlim=(0, 1), ylim=(1, 0)); ax.axis("off")
    ax.plot(r["cam"][:, 0], r["cam"][:, 1], color="k", lw=0.8, ls=":")
    a, b = r["radar"], r["foot"][0]
    ax.plot([a[0], b[0]], [a[1], b[1]], color=RAD, lw=2)
    ax.plot(*a, "^", color="k", ms=6); ax.plot(*b, "o", color=RAD, ms=5)
    if labels:
        ax.text((a[0] + b[0]) / 2 + 0.02, (a[1] + b[1]) / 2 - 0.03, f"{pt(D['d_map'], 3)} unid.", fontsize=7,
                bbox=dict(fc="w", ec="0.7", pad=1))


def _p_rt(ax, D, legend=True, small=False, lines=True):
    x, rr, X, dd = D["tt"], D["rr"], D["X"], D["dd"]
    ax.imshow(np.clip(X, 0, 30).T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=30,
              extent=[x[0], x[-1], rr[0], rr[-1]], interpolation="nearest")
    if not lines:
        legend = False
    else:
        ax.plot(x, dd, color=NET, ls="--", lw=1.8, label="parede no mapa (×1)")
        ax.plot(x, dd * D["s_r"], color=RAD, lw=2.4, label=f"com a escala do radar (×{pt(D['s_r'], 3)})")
    ax.set(xlim=(max(-0.4, x[0]), min(D["dur"] + 0.4, x[-1])),
           ylim=(max(0.3, np.nanmin(dd) - 0.4), min(4.1, np.nanmax(dd) * D["s_r"] + 0.4)))
    ax.set_xlabel("tempo (s)", fontsize=7 if small else 8); ax.set_ylabel("distância (m)", fontsize=7 if small else 8)
    ax.tick_params(labelsize=6.5 if small else 7)
    if legend:
        ax.legend(fontsize=6.5, loc="lower left", frameon=True, facecolor="w", edgecolor="0.8", framealpha=0.95)
    F._comma(ax)


def _p_vote(ax, D, small=False):
    sc, Hg, g = D["sc"], D["Hg"], D["g"]
    xs = (sc >= 0.8) & (sc <= 1.3)
    ax.fill_between(sc[xs], Hg[xs], color=BLUE, alpha=0.25, lw=0); ax.plot(sc[xs], Hg[xs], color=BLUE, lw=1.1)
    ax.axvline(1.0, color=NET, ls="--", lw=1.2)
    ax.axvline(g, color=RAD, lw=1.8)
    ax.text(g, Hg[xs].max() * 0.95, f" g = ×{pt(g, 3)}", color="k", fontsize=7, va="top")
    ax.set_yticks([]); ax.set_xlabel("escala comum do percurso", fontsize=7 if small else 8)
    ax.tick_params(labelsize=6.5 if small else 7)
    ax.xaxis.set_major_formatter(__import__("matplotlib.pyplot", fromlist=["x"]).FuncFormatter(lambda v, _: "×" + pt(v, 1)))
    ax.spines["left"].set_visible(False)


def _p_err(ax, D, small=False):
    o = np.argsort(-np.abs(D["e_net"]))
    y = np.arange(len(o))
    for yi, j in zip(y, o):
        ax.annotate("", xy=(abs(D["e_rad"][j]), yi), xytext=(abs(D["e_net"][j]), yi),
                    arrowprops=dict(arrowstyle="->", color="0.75", lw=0.8, shrinkA=3, shrinkB=3))
    ax.plot(np.abs(D["e_net"][o]), y, ms=4.5, **HOLLOW)
    ax.plot(np.abs(D["e_rad"][o]), y, "o", color=RAD, ms=5, mec="k", mew=0.4)
    ax.set_yticks(y); ax.set_yticklabels([str(k) for k in D["win"][o]], fontsize=6)
    ax.set_ylabel("janela", fontsize=7 if small else 8); ax.invert_yaxis()
    ax.set_xlabel("erro de escala (%)", fontsize=7 if small else 8); ax.tick_params(labelsize=6.5 if small else 7)
    ax.set_xlim(0, 14)
    F._comma(ax, which="x")


def _arrow(fig, x0, y0, x1, y1, color="0.35", ls="-"):
    from matplotlib.patches import FancyArrowPatch
    fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=12, color=color, lw=1.2, ls=ls))


def hero():
    plt = F._mpl()
    D = pickle.load(open(CACHE / "cache_hero.pkl", "rb"))
    ttl = dict(fontsize=8.5, loc="left", fontweight="bold")
    # A: one strip of five numbered steps
    fig = plt.figure(figsize=(12, 2.9))
    xs = [0.0, 0.19, 0.43, 0.64, 0.86]
    ws_ = [0.15, 0.18, 0.15, 0.14, 0.14]
    ax = [fig.add_axes([x, 0.2, w, 0.66]) for x, w in zip(xs, ws_)]
    _p_cam(ax[0], D); ax[0].set_title("(1) vídeo do celular", **ttl)
    _p_iso(ax[1], D); ax[1].set_title("(2) mapa da rede", **ttl)
    _p_rt(ax[2], D, legend=False, small=True); ax[2].set_title("(3) ecos do radar", **ttl)
    _p_vote(ax[3], D, small=True); ax[3].set_title("(4) votação global", **ttl)
    _p_err(ax[4], D, small=True); ax[4].set_title("(5) erro nas 11 janelas", **ttl)
    for i in range(4):
        _arrow(fig, xs[i] + ws_[i] + 0.004, 0.53, xs[i + 1] - (0.045 if i in (1, 3) else 0.006), 0.53)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=NET, ls="--", lw=1.8, label="escala da rede (×1)"),
          Line2D([], [], color=RAD, lw=2.4, label="escala do radar"),
          Line2D([], [], color=(0.0, 0.447, 0.698), lw=6, alpha=0.6, label="parede encontrada no mapa"),
          Line2D([], [], **HOLLOW, ms=5, label="rede sozinha"),
          Line2D([], [], marker="o", ls="none", color=RAD, mec="k", ms=5, label="com o radar")]
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "fhero_A")

    # B: two rows, larger panels, validation with the tags in the last panel
    fig = plt.figure(figsize=(10, 6.0))
    r1, r2 = 0.56, 0.08
    A1 = fig.add_axes([0.00, r1, 0.25, 0.36]); A2 = fig.add_axes([0.31, r1, 0.30, 0.36]); A3 = fig.add_axes([0.70, r1 + 0.04, 0.29, 0.32])
    B1 = fig.add_axes([0.05, r2 + 0.05, 0.26, 0.30]); B2 = fig.add_axes([0.40, r2 + 0.05, 0.24, 0.30]); B3 = fig.add_axes([0.73, r2, 0.25, 0.36])
    _p_cam(A1, D); A1.set_title("(1) vídeo do celular, parede em azul", **ttl)
    _p_iso(A2, D); A2.set_title("(2) mapa da rede e parede encontrada", **ttl)
    _p_rt(A3, D, legend=True); A3.set_title("(3) radar: ecos fortes em metros", **ttl)
    _p_vote(B1, D); B1.set_title("(4) votação global das janelas", **ttl)
    _p_err(B2, D); B2.set_title("(5) erro de escala por janela", **ttl)
    B3.imshow(D["imtag"]); B3.set_xticks([]); B3.set_yticks([])
    B3.set_title("(6) AprilTags: referência de validação", **ttl)
    for sp in B3.spines.values():
        sp.set_visible(True); sp.set_color(REF); sp.set_linewidth(1.6); sp.set_linestyle("--")
    _arrow(fig, 0.255, r1 + 0.18, 0.305, r1 + 0.18); _arrow(fig, 0.615, r1 + 0.18, 0.66, r1 + 0.18)
    _arrow(fig, 0.82, r1 - 0.03, 0.22, r2 + 0.40)
    _arrow(fig, 0.32, r2 + 0.2, 0.37, r2 + 0.2); _arrow(fig, 0.72, r2 + 0.2, 0.665, r2 + 0.2, color=REF, ls="--")
    _save(fig, "fhero_B")

    # C: the flow diagram, every box holding the real data of that step
    from matplotlib.patches import FancyBboxPatch
    Wh = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))["whole"]
    fig = plt.figure(figsize=(11.5, 5.2))
    def box(x, y, w, h, title, ec="0.4", ls="-", lw=1.1):
        fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, ec=ec, fc="none", ls=ls, lw=lw))
        fig.text(x + 0.008, y + h - 0.012, title, fontsize=8.5, fontweight="bold", va="top")
        return [x + 0.012, y + 0.02, w - 0.024, h - 0.075]
    b1 = box(0.01, 0.53, 0.16, 0.44, "Vídeo do celular", ec=BLUE)
    b2 = box(0.20, 0.53, 0.22, 0.44, "Mapa em janelas (rede)", ec=BLUE)
    b3 = box(0.01, 0.03, 0.16, 0.44, "Radar de 60 GHz", ec=RAD)
    b4 = box(0.20, 0.03, 0.22, 0.44, "Ecos fortes no tempo", ec=RAD)
    b5 = box(0.46, 0.27, 0.19, 0.44, "Votação global", ec=RAD, lw=1.8)
    b6 = box(0.69, 0.53, 0.30, 0.44, "Mapa em metros", ec="0.3")
    b7 = box(0.69, 0.03, 0.30, 0.44, "AprilTags: referência de validação", ec=REF, ls="--", lw=1.4)
    _p_cam(fig.add_axes(b1), D)
    _p_iso(fig.add_axes(b2), D)
    a3 = fig.add_axes([b3[0] + 0.035, b3[1] + 0.06, b3[2] - 0.035, b3[3] - 0.06])
    a3.plot(D["r2"], D["prof"], color="k", lw=0.8); a3.set_xlim(0.3, 4.1)
    a3.set_xlabel("distância (m)", fontsize=7); a3.set_ylabel("eco (dB)", fontsize=7); a3.tick_params(labelsize=6.5)
    F._comma(a3)
    a4 = fig.add_axes([b4[0] + 0.035, b4[1] + 0.06, b4[2] - 0.035, b4[3] - 0.06]); _p_rt(a4, D, legend=False, small=True)
    a5 = fig.add_axes([b5[0] + 0.005, b5[1] + 0.06, b5[2] - 0.01, b5[3] - 0.06]); _p_vote(a5, D, small=True)
    a6 = fig.add_axes(b6)
    P, rgb, cam = Wh["P"].astype(float), Wh["rgb"], Wh["cam"]
    lo, hi = cam[:, :2].min(0) - 1.2, cam[:, :2].max(0) + 1.2
    m = (P[:, 2] < 1.9) & (P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1])
    o = np.argsort(P[m][:, 2])
    a6.scatter(P[m][o, 0], P[m][o, 1], c=rgb[m][o] / 255, s=0.3, lw=0, rasterized=True)
    a6.plot(cam[:, 0], cam[:, 1], color="k", lw=0.6, ls=":")
    x0 = lo[0] + 0.3; y0 = lo[1] + 0.3
    a6.plot([x0, x0 + 1], [y0, y0], color=VERM, lw=3); a6.text(x0 + 0.5, y0 + 0.15, "1 m", color=VERM, ha="center", fontsize=7, fontweight="bold")
    a6.set_aspect("equal"); a6.axis("off")
    a7 = fig.add_axes([b7[0], b7[1], b7[2] * 0.42, b7[3]]); a7.imshow(D["imtag"]); a7.axis("off")
    a8 = fig.add_axes([b7[0] + b7[2] * 0.56, b7[1] + 0.06, b7[2] * 0.44, b7[3] - 0.06]); _p_err(a8, D, small=True)
    _arrow(fig, 0.175, 0.75, 0.195, 0.75); _arrow(fig, 0.175, 0.25, 0.195, 0.25)
    _arrow(fig, 0.425, 0.70, 0.455, 0.55); _arrow(fig, 0.425, 0.30, 0.455, 0.45)
    _arrow(fig, 0.655, 0.55, 0.685, 0.70)
    _arrow(fig, 0.84, 0.48, 0.84, 0.525, color=REF, ls="--")
    fig.text(0.845, 0.495, "valida", fontsize=7.5, color=REF)
    _save(fig, "fhero_C")
    grid("fhero", "ABC", 1, "Figura 1: o trabalho em uma figura, com dados reais")





def _p_tag(ax, D):
    im = D["imtag"]
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for t in D["tagpose"]:
        c = np.vstack([t["corners"], t["corners"][:1]])
        ax.plot(c[:, 0], c[:, 1], color="w", lw=2.6); ax.plot(c[:, 0], c[:, 1], color="k", lw=1.1)
        ax.plot(t["corners"][:, 0], t["corners"][:, 1], "o", ms=3.5, mfc="w", mec="k", mew=0.7)
        ax.text(t["corners"][:, 0].max() + 4, t["corners"][:, 1].mean(), f"{pt(t['dist'])} m", fontsize=7.5,
                color="k", va="center", bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.85))
    if D["tagpose"]:
        P = np.vstack([t["corners"] for t in D["tagpose"]])
        lo, hi = P.min(0), P.max(0)
        c, half = (lo + hi) / 2, max(hi - lo) / 2 * 1.45 + 12
        Hh, Ww = im.shape[:2]
        x0, x1 = max(0, c[0] - half * 1.25), min(Ww - 1, c[0] + half * 1.25)
        y0, y1 = max(0, c[1] - half), min(Hh - 1, c[1] + half)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)


def hero_final():
    """Figure 1 (variant C chosen by the author): raw video frame, raw radar echoes, the network's map window, the
    global vote, the window in metres and an AprilTag with its pose axes."""
    plt = F._mpl()
    from matplotlib.patches import FancyBboxPatch
    D = pickle.load(open(CACHE / "cache_hero.pkl", "rb"))
    Wm = {r["k"]: r for r in pickle.load(open(CACHE / "cache_maps.pkl", "rb"))["win"]}
    fig = plt.figure(figsize=(11.5, 5.2))
    def box(x, y, w, h, title, ec="0.4", ls="-", lw=1.1):
        fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                      transform=fig.transFigure, ec=ec, fc="none", ls=ls, lw=lw))
        fig.text(x + 0.008, y + h - 0.012, title, fontsize=8.5, fontweight="bold", va="top")
        return [x + 0.012, y + 0.02, w - 0.024, h - 0.075]
    b1 = box(0.01, 0.53, 0.16, 0.44, "Vídeo e IMU do celular", ec=_lane("cam", BLUE))
    b2 = box(0.20, 0.53, 0.22, 0.44, "Mapa em janelas (rede)", ec=_lane("cam", BLUE))
    b3 = box(0.01, 0.03, 0.16, 0.44, "Radar de 60 GHz", ec=_lane("radar", RAD))
    b4 = box(0.20, 0.03, 0.22, 0.44, "Ecos ao longo do tempo", ec=_lane("radar", RAD))
    b5 = box(0.46, 0.27, 0.19, 0.44, "Votação global", ec=_lane("radar", RAD), lw=1.8)
    b6 = box(0.69, 0.53, 0.30, 0.44, "Mapa em metros", ec="0.3")
    b7 = box(0.69, 0.03, 0.30, 0.44, "AprilTags: referência de validação", ec=_lane("tags", REF), ls="--", lw=1.4)
    fr = D["raw"][:3]                      # a deck of video frames
    for n_, im in enumerate(fr):
        w_ = b1[2] * 0.72; h_ = b1[3] * 0.72
        ad = fig.add_axes([b1[0] + n_ * (b1[2] - w_) / (len(fr) - 1), b1[1] + (len(fr) - 1 - n_) * (b1[3] - h_) / (len(fr) - 1), w_, h_])
        ad.imshow(im); ad.set_xticks([]); ad.set_yticks([])
        for sp in ad.spines.values():
            sp.set_visible(True); sp.set_color("0.4"); sp.set_linewidth(0.8)
    Zc = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))
    Wm.update({r["k"]: r for r in Zc.get("cand", [])})
    deck = [1, 3, 4]                       # a deck of map windows of the network, plain (no wall, no path)
    for n_, k in enumerate(deck):
        w_ = b2[2] * 0.62; h_ = b2[3] * 0.62
        ad = fig.add_axes([b2[0] + n_ * (b2[2] - w_) / (len(deck) - 1), b2[1] + (len(deck) - 1 - n_) * (b2[3] - h_) / (len(deck) - 1), w_, h_])
        ad.imshow(Wm[k]["img"]); ad.set_xticks([]); ad.set_yticks([])
        for sp in ad.spines.values():
            sp.set_visible(True); sp.set_color("0.6"); sp.set_linewidth(0.8)
    a3 = fig.add_axes([b3[0] + 0.035, b3[1] + 0.06, b3[2] - 0.035, b3[3] - 0.06])
    a3.plot(D["r2"], D["prof"], color="k", lw=0.8); a3.set_xlim(0.3, 4.1)
    a3.set_xlabel("distância (m)", fontsize=7); a3.set_ylabel("eco (dB)", fontsize=7); a3.tick_params(labelsize=6.5)
    F._comma(a3)
    a4 = fig.add_axes([b4[0] + 0.035, b4[1] + 0.06, b4[2] - 0.035, b4[3] - 0.06])
    _p_rt(a4, D, small=True, lines=False)
    a5 = fig.add_axes([b5[0] + 0.005, b5[1] + 0.06, b5[2] - 0.01, b5[3] - 0.06]); _p_vote(a5, D, small=True)
    r = Wm[4]
    a6 = fig.add_axes(b6); _iso_ax(a6, r)
    a6.text(0.99, 0.02, f"janela 4, ×{pt(r['s'], 3)}", transform=a6.transAxes, ha="right", fontsize=7.5)
    _p_tag(fig.add_axes(b7), D)
    _arrow(fig, 0.175, 0.75, 0.195, 0.75); _arrow(fig, 0.175, 0.25, 0.195, 0.25)
    _arrow(fig, 0.425, 0.70, 0.455, 0.55); _arrow(fig, 0.425, 0.30, 0.455, 0.45)
    _arrow(fig, 0.655, 0.55, 0.685, 0.70)
    _arrow(fig, 0.84, 0.48, 0.84, 0.525, color=_lane("tags", REF), ls="--")
    fig.text(0.845, 0.495, "valida", fontsize=7.5, color=_lane("tags", REF))
    # the map places the radar at every radar frame: sync by the beeps + radar-camera calibration
    _arrow(fig, 0.31, 0.525, 0.31, 0.475, color="0.3", ls=":")
    fig.text(0.316, 0.5, "pose do radar em cada quadro\n(sincronização)", fontsize=6.5,
             va="center", color="0.25", linespacing=1.0)
    _save(fig, "fhero_final")


FMAP_WINDOWS = [4, 15, 21]


def maps_final(ws=None):
    """The chosen layout (B: camera keyframe above, oblique view below) for the windows in FMAP_WINDOWS."""
    plt = F._mpl()
    Z = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))
    R = {r["k"]: r for r in Z["win"] + Z.get("cand", [])}
    ws = ws or FMAP_WINDOWS
    n = len(ws)
    fig, axs = plt.subplots(2, n, figsize=(3.6 * n, 5.6), gridspec_kw=dict(height_ratios=[1, 1.1]))
    for j, (k, l) in enumerate(zip(ws, "abcd")):
        r = R[k]
        axs[0, j].imshow(r["kf"]); axs[0, j].axis("off"); axs[0, j].set_title(f"({l}) janela {k}", fontsize=9)
        _iso_ax(axs[1, j], r, f"radar ×{pt(r['s'], 3)}" + (f", tags ×{pt(r['s_tag'], 3)}" if r["judged"]
                                                           else ", sem tags suficientes"), bar=False)
    fig.tight_layout(); _save(fig, "fmap_final")


def maps_cand():
    """Other windows evaluated by the tags, as candidates for the map figure."""
    from .maps import TakeMaps
    import matplotlib.pyplot as plt
    W, _, _, _ = _data()
    Wi = W.set_index("window")
    tm = TakeMaps(F.TAKE, F.MODEL)
    Z = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))
    have = {r["k"] for r in Z["win"] + Z.get("cand", [])}
    cand = Z.get("cand", [])
    for k in [int(k) for k in W[W.judged].window if int(k) not in have]:
        g = F._geom(tm, k)
        tt = float(np.median(g["t_w"]))
        i = int(g["idx"][np.argmin(np.abs(tm.t[g["idx"]] - tt))])
        s_ = float(Wi.loc[k, "s_P1G"])
        r = _render(tm, k, tt, s_)
        r.update(k=k, i=i, s=s_, s_tag=float(Wi.loc[k, "s_tag"]), judged=True, err_net=float(Wi.loc[k, "err_net"]),
                 err=float(Wi.loc[k, "err_P1G"]), kf=plt.imread(F._img(i)))
        cand.append(r)
        Z["cand"] = cand
        pickle.dump(Z, open(OUT / "cache_maps.pkl", "wb"))
        print("candidate", k, flush=True)


def maps_cand_grid():
    plt = F._mpl()
    Z = pickle.load(open(CACHE / "cache_maps.pkl", "rb"))
    R = sorted(Z["win"] + Z.get("cand", []), key=lambda r: r["k"])
    n = len(R); cols = 4; rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(2 * rows, cols, figsize=(3.0 * cols, 2.8 * 2 * rows))
    for a in axs.ravel():
        a.axis("off")
    for j, r in enumerate(R):
        q, c = divmod(j, cols)
        axs[2 * q, c].imshow(r["kf"]); axs[2 * q, c].set_title(f"janela {r['k']}", fontsize=10, fontweight="bold")
        _iso_ax(axs[2 * q + 1, c], r, f"radar ×{pt(r['s'], 3)}" + (f", tags ×{pt(r['s_tag'], 3)}" if r["judged"] else ""))
    fig.tight_layout(); _save(fig, "fmap_candidatas")


FINAL = {  # chosen variant -> name of the figure in tcc1/figures/tcc2
    "fhero_final": "1-1_fluxo", "f16_C": "6-1_radar_tag", "f20_B": "6-4b_metodos", "f21_D": "6-5b_cdf",
    "f23_C": "6-6_redes", "fmap_final": "6-7_mapas", "fmetodo": "4-0_fluxo_metodo"}


def final():
    import shutil
    for src, name in FINAL.items():
        for ext in (".png", ".pdf"):
            shutil.copy(OUT / f"{src}{ext}", F.FIG / f"{name}{ext}")
    print("copied to", F.FIG)


def _fit(fig, ax, items, margin=1.6):
    """Shrink the text of every box until it fits inside the box (width in data units)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t, w in items:
        for _ in range(30):
            bb = t.get_window_extent(r)
            x0, x1 = inv.transform([[bb.x0, 0], [bb.x1, 0]])[:, 0]
            if x1 - x0 <= w - margin:
                break
            t.set_fontsize(t.get_fontsize() * 0.95)


def metodo():
    """Flow chart of the whole method, from the recordings to the results, with the section of every step."""
    plt = F._mpl()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.6, 10.9))
    ax.set(xlim=(0, 100), ylim=(0, 145)); ax.axis("off")
    LIGHT = _lane("fill", "#FDF3E1")

    FIT = []

    def box(cx, cy, w, h, title, body, ec="0.35", fc="w", ls="-", lw=1.0):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    ec=ec, fc=fc, ls=ls, lw=lw, zorder=2))
        t1 = ax.text(cx, cy + h / 2 - 1.6, title, ha="center", va="top", fontsize=7.3, fontweight="bold", zorder=3)
        t2 = ax.text(cx, cy + h / 2 - 4.6, body, ha="center", va="top", fontsize=6.7, color="0.2", linespacing=1.15, zorder=3)
        FIT.extend([(t1, w), (t2, w)])

    def arrow(*pts, color="0.3", ls="-", lw=1.0):
        pts = list(pts)
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=1)
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # stages (bands) and lanes
    bands = [(122, 139, "Coleta\n(4.1, 4.2)"), (95.5, 121.5, "Preparação\n(4.3, 4.4, 4.5.1)"),
             (62, 95, "Mapa e ecos\n(4.5, 4.6.1)"), (17, 62, "Estimação da escala\n(4.6)"),
             (0, 16.5, "Validação e\nresultados\n(4.7, cap. 5)")]
    for n, (y0, y1, lab) in enumerate(bands):
        if n % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y0), 100, y1 - y0, fc="0.965", ec="none", zorder=0))
        ax.text(5.5, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=7.5, color="0.3",
                fontweight="bold", linespacing=1.1)
    for x, lab, c in ((29, "Câmera e IMU", _lane("cam", BLUE)), (58, "Radar", _lane("radar", VERM)), (88.5, "AprilTags", _lane("tags", REF))):
        ax.text(x, 142.5, lab, ha="center", va="center", fontsize=8.5, fontweight="bold", color=c)

    # boxes
    box(29, 130, 30, 12, "Celular", "vídeo de 1440 × 1440 pixels\n30 quadros/s\nIMU: gravidade e giroscópio", ec=_lane("cam", BLUE))
    box(60.5, 130, 25, 12, "Radar RD-61", "60 GHz, 1 TX e 3 RX\nperfil de distância por quadro", ec=_lane("radar", VERM))
    box(88.5, 130, 20, 12, "AprilTags", "35 tags 36h11\nde 40 a 150 mm", ec=_lane("tags", REF), ls="--")
    ax.text(45, 138.2, "5 tomadas: piloto, duas paradas, caminhadas interna e externa", ha="center", fontsize=6.5,
            color="0.35", style="italic")
    box(45, 116, 58, 7, "Sincronização pelos bipes (4.3)", "conferida pelo giroscópio, pelo eco do piso e pelo Doppler")
    box(29, 102, 30, 9, "Quadros-chave (4.5.1)", "fluxo óptico, sem distorção\n518 × 518 pixels", ec=_lane("cam", BLUE))
    box(88.5, 112, 20, 9, "Pose das tags", "cantos e PnP\ndistância em metros", ec=_lane("tags", REF), ls="--")
    box(76, 101, 24, 10, "Calibração (4.4)", "radar-câmera, com a pessoa\ncom tags (tomadas paradas)", ec="0.35")
    box(29, 90, 30, 9, "Reconstrução por janelas (4.5.2)", "Pi3X e mais três redes\n48 quadros-chave, 12 compartilhados", ec=_lane("cam", BLUE))
    box(29, 78.5, 30, 9, "Mapa fundido e grafo (4.5.3)", "fechamentos de laço\ntamanho relativo w_k de cada janela", ec=_lane("cam", BLUE))
    box(29, 67.5, 30, 8, "Plano do piso (4.5.5)", "vertical pela gravidade\nda IMU (4.5.4)", ec=_lane("cam", BLUE))
    box(58, 88, 24, 11, "Ecos fortes (4.6.1)", "15 dB sobre a mediana\nisolados e persistentes\n0,5 a 4 m, até 3 por quadro", ec=_lane("radar", VERM))
    box(58, 74, 22, 9, "Trilhas (4.6.1)", "ecos ligados entre\nquadros a até 6 cm", ec=_lane("radar", VERM))
    box(29, 56, 26, 9, "Planos grandes (4.6.2)", "RANSAC sequencial\naté 8 planos por janela", ec=_lane("cam", BLUE))
    box(50, 45.5, 62, 9, "Escala em um quadro (4.6.3)",
        "pose do radar pela pose da câmera interpolada e pela calibração\nrazão r / d no pé da perpendicular",
        ec=_lane("radar", VERM), fc=LIGHT)
    box(50, 34, 62, 9, "Votação por janela (4.6.4)",
        "Hough no logaritmo da escala, um voto por trilha\na janela decide ou se abstém (P1)", ec=_lane("radar", VERM), fc=LIGHT)
    box(50, 22.5, 62, 9, "Votação global (4.6.5)",
        "votos levados à escala comum pelo grafo de poses\nfator g e escala s_k = g · w_k de cada janela (P1G)", ec=_lane("radar", VERM), fc=LIGHT, lw=1.8)
    box(45, 8, 56, 11, "Resultados (cap. 5)",
        "erro de escala por janela e erro de distância nas tags,\ncontra a rede sozinha, R0, R1 e P1, radar parado contra as tags\ne as mesmas etapas em MapAnything, Depth Anything 3 e VGGT")
    box(88.5, 8, 22, 11, "Escala das tags (4.7)", "≥ 3 avistamentos\n11 de 23 janelas", ec=_lane("tags", REF), ls="--")

    # arrows
    arrow((29, 123.8), (29, 119.7)); arrow((60.5, 123.8), (60.5, 119.7))
    arrow((29, 112.3), (29, 106.7)); arrow((52, 112.3), (52, 93.7)); arrow((70, 112.3), (70, 106.2))
    arrow((88.5, 123.8), (88.5, 116.7), color=_lane("tags", REF), ls="--")
    arrow((84, 107.3), (83, 106.2), color=_lane("tags", REF), ls="--")
    arrow((29, 97.3), (29, 94.7)); arrow((29, 85.3), (29, 83.2)); arrow((29, 73.8), (29, 71.7))
    arrow((29, 63.3), (29, 60.7)); arrow((58, 82.3), (58, 78.7))
    arrow((58, 69.3), (58, 50.2))                                    # tracks -> per-frame scale
    arrow((79, 95.8), (79, 50.2))                                    # calibration -> radar pose
    arrow((44.2, 78.5), (45.3, 78.5), (45.3, 50.2))                  # poses -> radar pose
    arrow((29, 51.3), (29, 50.2))
    arrow((50, 40.7), (50, 38.8)); arrow((50, 29.2), (50, 27.3)); arrow((50, 17.7), (50, 13.7))
    arrow((13.8, 78.5), (12.5, 78.5), (12.5, 22.5), (18.8, 22.5))       # w_k -> global vote
    ax.text(12.0, 50, "tamanho relativo w_k", rotation=90, ha="right", va="center", fontsize=6.5, color="0.35")
    arrow((95, 107.3), (95, 13.7), color=_lane("tags", REF), ls="--")
    arrow((77.3, 8), (73.2, 8), color=_lane("tags", REF), ls="--")
    ax.text(75.3, 9.2, "valida", ha="center", fontsize=6.5, color=_lane("tags", REF))
    _fit(fig, ax, FIT)
    _save(fig, "fmetodo")


ORDER = [  # (file name in a style folder, label on the contact sheet)
    ("fhero_final", "Fig. 1  visão geral"), ("fmetodo", "Fig. 10  etapas do método"), ("13_iso", "Fig. 14  janela do mapa"),
    ("14_principio", "Fig. 15  o princípio"), ("f16_C", "Fig. 17  radar parado e tags"), ("17_votacao", "Fig. 18  votação"),
    ("18_percurso", "Fig. 19  votação global"), ("19_erro_janelas", "Fig. 20  erro por janela"),
    ("f20_B", "Fig. 21  métodos"), ("f21_D", "Fig. 22  erro nas tags"), ("22_antes_depois", "Fig. 23  antes e depois"),
    ("fmap_final", "Fig. 24  mapas"), ("f23_C", "Fig. 25  quatro redes")]


def estilos(names=("atual", "sobrio", "mono", "terroso")):
    """Every matplotlib figure of the thesis in each style of fig_style, into variantes/estilos/<style>/ (the
    figures used by the thesis are not touched)."""
    global OUT
    from . import fig_style as S
    from .maps import TakeMaps
    base = OUT
    me = sys.modules[__name__]
    W, Wall, Sg, c = _data()
    tm = TakeMaps(F.TAKE, F.MODEL)
    A = pd.read_csv(F.SEL / "selecao_A_antes_depois.csv"); B = pd.read_csv(F.SEL / "selecao_B_principio.csv")
    Cc = pd.read_csv(F.SEL / "selecao_C_votacao.csv")
    Bc = B[(B.tipo == "parede")]
    Bc = Bc.assign(vis=Bc.desloc_cm.abs() >= 15).sort_values(["ok", "vis", "margem_db"], ascending=False)
    Cw = Cc[(Cc.tipo == "parede") & (Cc.variacao_dist >= 0.3) & (Cc.acerto_radar >= 0.15) & (Cc.contraste >= 0.08)
            & (Cc.escala_alternativa > F.S_GRID[0] * 1.01) & (Cc.escala_alternativa < F.S_GRID[-1] / 1.01)]
    row2 = list(F._pick(Bc, 8, "janela", 2))[F.CHOICE["fig2"] - 1]
    row3 = list(F._pick(Cw, 8, "janela", 3))[F.CHOICE["fig3"] - 1]
    rowA = list(F._pick(A[A.tags >= 2], 8, "janela", 2))[F.CHOICE["fig6"] - 1]
    S6 = pd.read_csv(F.SRC / "sightings.csv")
    S6 = S6[(S6.model == F.MODEL) & (S6["take"] == F.TAKE)]
    tags = pd.read_parquet(C.RESULTS / "analysis-v4" / "tables" / "tags.parquet")
    for name in names:
        S.apply(name, F, me)
        OUT = base / "estilos" / name
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            hero_final(); metodo(); maps_final()
            f16(c); f20(W); f21(Sg); f23(Wall)
            F.PAINT = "stripes"; F.fig2(tm, W, row2, OUT / "14_principio"); F.PAINT = "solid"
            F.fig3(tm, W, row3, OUT / "17_votacao"); F.fig4(tm, W, OUT / "18_percurso"); F.fig5(W, OUT / "19_erro_janelas")
            F.fig6(tm, W, rowA, S6, tags, OUT / "22_antes_depois")
            F.fig_iso(tm, W, row2, OUT / "13_iso")
        finally:
            S.apply("atual", F, me)
            OUT = base
        print("style", name, flush=True)


def sheets(names=("atual", "sobrio", "mono", "terroso"), extra=None):
    """One contact sheet per style: every figure of ORDER (plus the Typst figures of `extra`), small, labelled."""
    from PIL import Image, ImageDraw, ImageFont
    from . import fig_style as S
    f1 = ImageFont.truetype("DejaVuSans-Bold.ttf", 34); f2 = ImageFont.truetype("DejaVuSans.ttf", 26)
    for name in names:
        d = OUT / "estilos" / name
        items = [(d / f"{f}.png", lab) for f, lab in ORDER] + [(p, lab) for p, lab in (extra or {}).get(name, [])]
        items = [(p, lab) for p, lab in items if Path(p).exists()]
        cw, cols = 720, 4
        ims = []
        for p, lab in items:
            im = Image.open(p).convert("RGB")
            s_ = min(cw / im.width, 620 / im.height)
            ims.append((im.resize((int(im.width * s_), int(im.height * s_))), lab))
        rows = (len(ims) + cols - 1) // cols
        rh = [max(im.height for im, _ in ims[r * cols:(r + 1) * cols]) + 60 for r in range(rows)]
        G = Image.new("RGB", (cols * (cw + 30) + 30, 90 + sum(rh)), "white")
        dr = ImageDraw.Draw(G)
        dr.text((30, 25), f"Estilo: {S.NAMES[name]}", fill="black", font=f1)
        y = 90
        for r in range(rows):
            for k, (im, lab) in enumerate(ims[r * cols:(r + 1) * cols]):
                x = 30 + k * (cw + 30)
                dr.text((x, y + 5), lab, fill=(60, 60, 60), font=f2)
                G.paste(im, (x, y + 45))
            y += rh[r]
        G.save(OUT / "estilos" / f"folha_{name}.png")
        sm = min(1.0, 2400 / G.width)
        G.resize((int(G.width * sm), int(G.height * sm))).save(OUT / "estilos" / f"folha_{name}_small.png")


if __name__ == "__main__":
    {"stats": stats, "maps-prep": maps_prep, "maps": maps, "hero-prep": hero_prep, "hero": hero,
     "hero-final": hero_final, "maps-final": maps_final, "maps-cand": maps_cand, "maps-cand-grid": maps_cand_grid,
     "final": final, "metodo": metodo, "estilos": estilos, "sheets": sheets}[sys.argv[1] if len(sys.argv) > 1 else "stats"](*([tuple(sys.argv[2:])] if len(sys.argv) > 2 else []))
