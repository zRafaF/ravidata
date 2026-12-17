"""Writes figures/fig_fluxo_metodo.typ in the thesis repository: the flow chart of the method drawn with native Typst
primitives (no package), so the text is the thesis font and wraps inside each box. Two layouts (vertical lanes and
horizontal stages, the second also in a short version with titles only) and four palettes (fig_style names).

    python -m analysis.fig_flow_typst [path of the tcc1 repository]"""
from __future__ import annotations

import sys
from pathlib import Path

# ---- vertical layout: lanes camera / radar / tags, stages from top to bottom (units: x 0..100, y 0..145)
V_NODES = [
    ("cel", 29, 130, 30, 12, "cam", "Celular", "vídeo 1440 × 1440, 30 quadros/s \\ IMU: gravidade e giroscópio"),
    ("rad", 60.5, 130, 25, 12, "radar", "Radar RD-61", "60 GHz, 1 TX e 3 RX \\ perfil de distância por quadro"),
    ("tag", 88.5, 130, 20, 12, "tags", "AprilTags", "35 tags 36h11 \\ de 40 a 150 mm"),
    ("sync", 45, 116, 58, 7, "neutral", "Sincronização pelos bipes (4.3)",
     "conferida pelo giroscópio, pelo eco do piso e pelo Doppler"),
    ("kf", 29, 102, 30, 9, "cam", "Quadros-chave (4.5.1)", "fluxo óptico, sem distorção \\ 518 × 518 pixels"),
    ("tpose", 88.5, 112, 20, 9, "tags", "Pose das tags", "cantos e PnP \\ distância em metros"),
    ("cal", 76, 101, 24, 10, "neutral", "Calibração radar-câmera (4.4)", "desvio de distância, com a pessoa com tags"),
    ("rec", 29, 90, 30, 9, "cam", "Reconstrução por janelas (4.5.2)",
     "Pi3X e mais três redes \\ 48 quadros-chave, 12 compartilhados"),
    ("fus", 29, 78.5, 30, 9, "cam", "Mapa fundido e grafo (4.5.3)",
     "fechamentos de laço \\ tamanho relativo $w_k$ de cada janela"),
    ("piso", 29, 67.5, 30, 8, "cam", "Plano do piso (4.5.5)", "vertical pela gravidade da IMU (4.5.4)"),
    ("ecos", 58, 88, 24, 11, "radar", "Ecos fortes (4.6.1)",
     "15 dB sobre a mediana, isolados e persistentes, de 0,5 a 4 m, até 3 por quadro"),
    ("tri", 58, 74, 22, 9, "radar", "Trilhas (4.6.1)", "ecos ligados entre quadros a até 6 cm"),
    ("pla", 29, 56, 26, 9, "cam", "Planos grandes (4.6.2)", "RANSAC sequencial \\ até 8 planos por janela"),
    ("q", 50, 45.5, 62, 9, "prop", "Escala em um quadro (4.6.3)",
     "pose do radar pela pose da câmera interpolada, distância corrigida pela calibração \\ razão $r slash d$ no pé da perpendicular"),
    ("vj", 50, 34, 62, 9, "prop", "Votação por janela (4.6.4)",
     "Hough no logaritmo da escala, um voto por trilha \\ a janela decide ou se abstém (P1)"),
    ("vg", 50, 22.5, 62, 9, "prop2", "Votação global (4.6.5)",
     "votos levados à escala comum pelo grafo de poses \\ fator $g$ e escala $s_k = g dot w_k$ de cada janela (P1G)"),
    ("res", 45, 8, 56, 11, "neutral", "Resultados (cap. 5)",
     "erro de escala por janela e erro de distância nas tags, contra a rede sozinha, R0, R1 e P1, radar parado "
     "contra as tags e as mesmas etapas em MapAnything, Depth Anything 3 e VGGT"),
    ("tsc", 88.5, 8, 22, 11, "tags", "Escala das tags (4.7)", "≥ 3 avistamentos \\ 11 de 23 janelas"),
]
V_ARROWS = [
    ([(29, 124), (29, 119.5)], ""), ([(60.5, 124), (60.5, 119.5)], ""), ([(29, 112.5), (29, 106.5)], ""),
    ([(52, 112.5), (52, 93.5)], ""), ([(70, 112.5), (70, 106)], ""), ([(88.5, 124), (88.5, 116.5)], "tags"),
    ([(84, 107.5), (83, 106)], "tags"), ([(29, 97.5), (29, 94.5)], ""), ([(29, 85.5), (29, 83)], ""),
    ([(29, 74), (29, 71.5)], ""), ([(29, 63.5), (29, 60.5)], ""), ([(58, 82.5), (58, 78.5)], ""),
    ([(58, 69.5), (58, 50)], ""), ([(79, 96), (79, 50)], ""), ([(44, 78.5), (45.3, 78.5), (45.3, 50)], ""),
    ([(29, 51.5), (29, 50)], ""), ([(50, 41), (50, 38.5)], ""), ([(50, 29.5), (50, 27)], ""),
    ([(50, 18), (50, 13.5)], ""), ([(14, 78.5), (12.5, 78.5), (12.5, 22.5), (19, 22.5)], ""),
    ([(95, 107.5), (95, 13.5)], "tags"), ([(77.5, 8), (73, 8)], "tags"),
]
V_BANDS = [(122, 139, "Coleta \\ (4.1, 4.2)"), (95.5, 121.5, "Preparação \\ (4.3, 4.4, 4.5.1)"),
           (62, 95, "Mapa e ecos \\ (4.5, 4.6.1)"), (17, 62, "Estimação da escala \\ (4.6)"),
           (0, 16.5, "Validação e \\ resultados \\ (4.7, cap. 5)")]

# ---- horizontal layout: stages from left to right, lanes from top to bottom (units: x 0..100, y 0..62)
H_NODES = [
    ("cel", 9.25, 47, 16, 10, "cam", "Celular", "vídeo e IMU"),
    ("rad", 9.25, 29, 16, 10, "radar", "Radar RD-61", "60 GHz, 1 TX e 3 RX"),
    ("tag", 9.25, 10, 16, 9, "tags", "AprilTags", "35 tags impressas"),
    ("kf", 28.75, 50, 18, 8, "cam", "Quadros-chave (4.5.1)", None),
    ("sync", 28.75, 38, 18, 7, "neutral", "Sincronização (4.3)", "pelos bipes"),
    ("cal", 28.75, 24.5, 18, 9, "neutral", "Calibração radar-câmera (4.4)", None),
    ("tpose", 28.75, 10, 18, 8, "tags", "Pose das tags", "cantos e PnP"),
    ("rec", 49.75, 52, 19, 8, "cam", "Reconstrução por janelas (4.5.2)", None),
    ("fus", 49.75, 42, 19, 7.5, "cam", "Mapa fundido e grafo de poses (4.5.3)", None),
    ("piso", 49.75, 32.5, 19, 6.5, "cam", "Plano do piso (4.5.5)", None),
    ("ecos", 49.75, 21, 19, 10, "radar", "Ecos fortes e trilhas (4.6.1)", None),
    ("pla", 70.75, 52, 18, 8, "cam", "Planos grandes, RANSAC (4.6.2)", None),
    ("q", 70.75, 41, 18, 8, "prop", "Escala em um quadro (4.6.3)", "razão $r slash d$"),
    ("vj", 70.75, 30, 18, 8, "prop", "Votação por janela (4.6.4)", "P1"),
    ("vg", 70.75, 19, 18, 8, "prop2", "Votação global (4.6.5)", "$s_k = g dot w_k$ (P1G)"),
    ("res", 90.5, 38, 17, 22, "neutral", "Resultados (cap. 5)",
     "erro de escala por janela, erro de distância nas tags, comparação com R0, R1 e P1 e com outras três redes"),
    ("tsc", 90.5, 10, 17, 9, "tags", "Escala das tags (4.7)", "11 de 23 janelas"),
]
H_ARROWS = [
    ([(17.25, 47), (18.6, 47), (18.6, 39.5), (19.75, 39.5)], ""), ([(17.25, 29), (18.6, 29), (18.6, 36.5), (19.75, 36.5)], ""),
    ([(28.75, 41.5), (28.75, 46)], ""), ([(17.25, 26), (19.75, 26)], ""), ([(17.25, 10), (19.75, 10)], "tags"),
    ([(28.75, 14), (28.75, 20)], "tags"), ([(37.75, 50), (38.9, 50), (38.9, 52), (40.25, 52)], ""),
    ([(37.75, 37), (39.0, 37), (39.0, 23), (40.25, 23)], ""),
    ([(49.75, 48), (49.75, 45.75)], ""), ([(49.75, 38.25), (49.75, 35.75)], ""), ([(59.25, 52), (61.75, 52)], ""),
    ([(59.25, 42), (61.75, 42)], ""), ([(59.25, 22), (60.7, 22), (60.7, 38.5), (61.75, 38.5)], ""),
    ([(37.75, 27), (39.6, 27), (39.6, 36.9), (60.2, 36.9), (60.2, 39.5), (61.75, 39.5)], ""),
    ([(70.75, 48), (70.75, 45)], ""), ([(70.75, 37), (70.75, 34)], ""), ([(70.75, 26), (70.75, 23)], ""),
    ([(59.25, 44), (61.2, 44), (61.2, 47.5), (80.6, 47.5), (80.6, 20.5), (79.75, 20.5)], ""),
    ([(79.75, 17.5), (81.3, 17.5), (81.3, 30), (82, 30)], ""),
    ([(37.75, 8.5), (82, 8.5)], "tags"), ([(90.5, 14.5), (90.5, 27)], "tags"),
]
H_BANDS = [(0, 18.5, "Coleta \\ (4.1, 4.2)"), (18.5, 39.3, "Preparação \\ (4.3, 4.4)"),
           (39.3, 60.5, "Mapa e ecos \\ (4.5, 4.6.1)"), (60.5, 81, "Estimação da escala \\ (4.6)"),
           (81, 100, "Validação \\ (4.7, cap. 5)")]

STYLES = {
    "sobrio": dict(cam="luma(55)", radar="luma(55)", tags="luma(95)", neutral="luma(55)", fill="rgb(\"#EEF1F5\")",
                   strong="rgb(\"#1F4E79\")", band="luma(246)", head="(luma(30), luma(30), luma(30))"),
    "mono": dict(cam="luma(40)", radar="luma(40)", tags="luma(110)", neutral="luma(40)", fill="luma(236)",
                 strong="black", band="luma(246)", head="(luma(30), luma(30), luma(30))"),
    "terroso": dict(cam="luma(55)", radar="luma(55)", tags="rgb(\"#2F4F4F\")", neutral="luma(55)",
                    fill="rgb(\"#F5ECE8\")", strong="rgb(\"#A0422E\")", band="luma(246)",
                    head="(luma(30), luma(30), rgb(\"#2F4F4F\"))"),
    "atual": dict(cam="rgb(\"#0072B2\")", radar="rgb(\"#D55E00\")", tags="rgb(\"#009E73\")", neutral="luma(80)",
                  fill="rgb(\"#FDF3E1\")", strong="rgb(\"#D55E00\")", band="luma(245)",
                  head="(rgb(\"#0072B2\"), rgb(\"#D55E00\"), rgb(\"#009E73\"))"),
}


def _nodes(nodes, short=False):
    out = []
    for _, x, y, w, h, kind, title, body in nodes:
        b = "none" if (body is None or short) else f"[{body}]"
        out.append(f"  ({x}, {y}, {w}, {h}, \"{kind}\", [{title}], {b}),")
    return "\n".join(out)


def _arrows(arrows):
    return "\n".join(f"  (({', '.join(f'({a}, {b})' for a, b in pts)},), \"{k}\")," for pts, k in arrows)


TEMPLATE = r'''// Generated by ravidata (python -m analysis.fig_flow_typst); edit the data there, not here.
// Flow chart of the method in native Typst: boxes take the document font and their text wraps inside the box.
#let FL-STYLES = (
%(styles)s
)
#let _P(U, V, TOP, p) = (p.at(0) * U, (TOP - p.at(1)) * V)
#let _arrow(c, U, V, TOP, pts, dash: none) = {
  let q = pts.map(p => _P(U, V, TOP, p))
  let st = (paint: c, thickness: 0.6pt, dash: dash)
  for i in range(q.len() - 1) { place(top + left, line(start: q.at(i), end: q.at(i + 1), stroke: st)) }
  let a = q.at(-2)
  let b = q.at(-1)
  let dx = (b.at(0) - a.at(0)) / 1pt
  let dy = (b.at(1) - a.at(1)) / 1pt
  let L = calc.sqrt(dx * dx + dy * dy)
  let ux = dx / L
  let uy = dy / L
  let hl = 4.2
  let hw = 1.8
  place(top + left, polygon(fill: c, stroke: none, b,
    (b.at(0) - (hl * ux - hw * uy) * 1pt, b.at(1) - (hl * uy + hw * ux) * 1pt),
    (b.at(0) - (hl * ux + hw * uy) * 1pt, b.at(1) - (hl * uy - hw * ux) * 1pt)))
}
#let _node(s, U, V, TOP, n, ts, bs) = {
  let (x, y, w, h, kind, title, body) = n
  let stroke = if kind == "tags" { (paint: s.tags, thickness: 0.7pt, dash: "dashed") }
    else if kind == "prop2" { (paint: s.strong, thickness: 1.3pt) }
    else if kind == "prop" { (paint: s.strong, thickness: 0.7pt) }
    else { (paint: s.at(kind), thickness: 0.7pt) }
  let fill = if kind == "prop" or kind == "prop2" { s.fill } else { white }
  // the radar's boxes have a double outline, the camera's a single one and the tags' a dashed one (readable in grey)
  if kind == "radar" {
    place(top + left, dx: (x - w / 2) * U - 1.6pt, dy: (TOP - y - h / 2) * V - 1.6pt,
      rect(width: w * U + 3.2pt, height: h * V + 3.2pt, stroke: (paint: s.radar, thickness: 0.5pt), radius: 2.5pt))
  }
  place(top + left, dx: (x - w / 2) * U, dy: (TOP - y - h / 2) * V,
    rect(width: w * U, height: h * V, stroke: stroke, fill: fill, radius: 1.5pt, inset: (x: 2.5pt, y: 1.5pt),
      align(center + horizon, {
        set par(leading: 0.3em, justify: false, spacing: 0.3em)
        set text(hyphenate: false)
        text(size: ts, weight: "bold", title)
        if body != none { linebreak(); text(size: bs, fill: luma(45), body) }
      })))
}
#let _V-NODES = (
%(vnodes)s
)
#let _V-ARROWS = (
%(varrows)s
)
#let _H-NODES = (
%(hnodes)s
)
#let _H-NODES-SHORT = (
%(hnodes_short)s
)
#let _H-ARROWS = (
%(harrows)s
)
#let _V-BANDS = (%(vbands)s)
#let _H-BANDS = (%(hbands)s)

#let fig-fluxo-v(style: "sobrio", U: 4.4pt, V: 4.0pt) = {
  let s = FL-STYLES.at(style)
  let TOP = 145
  box(width: 100 * U, height: TOP * V, {
    for (n, (y0, y1, lab)) in _V-BANDS.enumerate() {
      if calc.even(n) { place(top + left, dy: (TOP - y1) * V, rect(width: 100 * U, height: (y1 - y0) * V, fill: s.band, stroke: none)) }
      place(top + left, dy: (TOP - y1) * V, box(width: 11 * U, height: (y1 - y0) * V,
        align(center + horizon, rotate(-90deg, reflow: true, text(size: 7pt, weight: "bold", fill: luma(70), lab)))))
    }
    let sample(kind) = if kind == "cam" { box(width: 9pt, height: 6pt, stroke: 0.7pt + s.cam) }
      else if kind == "radar" { box(stroke: 0.5pt + s.radar, inset: 1.2pt, box(width: 7pt, height: 4pt, stroke: 0.7pt + s.radar)) }
      else { box(width: 9pt, height: 6pt, stroke: (paint: s.tags, thickness: 0.7pt, dash: "dashed")) }
    for (x, lab, c, k) in ((29, [Câmera e IMU], s.head.at(0), "cam"), (58, [Radar], s.head.at(1), "radar"),
                           (88.5, [AprilTags], s.head.at(2), "tags")) {
      place(top + left, dx: (x - 15) * U, dy: 0.4 * V, box(width: 30 * U, align(center,
        { box(baseline: 15%%, sample(k)); h(4pt); text(size: 8.5pt, weight: "bold", fill: c, lab) })))
    }
    place(top + left, dx: 15 * U, dy: (TOP - 140.4) * V, box(width: 60 * U, align(center,
      text(size: 6.5pt, style: "italic", fill: luma(90))[5 tomadas: piloto, duas paradas, caminhadas interna e externa])))
    for (pts, k) in _V-ARROWS { _arrow(if k == "tags" { s.tags } else { luma(60) }, U, V, TOP, pts, dash: if k == "tags" { "dashed" } else { none }) }
    for n in _V-NODES { _node(s, U, V, TOP, n, 7.3pt, 6.6pt) }
    place(top + left, dx: 9.8 * U, dy: (TOP - 62) * V, box(height: 20 * V, rotate(-90deg, reflow: true,
      text(size: 6.4pt, fill: luma(80))[tamanho relativo $w_k$])))
    place(top + left, dx: 73.4 * U, dy: (TOP - 11.2) * V, text(size: 6.4pt, fill: s.tags)[valida])
  })
}

#let fig-fluxo-h(style: "sobrio", short: false, U: 4.5pt, V: 4.5pt) = {
  let s = FL-STYLES.at(style)
  let TOP = 62
  let nodes = if short { _H-NODES-SHORT } else { _H-NODES }
  box(width: 100 * U, height: TOP * V, {
    for (n, (x0, x1, lab)) in _H-BANDS.enumerate() {
      if calc.even(n) { place(top + left, dx: x0 * U, dy: 3 * V, rect(width: (x1 - x0) * U, height: 59 * V, fill: s.band, stroke: none)) }
      place(top + left, dx: x0 * U, dy: 0pt, box(width: (x1 - x0) * U, height: 5.2 * V,
        align(center + horizon, text(size: 6.8pt, weight: "bold", fill: luma(60), lab))))
    }
    for (pts, k) in _H-ARROWS { _arrow(if k == "tags" { s.tags } else { luma(60) }, U, V, TOP, pts, dash: if k == "tags" { "dashed" } else { none }) }
    for n in nodes { _node(s, U, V, TOP, n, 6.6pt, 6pt) }
    place(top + left, dx: 80.9 * U, dy: (TOP - 35) * V, text(size: 6pt, fill: luma(80))[$w_k$])
  })
}
'''


def write(tcc1: Path):
    st = "\n".join(f"  {k}: ({', '.join(f'{a}: {b}' for a, b in v.items())})," for k, v in STYLES.items())
    bands = lambda B: ", ".join(f"({a}, {b}, [{c}])" for a, b, c in B)
    txt = TEMPLATE % dict(styles=st, vnodes=_nodes(V_NODES), varrows=_arrows(V_ARROWS), hnodes=_nodes(H_NODES),
                          hnodes_short=_nodes(H_NODES, short=True), harrows=_arrows(H_ARROWS),
                          vbands=bands(V_BANDS), hbands=bands(H_BANDS))
    p = tcc1 / "figures" / "fig_fluxo_metodo.typ"
    p.write_text(txt, encoding="utf-8")
    return p


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "tcc1"
    print(write(root))
