"""Render one slot's figure(s) with a candidate pick, in a scratch copy of the thesis figures (the real figures, data
and picks are not touched). Used by the figure picker's "render" button.

    python -m analysis.paper.preview <slot> --pick '<json>' --thesis <tcc1 folder> --work <scratch folder>
                                         [--with '{"quadro": {...}}']

Writes <work>/out/<figure>.png and prints one line per image: "IMAGE <path>"."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

EXPORTERS = {          # slot -> exporters it re-runs (module, which slot gives its arguments or None)
    "quadro": [("fig_quadro", "quadro"), ("fig_hero", None)],
    "cfar": [("fig_quadro", "cfar")],
    "visao": [("fig_cascata", "visao")],
    "rotulagem": [("fig_rotulagem", "rotulagem")],
    "cascata_interna": [("fig_cascata", "cascata_interna")],
    "cascata_externa": [("fig_cascata", "cascata_externa")],
    "parado": [("fig_estatico", "parado")],
    "dados": [("f03_dados", "dados")],
}


def thesis_figs(thesis: Path):
    """The FIGS table of the thesis' figures/build.py, read without importing it (no __pycache__ in the thesis)."""
    import ast
    tree = ast.parse((thesis / "figures" / "build.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "FIGS" for t in node.targets):
            return {name: (file, expr) for file, expr, name in ast.literal_eval(node.value)}
    raise SystemExit("FIGS not found in the thesis' figures/build.py")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("slot")
    ap.add_argument("--pick", required=True, help="the candidate pick (JSON)")
    ap.add_argument("--thesis", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--ppi", type=int, default=150)
    ap.add_argument("--with", dest="also", default="{}",
                    help="other slots' candidate picks (JSON {slot: pick}), exported first (e.g. the 'quadro' instant "
                         "that a 'visao' window should show)")
    a = ap.parse_args(argv)
    thesis, work = Path(a.thesis), Path(a.work)
    t0 = time.time()
    # a fresh scratch copy of the thesis figures (Typst sources + the current data)
    figs = work / "figures"
    if figs.exists():
        shutil.rmtree(figs)
    shutil.copytree(thesis / "figures", figs, ignore=shutil.ignore_patterns("out", "tcc2", "__pycache__"))
    paper = work / "paper"
    if paper.exists():
        shutil.rmtree(paper)
    shutil.copytree(figs / "data", paper)
    os.environ["TCC_PAPER_OUT"] = str(paper)
    os.environ["TCC_FIGURES"] = str(figs / "data")
    from . import slots as S
    picks = S.load()
    also = json.loads(a.also)
    picks["picks"].update(also)
    picks["picks"][a.slot] = json.loads(a.pick)
    for mod, slot in [e for s_ in also for e in EXPORTERS[s_]] + EXPORTERS[a.slot]:
        kw = S.args(slot, picks) if slot else {}
        print(f"export {mod} {kw}", flush=True)
        importlib.import_module(f"analysis.paper.{mod}").run(**kw)
    print(f"exported in {time.time() - t0:.1f} s", flush=True)
    # compile the figures this slot decides
    import typst
    out = work / "out"
    out.mkdir(parents=True, exist_ok=True)
    table = thesis_figs(thesis)
    src_dir = figs / "_prev"
    src_dir.mkdir(exist_ok=True)
    for name in S.SLOTS[a.slot]["figures"]:
        file, expr = table[name]
        src = src_dir / f"{name}.typ"
        src.write_text(f'#import "../{file}.typ": {expr.split("(")[0]}\n#set page(width: auto, height: auto, margin: 8pt)\n'
                       f'#set text(font: ("Arial", "Liberation Sans"), lang: "pt")\n#{expr}\n', encoding="utf-8")
        png = out / f"{name}.png"
        typst.compile(str(src), output=str(png), root=str(figs), ppi=a.ppi)
        print(f"IMAGE {png}", flush=True)
    print(f"done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
