"""Every thesis figure's data, in one go: runs each exporter of analysis/paper (text-free rasters + JSON) into
results/<RAVIDATA_RUN>/paper and, with TCC_FIGURES=<thesis>/figures/data, copies them to the thesis repository.
The Typst side (labels, axes, layout) is compiled there by figures/build.py.   make paper-figures"""
from __future__ import annotations

import importlib
import sys
import time

from .. import common as C

# (module, keyword arguments): the figures of the thesis, in reading order. The moments shown (a radar frame, a 20 s
# window, a video frame) come from analysis/paper/picks.json through slots.args (defaults in slots.SLOTS); the figure
# picker (make figure-picker) writes that file.
def figs():
    from . import slots as S
    pk = S.load()
    return [
        ("f02_arranjo", {}),
        ("f03_dados", S.args("dados", pk)),
        ("fig_estatico", S.args("parado", pk)),
        ("fig_validacao", {}),
        ("fig_quadro", S.args("quadro", pk)),
        ("fig_quadro", S.args("cfar", pk)),       # Fig. 2.6's frame (fcf_*), chosen apart from Fig. 5.4's
        # Map views of Fig. 4.4 (fqv1, indoor, inside the visao window) and Fig. 1.1 (fqo2, outdoor, inside the
        # cascata_externa window), chosen by the author 2026-11-27 so that the three map figures do not repeat one frame.
        ("fig_quadro", dict(take="indoor_course", rec_i=2, t_rel=71.0, name="ci710")),
        ("fig_quadro", dict(take="outdoor_course", rec_i=2, t_rel=29.0, name="co290")),
        ("fig_cascata", S.args("cascata_interna", pk)),
        ("fig_cascata", S.args("cascata_externa", pk)),
        ("fig_cascata", S.args("visao", pk)),                # the overview figure's range-time panel
        ("fig_hero", {}),                         # after fig_quadro (reads fq_dados)
        ("fig_janelas", {}),                      # after fig_quadro (reads fq_dados)
        ("fig_rotulagem", S.args("rotulagem", pk)),   # analysis-v6 profiles and labels
        ("fig_cobertura", {}),                    # analysis-v5 coverage
        ("fig_rotulos", {}),                      # analysis-v6 labels
        ("tabelas", {}),                          # the data of every table (tab_*.json)
    ]
# fig_resultados (detection vs the constant answer, analysis-v4) is no longer in the thesis: replaced by fig_rotulos.


def main(only=None):
    C.log(f"thesis figures from results/{C.RUN}")
    failed = []
    for mod, kw in figs():
        if only and mod not in only:
            continue
        t0 = time.time()
        try:
            importlib.import_module(f"analysis.paper.{mod}").run(**kw)
            C.log(f"  {mod} {kw}: {time.time() - t0:.0f} s")
        except Exception as e:                      # noqa: BLE001  (report every figure, then fail)
            failed.append(mod)
            C.log(f"  {mod} {kw}: FAILED {type(e).__name__}: {e}")
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
