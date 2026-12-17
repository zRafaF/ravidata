"""Visual styles for the thesis figures (radar_figs and fig_variants): the same content, other colours and fonts.
`apply(name, F, V)` patches the colour constants and matplotlib settings of the two modules; `apply("atual", ...)`
restores the colours used until now. The Typst palettes of the same styles are in TYPST below."""
from __future__ import annotations

STYLES = {
    "atual": None,
    # greys and one dark blue for the radar (the proposed method); Arial-like font as the thesis text
    "sobrio": dict(net="#8C8C8C", rad="#1F4E79", rad2="#16365A", ref="#333333", alt="#6F8FB0", aux="#5B7FA6",
                   fourth="#6E6E6E", wall=(0.36, 0.50, 0.65), vote="sobrio_vote", snr="sobrio_snr", lane="0.25",
                   fill="#EEF1F5", hatch="////"),
    # only greys: the series differ by line style and marker
    "mono": dict(net="#9A9A9A", rad="#111111", rad2="#000000", ref="#555555", alt="#C4C4C4", aux="#6E6E6E",
                 fourth="#444444", wall=(0.30, 0.30, 0.30), vote="Greys", snr="Greys", lane="0.2", fill="#ECECEC"),
    # greys and one muted warm accent
    "terroso": dict(net="#8C8C8C", rad="#A0422E", rad2="#7A2E1F", ref="#2F4F4F", alt="#D8AE9F", aux="#5E7C8A",
                    fourth="#7A6A58", wall=(0.37, 0.49, 0.54), vote="Greys", snr="copper_r", lane="0.25", fill="#F5ECE8"),
}
NAMES = {"atual": "atual (Okabe-Ito)", "sobrio": "sóbrio: cinzas e azul-escuro", "mono": "monocromático",
         "terroso": "cinzas e um tom terroso"}
RC = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
      "axes.titleweight": "normal", "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
      "lines.linewidth": 1.3}
_ORIG: dict = {}
F_KEYS = ("GREY", "ORANGE", "GREEN", "BLUE", "SKY", "BEFORE", "WALL", "VOTE_CMAP", "STYLE_RC", "PAINT")
V_KEYS = ("NET", "RAD", "REF", "SKY", "BLUE", "VERM", "PINK", "HOLLOW", "SNR_CMAP", "LANE", "HATCH")


def _cmap(name):
    """Named colour maps of the styles: sobrio_snr goes from a light steel blue (still visible on white and in a grey
    print) to a dark navy, so every point stays readable."""
    from matplotlib.colors import LinearSegmentedColormap
    if name == "sobrio_snr":
        return LinearSegmentedColormap.from_list("sobrio_snr", ["#A9BCD0", "#4F78A3", "#1F4E79", "#0B1F3A"])
    if name == "sobrio_vote":      # zero stays white, the weakest vote is already a visible light blue
        return LinearSegmentedColormap.from_list("sobrio_vote", [(0, "#FFFFFF"), (0.02, "#C6DBEF"), (0.5, "#4F78A3"), (1, "#0B1F3A")])
    return name


def apply(name, F, V):
    if not _ORIG:
        _ORIG["F"] = {k: getattr(F, k) for k in F_KEYS}
        _ORIG["V"] = {k: getattr(V, k) for k in V_KEYS}
    for k, v in _ORIG["F"].items():
        setattr(F, k, v)
    for k, v in _ORIG["V"].items():
        setattr(V, k, v)
    s = STYLES[name]
    if s is None:
        return
    F.GREY, F.ORANGE, F.GREEN, F.BLUE, F.SKY = s["net"], s["rad"], s["ref"], s["aux"], s["alt"]
    F.BEFORE = dict(marker="o", ls="none", mfc="w", mec=s["net"], mew=1.3, alpha=0.9)
    F.WALL, F.VOTE_CMAP, F.STYLE_RC = s["wall"], _cmap(s["vote"]), dict(RC)
    V.NET, V.RAD, V.REF, V.SKY, V.BLUE, V.VERM, V.PINK = (s["net"], s["rad"], s["ref"], s["alt"], s["aux"], s["rad2"],
                                                          s["fourth"])
    V.HOLLOW = dict(marker="o", ls="none", mfc="w", mec=s["net"], mew=1.3)
    V.SNR_CMAP = _cmap(s["snr"])
    V.HATCH = s.get("hatch")
    V.LANE = dict(cam=s["lane"], radar=s["lane"], tags=s["ref"], fill=s["fill"])


# palettes of the Typst figures (figures/lib.typ): name -> {constant: colour}
TYPST = {
    "atual": {},
    "sobrio": {"BLUE": "#1F4E79", "ORANGE": "#8C8C8C", "GREEN": "#3F7FBF", "C-OBS": "#1F4E79", "C-FLOOR": "#8C8C8C",
               "C-GRAZE": "#C8C8C8", "TRUTH": "#3F7FBF", "C-OUT": "#A9BCD0"},
    "mono": {"BLUE": "#222222", "ORANGE": "#9A9A9A", "GREEN": "#555555", "C-OBS": "#222222", "C-FLOOR": "#9A9A9A",
             "C-GRAZE": "#C8C8C8", "TRUTH": "#555555", "C-OUT": "#BBBBBB"},
    "terroso": {"BLUE": "#2F4F4F", "ORANGE": "#A0422E", "GREEN": "#5E7C8A", "C-OBS": "#2F4F4F", "C-FLOOR": "#A0422E",
                "C-GRAZE": "#D8AE9F", "TRUTH": "#5E7C8A", "C-OUT": "#9FB3BA"},
}
