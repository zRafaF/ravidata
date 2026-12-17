# Changelog: code, results and dataset versions

Results folders under `results/` are named after the analysis version that made them. Each one keeps its
`runs.jsonl` (step, settings, commit, duration of every run). The dataset on Hugging Face has its own versions
(git tags on the dataset repository, see its card).

## Figure fixes (2026-11-26): range-time images on true time; separate CFAR frame

- Range-time images (`fig_cascata`, `fig_estatico`, the picker) are resampled to a uniform time grid
  (`paper/common.on_time_grid`). Before, one image column per radar frame drifted up to 0.5 s against the time axis
  and the overlays in the 2D recordings (~10 % of frames lost), which made the labelled returns look skewed against
  the power image.
- New picker slot `cfar` (Fig. 2.6 gets its own frame, exported by `fig_quadro` as `fcf_*`); `quadro` no longer
  decides Fig. 2.6. `preview --with` renders a window together with the frame it should show.
- `picks.json`: first picks agreed in review (cfar, cascata_externa, parado, dados).
- Review 2 (same day): every slot picked (Q5, V5, L3, I1, O3, P5, Q3, dados); `fig_quadro` also exports the map
  painted at each return's range (`*_isop`, Fig. 5.4) and a 2 m beam wedge; `fig_cascata` a grey power image
  (`*_potg`, Fig. 5.5) under the coloured labels; `fig_rotulagem` draws the floor in orange (thesis palette); the
  picker uses the same colours.

## Figure picker (2026-11-18): choosing the moments the thesis figures show

No result changes. `make figure-picker` opens a local browser tool (`analysis/paper/picker.py` + `picker.html`): it
plays any recording with its range-time map, the analysis-v6 labels of every return, the map's nearest obstacle /
floor, the camera, the per-frame profile and the beam's first surfaces, and frame / window statistics. For each figure
"slot" (`analysis/paper/slots.py`: one radar frame, the overview / indoor / outdoor 20 s windows, the labelling frame,
the still-radar window, one video frame per take) it saves the chosen moment with a free-text note to
`analysis/paper/picks.json` (with the history of every pick), and "Render figure" runs the figure's own exporter and
Typst in a scratch folder (`analysis/paper/preview.py`), so the real figures are not touched. `make paper-figures`
now reads the picks (`build.figs()` through `slots.args`); without a pick, each slot's default reproduces the earlier
figures. `fig_estatico.run` and `f03_dados.run` take the moment as arguments; `paper/common.out()` honours
`TCC_PAPER_OUT` (previews only). `analysis/paper/candidates.py` finds a few different candidate moments per slot from
the data (rules in its docstring) into `analysis/paper/candidates.json`, with a hand-written rating and review of each
after looking at the rendered figure; the picker lists them under each slot (previews in `work/picker-candidates`, not in
git). `fig_hero` now searches every keyframe for an AprilTag if none is near the instant (it failed for some instants).

## analysis-v6 (2026-11-18): what each radar return is

New, nothing existing changed: `analysis/labels.py` and `analysis/v6.py` (`make analysis-v6-plan`, `make analysis-v6`,
`make analysis-v6-summary`; report `results/analysis-v6/V6.md`). Replaces the nearest-distance score (and its
constant-answer baseline) as the result for the moving radar.

- `profiles`: per radar frame of every take, the map's first surface in every 2 deg direction of the beam (the radar
  does not see behind it), as range-bin masks (4 cm = the radar's range resolution): obstacle (> 0.12 m above the
  floor, or a tagged person), floor at steep / grazing incidence (<= / > 60 deg); cones +-28 (camera view), +-45
  (effective field of view, analysis-v5) and +-60 deg; the mapped share of the beam. The nearest obstacle is
  bit-identical to the analysis-v4 truth.
- `labels`: raw returns (power peaks 6 / 12 / 18 dB over the frame's median), the detectors at default and at the
  analysis-v4 tuned settings, and (still takes) the moving returns, each return labelled obstacle / floor / nothing
  (false positive) at +-1..3 bins. Precision; a shifted-map baseline (the same returns against another moment of the
  recording) and the lift over it; the range chance; false positives per frame; recall of the nearest obstacle and of
  every obstacle range interval within 3 m; frame alarms (true / false positive frames, false negatives) at 1.0 / 1.5
  / 2.0 m; the zero-Doppler share per label (2D configurations); 95 % block-bootstrap intervals.
- Still takes: their map is the camera's view only, so returns from outside it count as 'nothing' (stated in V6.md).

## analysis-v5 (2026-11-18): checks of the ground truth, truth cone, tuned moved grids, re-scoring

New, nothing existing changed: `analysis/v5.py` (runs the parts below into `results/analysis-v5/<part>`, reading
`results/analysis-v4` only; a part refuses a folder it did not finish, so nothing is overwritten) and
`analysis/checks.py` (the measurements). `make analysis-v5-plan`, `make analysis-v5`, `make analysis-v5-summary`;
report in `results/analysis-v5/V5.md`.

- `checks`: error of geometry moved by the map poses (still AprilTags seen again 0-4 s later); leave-one-window-out
  tag error of all four map models (per-model intrinsics); how much of the radar's +-60 x +-60 deg field of view the
  local map covers (nearest keyframe only to +-4 s, inside / outside the camera view, with / without the floor plane)
  and where the truth's nearest obstacle comes from.
- `fov20`, `fov30`, `fov45`: the arc truth with a narrower cone (in memory: `truth.py` is not edited; +-60 run this way
  is bit-identical to analysis-v4).
- `model-mapanything`, `model-da3`, `model-vggt`: the truth from the other networks, with their coverage and transport.
- `grid`: `grid_imu` and `grid_oracle` tuned with the plain grid's budget (80 trials, pooled, arc); `grid` again as a
  control (same seed).
- `summary`: every stored detection table re-scored against every truth (detections do not depend on the truth):
  0.10 and 0.25 m, error skill over the best constant, r, constant answer with and without the detector's early
  budget, per recording, 95 % block-bootstrap intervals; and the ceiling on 'found' set by the truth's own error.

## analysis-v4 (2026-11-17): the ground counts as an obstacle; floor level

- **Truth definition.** The radar is scored on the nearest thing in its field of view, the ground included
  (`truth_frames.arc_r` = min(`arc_obs_r`, `arc_floor_r`)). Field of view: +-60 deg in azimuth and elevation (the
  datasheet's 120 deg; obstacles used +-30 deg of elevation before). The nearest ground point comes from the map
  window's floor plane (`truth.ground_range`), not from floor points: the camera never sees the ground right below
  the radar, the radar does. Until v3, detections at the floor were scored as early alarms.
- **Floor level.** The floor is now the lowest horizontal level holding at least a quarter of the densest level's
  points (`geometry.floor_height`); the densest level alone was often the desk top (v3: 20 % of the indoor frames had
  the floor 0.3-0.8 m below the camera; now about 1 %).
- `REPORT.md`: outcome split by "ground nearest" / "obstacle nearer than the ground".
- `floor` step: the phantom table (alarms with nothing within 2 m) is empty under this definition, since the
  ground is always within reach; `phantom_table` no longer fails on it. `make analysis-tail RUN_TO=...` runs
  floor, plots, report and story for a run that stopped after eval-tuned.
- `maps.TakeMaps.K_of`: VGGT, MapAnything and DA3 points are built with each frame's own predicted K (DA3 depth at
  504 px is sampled at scaled pixel coordinates); Pi3X keeps the calibrated K and is bit-for-bit unchanged (checked on
  both walks), so no published number moves. Needed before any comparison of the four networks.
- Clean-up: `results/analysis-v1` (superseded; in git history) and `results/analysis-v3` removed, `analysis-v2` kept
  as the source of v4's tags and calibration; `scripts/fig_radar_vs_tag.py` (first-draft thesis figure, replaced by
  `analysis/paper`) removed.
- `analysis-v4` is now the default run (`RAVIDATA_RUN`); `make analysis-from-truth` defaults to v4 -> v5.
- Thesis figure exporters: only the ones the thesis uses are kept (`analysis/paper/build.py`); the first-draft
  exporters `f01`, `f04`-`f18` and `fig_sinc` (read analysis-v1/v2 tables) are removed.

## analysis-v3 (2026-11-16): map scale of the windows without tags

- **Metric scale of map windows without AprilTags.** A window needs >= 3 tag sightings for its own scale; the others
  took the median of all tag ratios, which ignores that every window of a feed-forward model has its own scale.
  Outdoors 13 of 21 windows got a scale 27-39 % too small (the truth was that much too near; it showed as radar
  ridges parallel to, and farther than, the truth line); indoors 12 of 23 windows, by up to 22 %. Now
  (`maps.TakeMaps.fit_scale`): the window's scale from the pose graph of the fused map (`window_s`) times one factor
  fitted on the tagged windows; on the tagged windows this agrees with their own tag scale within about 3 % (one
  outdoor window 10 %). The tags and the calibration are unchanged, so `make analysis-from-truth` copies them from
  analysis-v2 (`analysis/seed.py`, recorded in `runs.jsonl`) and re-runs truth and every later step.

## analysis-v2 (2026-11-15), the current results

`results/analysis-v2` is the canonical line. Code: the working tree after commit `a8253ca` (the run log records
`a8253ca` because the changes were not yet committed). Dataset: v1.0 files with the indoor_course correction
applied (then through a local override file, since folded into dataset v1.1, which the code now requires).

What changed from v1, and why:

- **indoor_course time alignment.** The video offset of `indoor_course` was an assumed default (0.56 s, the
  sound-output delay of the recorder; no radar-vs-video check passed for that take). Three independent checks put
  the video 3.0 s late, i.e. an offset of **-2.44 s**: the radar's floor return against the camera height above the
  floor tags; the radar range-time ridges against the map and AprilTag ranges (peaks at -2.7 .. -3.4 s, nothing at
  0.56); and the radial speed from the radar Doppler against the walking speed from the camera map (correlation
  -0.77 / -0.68 at zero lag with -2.44 s, about -0.1 at ±3 s). With it, the phone-minus-host clock of this take
  (-0.33 s) agrees with the other takes (-0.25 .. -0.37 s). The IMU moves with the video. The other takes are
  unchanged (outdoor_course: the floor return gives +0.4 .. +0.6 s, consistent with its 0.56 s). In dataset v1.1
  (`take.json` → `sync`, the old value in `sync.corrections`; the correction table is `SYNC_CORRECTIONS` in
  `scripts/hf_dataset.py`); the `tags` table is re-timed from `t_video` with the current sync
  (`common.load_tags`), so the video does not have to be read again.
- **Range and angle calibration from the moving person.** `extrinsic` now fits the range bias and the sign and
  offset of the antenna-pair phases on the tagged person walking in front of the still radar (the recording's mean
  removed, so the person is the only return in their bin: 859 sightings over 3 takes) instead of 39 rows from still
  tags, several of which shared a range bin with each other or with walls. Result: range bias +0.117 m → -0.011 m;
  azimuth sign -1 → +1, offset -1.49 → 2.99 rad (R 0.80 → 0.96; the old fit mirrored left and right); elevation
  offset 1.77 → 0.25 rad (still approximate: the targets span only a few degrees). Fitted on one take and tested on
  another, the azimuth error is 2.8-2.9° (median). The still-tag fit remains as a fallback below 100 sightings.
  New table `calib_moving`.
- **Metrics.** The arc metric had no skill floor: indoors the nearest obstacle is near 0.9 m most of the time, so a
  constant answer scored about 0.58 on `arc_pd`, above most pipelines. Added: `arc_pd_const` / `arc_const_m` (the
  best constant answer), `arc_pd_bal` (found rate averaged over truth-distance classes 0-0.8-1.1-1.5-2.2-∞ m) and
  `arc_pd_bal_const`. The class edges were chosen from the indoor truth distribution.
- **Optimisation.** The `arc` objective is now (`arc_miss_bal`, `arc_early_rate`), the operating point the best
  `arc_score_bal`. Search space: `noise_q` (noise reference = a quantile of the frame's power; 0.5 = the old
  median) and `med` (causal running median of the nearest detection; 1 = off). Defaults reproduce the old
  behaviour.
- **New family** `grid_doppler` (2D configs): range-azimuth grid with Doppler layers (`analysis/grid_doppler.py`).
- **Thesis figure exporters** `analysis/paper/` (text-free panels and small JSON files in `results/<run>/paper/`).

What has been run into `results/analysis-v2` (see `runs.jsonl`): `tags`, `extrinsic`, `truth`, `sensor`, `eval`
(before `grid_doppler` existed: the default and height-gate tables do not contain it), `opt` and `eval-tuned` with
`PROTOCOL=pooled OBJECTIVE=arc TRIALS=80` for `thr ca_cfar rd_cfar grid grid_doppler`, `floor`, and the paper
exporters. **Not yet run:** `ablation`, `plots`, `story`, `report` (so there is no `REPORT.md`, `FINDINGS.md` or
`figures/` yet), the `plane` objective, the `strict` protocol, the other families in `opt`.

## Code clean-up (2026-11-15, after the v2 runs; results unchanged)

- Dataset v1.1 (indoor_course clock fix, `dataset_version` in every `take.json`, card with the derived files and
  versions; `derived/maps-v1/fused` and `derived/static-depth-v1` published). `make hf-status`, `make hf-patch`,
  `make hf-release` (`scripts/hf_release.py`) update the hub from the local copy; `make static-depth-upload` is
  replaced by `make hf-release`.
- `analysis/sync_overrides.json` removed: the analysis reads the corrected `take.json` and refuses a dataset older
  than v1.1. Same `Sync` for every take as before (checked).
- The CORDIC step (`analysis/cordic.py`, `make an-cordic`, its plots and test) removed: the embedded part is no
  longer in the project's scope.
- `TRIALS` default 150 → 80, the setting of `results/analysis-v2` (more trials would extend its stored studies).

## analysis-v1 (2026-11-14), superseded

`results/analysis-v1`: commits `3a2478d` (tags, extrinsic, optimisation trials) and `1a35898` (truth, eval,
eval-tuned, ablation, floor, figures, report), dataset v1.0
with offset 0.56 s for indoor_course. Kept unchanged as the record of what the first version of the analysis
produced. Its indoor_course results are misaligned in time by 3 s, its angles are mirrored and its ranges are 3 bins
short; `FINDINGS.md` and `REPORT.md` there are superseded, and the explanation they give for the early alarms
indoors (the carrier's body) is replaced by the floor below the radar (its range follows the camera height:
1.36 m against 1.34 m).
