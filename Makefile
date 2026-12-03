# RAVIDATA — every command of the project. Python is managed by uv (https://docs.astral.sh/uv/);
# `make` and `git` are the only other things a machine needs (`apt-get install -y make` on a fresh pod).
# Code: https://github.com/zRafaF/ravidata   Data: https://huggingface.co/datasets/DoninhaD/ravidata
.PHONY: analysis-tail help install test rec rec-sim align pack calib targets data data-all data-analysis dataset dataset-upload hf-status hf-patch hf-release \
        maps fuse static-depth static-depth-refit viz analysis analysis-quick analysis-from-truth analysis-v5 analysis-v5-plan analysis-v5-summary analysis-v6 analysis-v6-plan analysis-v6-summary paper-figures figure-picker plots an-tags an-extrinsic an-truth \
        an-sensor an-eval an-opt an-eval-tuned an-floor an-ablation story report play  radar-scale radar-figs-select radar-figs detector detector-data detector-train detector-validate pod pod-test pod-status pod-watch pod-setup pod-data pod-frames pod-check pod-run pod-upload pod-stop pod-clean

HF_REPO ?= DoninhaD/ravidata
TAKES   ?= indoor_course outdoor_course
MODELS  ?= mapanything pi3x da3 vggt
STEP    ?= 2
RES     ?= 518
WINDOW  ?= 64
OVERLAP ?= 16
TAG     ?= v1
STOP    ?= 1
UV      := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
POD_ENV := HF_REPO="$(HF_REPO)" TAKES="$(TAKES)" MODELS="$(MODELS)" STEP=$(STEP) RES=$(RES) \
           WINDOW=$(WINDOW) OVERLAP=$(OVERLAP) TAG=$(TAG) STOP=$(STOP)

help:
	@echo "RAVIDATA: 60 GHz radar + phone video + IMU. Data: https://huggingface.co/datasets/$(HF_REPO)"
	@echo ""
	@echo "  make install          Python env (uv sync; installs uv first if missing)"
	@echo "  make test             unit tests"
	@echo "  make data             download the recordings to data/ravidata (all takes; DATA_TAKES='a b' for some)"
	@echo "  make data-all         the whole dataset repository, derived maps included (~4.5 GB)"
	@echo "  make data-analysis    what the radar analyses read: recordings + Pi3X maps + fused poses + static depth"
	@echo ""
	@echo "  recording (radar MRS6130-P1812 over SPI + phone):"
	@echo "  make rec / rec-sim    recorder GUI (Simple tab = guided takes) / with the simulator"
	@echo "  make calib VIDEO=...  camera intrinsics from a checkerboard video"
	@echo "  make align / pack FOLDER=...   align phone video + IMU with the radar / export a pack"
	@echo "  make targets          printable AprilTags + checkerboard (docs/protocols/targets)"
	@echo "  make dataset          (dataset owners) blur faces + build the HF dataset from the raw recordings"
	@echo "  make hf-status        (dataset owners) read-only: what differs between data/ravidata and Hugging Face"
	@echo "  make hf-patch         (dataset owners) bring data/ravidata's take.json + card to the code's dataset version"
	@echo "                        (sync corrections in scripts/hf_dataset.py); no upload"
	@echo "  make hf-release       (dataset owners) hf-patch, then tag the hub's current state, upload the changed"
	@echo "                        metadata + derived/maps-v1/fused + derived/static-depth-v1, tag the new version"
	@echo "                        (needs \`uv run hf auth login\` with a write token; HF_RELEASE_ARGS= for a dry run)"
	@echo ""
	@echo "  GPU pod, maps only (git clone https://github.com/zRafaF/ravidata, then only):"
	@echo "  make pod-test         first: install every model and try it on one window of frames (~30 min);"
	@echo "                        prints pass/fail, GPU memory and a time estimate; uploads nothing"
	@echo "  make pod HF_TOKEN=... setup + data + frames + check + run + upload + stop  (inside tmux)"
	@echo "  make pod-status       progress of a running 'make pod' (windows done per model, time left, GPU)"
	@echo "  make pod-watch        the same, refreshed every 30 s (Ctrl-C quits the watch only); LOG_LINES=40 for more log"
	@echo "  make pod-<stage>      one stage: setup data frames check run upload stop"
	@echo "  STOP=1 (default) stops the RunPod pod once the maps are on Hugging Face; STOP=0 keeps it"
	@echo "  variables: MODELS='$(MODELS)' TAKES='$(TAKES)'"
	@echo "             WINDOW=$(WINDOW) (largest tried; the check falls back to 48/32/16 if it does not fit;"
	@echo "             0 = all frames in one pass, needs ~96 GB) OVERLAP=$(OVERLAP) STEP=$(STEP) (keyframe candidates) RES=$(RES)"
	@echo "             HF_TOKEN=<write token> to upload results to derived/maps-$(TAG)/"
	@echo ""
	@echo "  back on your PC (CPU):"
	@echo "  make maps             download the pod's maps (derived/maps-$(TAG)) + the course videos to data/ravidata,"
	@echo "                        and re-make the exact keyframe images the models saw (for colours)"
	@echo "  make fuse             global map on the PC: loop closures + pose graph + weighted TSDF"
	@echo "                        every model and take by default (~2-3 min each, ~20 min in all);"
	@echo "                        MODEL=pi3x TAKE=indoor_course for one"
	@echo "  make static-depth TAKE=all   CPU depth model per frame of the static takes, scaled by the AprilTags"
	@echo "                        DEPTH_MODEL=depthpro (default; da2l, da2s or a transformers id); PER_PART=5"
	@echo "  make static-depth-refit TAKE=all   re-fit the saved depth maps on the tags (FIT=auto|scale|affine, no model)"
	@echo "  make viz              3D viewer of the maps in the browser: whole take, one window, two windows,"
	@echo "                        compare models, measure (VIZ_ARGS=\"--model vggt --take outdoor_course\"): docs/maps.md"
	@echo ""
	@echo "  radar analyses (CPU; tables, figures, videos in results/analysis-v4, kept in git): docs/analysis.md"
	@echo "  make analysis-quick   every step on a few seconds of each recording (~6 min), + plots, to"
	@echo "                        results/analysis-v4-quick: run this first after any change"
	@echo "  make analysis         every step, full data, in order (hours: see docs/analysis.md);"
	@echo "                        FROM=truth starts there (the steps before it already done)"
	@echo "  make radar-figs       every radar-as-ruler figure + caption, candidates of 2, 3, 6 (figuras/galeria.html)"
	@echo "  make radar-figs-select  plan of the radar-as-ruler figures and tables to pick their frames (selecao.html)"
	@echo "  make radar-scale      analysis-v7 (final): the radar as a ruler for the 3D map, indoor walk. Votes on the"
	@echo "                        strongest peak (R0), on consistent tracks (R1) and on large planes found by RANSAC (P1,"
	@echo "                        the proposed method) choose the metric scale of every Pi3X, VGGT, MapAnything and DA3"
	@echo "                        window without tags; the AprilTags only judge. Also the still-radar Bland-Altman and a"
	@echo "                        before/after figure -> results/analysis-v7/radar_scale/ (RADAR_SCALE.md, summary.json,"
	@echo "                        figures). CPU, ~30-60 min, progress bars. RS_ARGS='--models pi3x' for one network,"
	@echo "                        '--report-only' to redo the report and figures from the cache"
	@echo "  make detector         learned obstacle detector trained with the phone-made labels: detector-data (export"
	@echo "                        profiles + labels + baselines), detector-train (1D CNN, torch, CPU, ~5-10 min),"
	@echo "                        detector-validate (scores as in the thesis) -> results/analysis-v6/detector/DETECTOR.md"
	@echo "  make an-tags an-extrinsic an-truth an-sensor an-eval an-ablation an-opt an-eval-tuned an-floor"
	@echo "                        one step (QUICK=1 for its quick version)"
	@echo "  make analysis-from-truth   (after a change to the maps / ground truth) truth and every later step into"
	@echo "                        results/$$RUN_TO (default analysis-v5), reusing tags + calibration of RUN_FROM (~1.5 h)"
	@echo "  make analysis-v5-plan / analysis-v5 / analysis-v5-summary   checks of the truth (coverage, pose transport,"
	@echo "                        map models), truth cone 20/30/45 deg, grids moved by IMU / map tuned, re-scoring;"
	@echo "                        reads results/analysis-v4, writes only new folders results/analysis-v5/<part> (~1 h);"
	@echo "                        V5_PARTS=\"fov30 grid\" for some parts; report: results/analysis-v5/V5.md"
	@echo "  make analysis-v6-plan / analysis-v6 / analysis-v6-summary   every radar return labelled with the map:"
	@echo "                        obstacle / floor / nothing (false positive), recall, frame alarms (~15 min);"
	@echo "                        writes only new folders results/analysis-v6/<part>; report: results/analysis-v6/V6.md"
	@echo "  make paper-figures    every thesis figure: data from results/FIG_RUN (default analysis-v4) -> the thesis"
	@echo "                        repo (THESIS=../../UTFPR/tcc1), compiled to THESIS/figures/tcc2 (png + pdf); the"
	@echo "                        moments shown come from analysis/paper/picks.json (defaults if no pick)"
	@echo "  make figure-picker    browser tool (127.0.0.1:8765): play the recordings with the labels, pick the frame /"
	@echo "                        window / video frame of each figure, render the real figure, save to picks.json"
	@echo "  make plots            figures from the existing tables only (seconds); QUICK=1 for the quick tables"
	@echo "  make story            explanatory figures (how the truth is built, radar range-time maps with the truth)"
	@echo "  make report           results/analysis-v4/REPORT.md: every number as Markdown tables"
	@echo "  make play REC=indoor_course/01_D1_tcc-1d-40mm START=20 SECONDS=15 PLAY_FAMILIES=\"ca_cfar grid\""
	@echo "                        video of one recording: camera + instantaneous radar heatmap + detections + truth"
	@echo "                        (PLAY_ARGS=\"--gif --bg empty --params tuned_pooled\"); results/analysis-v4/videos/"
	@echo "  variables: AN_TAKES='static_pass1 ...' FAMILIES='thr grid ...' TRIALS=$(TRIALS) PROTOCOL=$(PROTOCOL)"
	@echo "             (strict | pooled | both) WORKERS=$(WORKERS) TAG_STEP=$(TAG_STEP) MAP_MODEL=$(MAP_MODEL)"

$(UV):
	curl -LsSf https://astral.sh/uv/install.sh | sh

install: $(UV)
	$(UV) sync

test: install
	$(UV) run pytest -q

rec: install
	$(UV) run ravidata rec

rec-sim: install
	$(UV) run ravidata rec --sim

align: install
	$(UV) run ravidata align

pack: install
	$(UV) run ravidata pack --folder "$(FOLDER)"

calib: install
	$(UV) run ravidata calib "$(VIDEO)"

targets: install
	$(UV) run ravidata print-targets

DATA_TAKES ?=
data:                                  # the recordings (all takes, calibration, metadata), without derived/
	uv run hf download $(HF_REPO) --repo-type dataset --local-dir data/ravidata \
	  $(if $(DATA_TAKES),$(foreach t,$(DATA_TAKES),--include "takes/$(t)/*") --include "calibration/*" --include "*.json" --include "README.md",--exclude "derived/*")

data-all:                              # the whole dataset repository: recordings + derived/ (maps, ~4 GB more)
	uv run hf download $(HF_REPO) --repo-type dataset --local-dir data/ravidata

data-analysis:                         # inputs of `make analysis`: recordings + MAP_MODEL maps + fused poses + static depth
	uv run hf download $(HF_REPO) --repo-type dataset --local-dir data/ravidata --exclude "derived/*" \
	  --include "takes/*" --include "calibration/*" --include "*.json" --include "README.md"
	uv run hf download $(HF_REPO) --repo-type dataset --local-dir data/ravidata \
	  --include "derived/maps-$(TAG)/frames_*.json" --include "derived/maps-$(TAG)/$(MAP_MODEL)/*" \
	  --include "derived/maps-$(TAG)/fused/$(MAP_MODEL)/*" --include "derived/static-depth-v1/*"

MAPS := data/ravidata/derived/maps-$(TAG)
maps: install
	$(UV) run hf download $(HF_REPO) --repo-type dataset --local-dir data/ravidata \
	  --include "derived/maps-$(TAG)/*" --include "calibration/camera.calib.json" \
	  $(foreach t,$(TAKES),--include "takes/$(t)/video.mp4" --include "takes/$(t)/take.json")
	@for t in $(TAKES); do \
	  if [ -f "$(MAPS)/frames_$$t.json" ] && [ ! -f "$(MAPS)/frames/$$t/frames.json" ]; then \
	    $(UV) run python pod/frames.py --data data/ravidata --take $$t --out "$(MAPS)/frames/$$t" \
	      --from-json "$(MAPS)/frames_$$t.json" || exit 1; \
	  fi; \
	done

MODEL ?= all
TAKE  ?= all
fuse:                                  # pose graph + ICP + weighted TSDF on the PC (no GPU), every model and take
	uv run --group viz python scripts/map_fuse.py --model $(MODEL) --take $(TAKE)

PER_PART ?= 5
DEPTH_MODEL ?= depthpro
FIT ?= auto
static-depth:                          # monocular metric depth of a static take on the CPU, grounded on the tags
	uv run --group depth python scripts/static_depth.py --take $(TAKE) --per-part $(PER_PART) --model $(DEPTH_MODEL)

static-depth-refit:                    # re-ground the saved depth maps on the tags (no model run; FIT=auto|scale|affine)
	uv run --group depth python scripts/static_depth.py --take $(TAKE) --per-part $(PER_PART) --model $(DEPTH_MODEL) \
	  --refit --fit $(FIT)

VIZ_ARGS ?=
viz:                                   # plain `uv`: also works from PowerShell with GNU make
	uv run --group viz python scripts/map_viz.py $(VIZ_ARGS)

# ---- radar analyses (python -m analysis <step>); plain `uv` so it also runs from PowerShell
AN_TAKES  ?=
FAMILIES  ?=
# 80 = the setting of results/analysis-v2 (more trials would extend its stored Optuna studies)
TRIALS    ?= 80
PROTOCOL  ?= pooled
OBJECTIVE ?= both
WORKERS   ?= 4
TAG_STEP  ?= 2
MAP_MODEL ?= pi3x
QUICK     ?=
FROM      ?=
AN_ARGS = $(if $(AN_TAKES),--takes $(AN_TAKES)) $(if $(FAMILIES),--families $(FAMILIES)) --trials $(TRIALS) \
          --protocol $(PROTOCOL) --objective $(OBJECTIVE) --workers $(WORKERS) --tag-step $(TAG_STEP) --model $(MAP_MODEL) $(if $(QUICK),--quick) $(if $(FROM),--from $(FROM))
AN = uv run --group analysis python -m analysis

an-tags:
	$(AN) tags $(AN_ARGS)
an-extrinsic:
	$(AN) extrinsic $(AN_ARGS)
an-truth:
	$(AN) truth $(AN_ARGS)
an-sensor:
	$(AN) sensor $(AN_ARGS)
an-eval:
	$(AN) eval $(AN_ARGS)
an-ablation:                           # one stage at a time over a threshold sweep (cached per recording)
	$(AN) ablation $(AN_ARGS)
story:                                 # explanatory figures: how the truth is built, range-time maps
	$(AN) story $(AN_ARGS)
report:                                # results/analysis-v4/REPORT.md: every number as tables
	$(AN) report $(AN_ARGS)
an-opt:
	$(AN) opt $(AN_ARGS)
an-eval-tuned:
	$(AN) eval-tuned $(AN_ARGS)
an-floor:                              # where the early alarms come from (floor in beam, phantom); minutes
	$(AN) floor $(AN_ARGS)
plots:
	$(AN) plots $(AN_ARGS)
REC ?= indoor_course/01_D1_tcc-1d-40mm
START ?= 0
SECONDS ?= 15
PLAY_FAMILIES ?= ca_cfar grid
PLAY_ARGS ?=
play:                                  # video: camera + instantaneous radar heatmap + detections + truth
	uv run --group analysis python -m analysis.play --rec $(REC) --start $(START) --seconds $(SECONDS) \
	  --families $(PLAY_FAMILIES) $(PLAY_ARGS)
analysis:                              # every step, full data, in order
	$(AN) all $(AN_ARGS)
analysis-quick:                        # every step on a few seconds per recording, then the figures
	$(AN) all $(AN_ARGS) --quick --protocol both

# Everything that depends on the map ground truth, into a new results folder (RUN_TO), reusing the AprilTag poses
# and the radar-camera calibration of RUN_FROM (they do not depend on the maps). Tuning as in analysis-v2: pooled,
# arc objective, TRIALS trials, TUNE_FAMILIES. About 1.5 h on a 4-core PC.
RUN_FROM      ?= analysis-v4
RUN_TO        ?= analysis-v5
TUNE_FAMILIES ?= thr ca_cfar rd_cfar grid grid_doppler
AN_BASE = --trials $(TRIALS) --protocol $(PROTOCOL) --workers $(WORKERS) --tag-step $(TAG_STEP) --model $(MAP_MODEL)
analysis-from-truth: export RAVIDATA_RUN = $(RUN_TO)
analysis-from-truth:
	uv run --group analysis python -m analysis.seed $(RUN_FROM)
	$(AN) truth $(AN_BASE)
	$(AN) sensor $(AN_BASE)
	$(AN) eval $(AN_BASE)
	$(AN) ablation $(AN_BASE)
	$(AN) opt $(AN_BASE) --objective arc --families $(TUNE_FAMILIES)
	$(AN) eval-tuned $(AN_BASE) --objective arc --families $(TUNE_FAMILIES)
	$(AN) floor $(AN_BASE)
	$(AN) plots $(AN_BASE)
	$(AN) report $(AN_BASE)
	$(AN) story $(AN_BASE)

# finish a run that stopped after eval-tuned (e.g. make analysis-tail RUN_TO=analysis-v4)
analysis-tail: export RAVIDATA_RUN = $(RUN_TO)
analysis-tail:
	$(AN) floor $(AN_BASE)
	$(AN) plots $(AN_BASE)
	$(AN) report $(AN_BASE)
	$(AN) story $(AN_BASE)

# analysis-v5: the last checks before writing (analysis/v5.py). Reads results/analysis-v4 only; every part writes
# into its own new folder results/analysis-v5/<part> and refuses to reuse a folder it did not finish (never overwrites).
V5_PARTS ?=
analysis-v5-plan:
	uv run --group analysis python -m analysis.v5 plan $(V5_PARTS)
analysis-v5:
	uv run --group analysis python -m analysis.v5 run $(V5_PARTS) --trials $(TRIALS) --workers $(WORKERS)
analysis-v5-summary:
	uv run --group analysis python -m analysis.v5 summary

# analysis-v7: the radar as a ruler for the camera's 3D map (analysis/radar_scale.py). Needs make data-analysis and
# results/analysis-v4 (map_scale: the AprilTag sightings that judge the result).
RS_ARGS ?=
radar-scale:
	uv run --group analysis python -m analysis.radar_scale $(RS_ARGS)

# Figures of the radar as a ruler: first the selection tables (plan of every figure + candidate frames with
# thumbnails, results/analysis-v7/radar_scale/selecao/selecao.html), after `make radar-scale`. Seconds.
radar-figs-select:
	uv run --group analysis python -m analysis.radar_figs --select

# Every figure with its caption; figures 2, 3 and 6 as a gallery of candidate frames to choose from
# (results/analysis-v7/radar_scale/figuras/galeria.html). About a minute.
RF_ARGS ?=
radar-figs:
	uv run --group analysis python -m analysis.radar_figs --all $(RF_ARGS)

# Learned obstacle detector (analysis/detector.py): the analysis-v6 labels train a small 1D CNN that answers "how far
# is the nearest obstacle?" from the last range profiles; scored like the classical detectors, next to them.
DET_EPOCHS ?= 25
detector: detector-data detector-train detector-validate
detector-data:                          # needs make data-analysis and results/analysis-v6/profiles
	uv run --group analysis python -m analysis.detector export
detector-train:                         # torch (CPU); two cross-validation schemes, ~5-10 min in all
	uv run --group detector python -m analysis.detector train --epochs $(DET_EPOCHS)
detector-validate:
	uv run --group analysis python -m analysis.detector validate

# analysis-v6: what each radar return is (analysis/v6.py, analysis/labels.py). Reads results/analysis-v4 only; writes
# only new folders results/analysis-v6/<part> and refuses to reuse a folder it did not finish (never overwrites).
V6_PARTS ?=
analysis-v6-plan:
	uv run --group analysis python -m analysis.v6 plan $(V6_PARTS)
analysis-v6:
	uv run --group analysis python -m analysis.v6 run $(V6_PARTS)
analysis-v6-summary:
	uv run --group analysis python -m analysis.v6 summary

# The thesis figures: data from results/$(FIG_RUN) (analysis/paper/build.py), copied into the thesis repository, then
# compiled there by its figures/build.py (Typst) into $(THESIS)/figures/out/*.png / *.pdf.
FIG_RUN ?= analysis-v4
THESIS  ?= ../../UTFPR/tcc1
paper-figures: export RAVIDATA_RUN = $(FIG_RUN)
paper-figures: export TCC_FIGURES = $(abspath $(THESIS))/figures/data
paper-figures:
	uv run --group analysis python -m analysis.nada --merge || true
	uv run --group analysis python -m analysis.nada --export
	uv run --group analysis python scripts/noise_ceiling_v6.py
	uv run --group analysis python scripts/nada_none_gap.py
	uv run --group analysis python -m analysis.paper.build
	cd "$(THESIS)" && uv run --no-project --with typst python figures/build.py

# Pick the moments the thesis figures show (analysis/paper/picker.py); then make paper-figures.
figure-picker: export RAVIDATA_RUN = $(FIG_RUN)
figure-picker:
	uv run --group analysis --with typst python -m analysis.paper.picker --thesis "$(abspath $(THESIS))"

dataset: install
	$(UV) run python scripts/hf_dataset.py all

dataset-upload: install
	$(UV) run python scripts/hf_dataset.py upload --repo $(HF_REPO)

HF_RELEASE_ARGS ?= --yes
hf-status:                             # read-only comparison with the hub
	uv run python scripts/hf_release.py status --repo $(HF_REPO)

hf-patch:                              # local metadata -> the code's dataset version (idempotent, no upload)
	uv run python scripts/hf_release.py patch

hf-release: hf-patch                   # tag the old state, upload what changed, tag the new version
	uv run python scripts/hf_release.py upload --repo $(HF_REPO) $(HF_RELEASE_ARGS)

pod: $(UV)
	$(POD_ENV) bash pod/pod.sh all

pod-test pod-setup pod-data pod-frames pod-check pod-run pod-upload pod-stop: $(UV)
	$(POD_ENV) bash pod/pod.sh $(@:pod-%=%)

LOG_LINES ?= 25
pod-status:
	@python3 pod/status.py $(LOG_LINES)

pod-watch:
	watch -n 30 python3 pod/status.py $(LOG_LINES)

pod-clean:
	rm -rf work pod/third_party
