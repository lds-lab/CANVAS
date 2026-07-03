# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CANVAS (Competency-Aware Navigation Assessment for Pedestrian Trajectory Forecasting) evaluates pedestrian-trajectory predictors by running a unicycle ego-robot through dataset-driven, open-loop replays of recorded crowds (ETH/UCY + an in-house SNU-ASRI lobby dataset) and computing per-frame *competency indices* derived from adaptive conformal prediction.

## Setup

- Clone with `--recurse-submodules` (the `canvas/controllers/pytorch_mppi` submodule is required for the MPPI controller and must additionally be `pip install -e canvas/controllers/pytorch_mppi`).
- Conda env: `environment_full.yml` (env name `conformal`, Python 3.13, PyTorch 2.6, NumPy 2.1).
- Datasets (`.npy` arrays) and pretrained model weights (Trajectron++ etc.) are NOT in the repo. Run `bash assets/download_assets.sh` (uses `gdown`) to populate `assets/datasets/`, `assets/videos/`, and `assets/models/`. Frame-image folders for visualization (`assets/frames/<scene>/<t>.png`) are also expected by `Environment.render()`.
- Headless / no-display: `export QT_QPA_PLATFORM=offscreen`.

## Common commands

```bash
# Single experiment (entrypoint expected by README/run.sh):
python main_program.py --dataset <eth|hotel|zara1|zara2|univ|snu-asri|snu-asri-ood> \
                       --predictor <linear|eigen|traj|koopcast|socialvae|STGCNN> \
                       --controller <mpc|mppi> \
                       --prediction_len 12 --history_len 8 \
                       --t_begin 40 --t_end 200 --ci_mode <pos|act|reg>

# Batch sweep across predictors x grid/mppi controllers:
bash run.sh

# OOD detection / IID-vs-OOD competency comparison:
python main.py --algorithm <mahalanobis|knn|kde|tsne> --model <predictor>
# (NOTE: this script imports from a non-existent ./algorithms/ package; the OOD
# pipeline described in the architecture appendix is not present in the current tree.)

# Tests are plain scripts, no pytest config — run individually:
python tests/test_registered_datasets.py
python tests/test_env_visualization.py
python tests/test_truncated_history.py
python tests/test_mppi.py
```

The numerous root-level `simulation_*.py` and `examples/simulation_*.py` files are historical experiment drivers (different controller/predictor/visualization combos). Prefer `simulation.py` + `main_program.py` for the current pipeline; treat the others as references unless the user asks for them.

## Architecture

The pipeline is built around one data contract: every predictor / score / controller exchanges `Dict[int, np.ndarray]` keyed by pedestrian id, with histories of shape `(H, 2)` and futures of shape `(N, 2)`. Don't introduce adapter layers — uphold the dict contract instead.

Per-frame loop (in `Simulation.run` in `simulation.py`):

1. `obs = env._get_obs()` returns `{'ego': {position_x,position_y,orientation_z}, 'non-ego': Dict[int, ndarray(H,2)]}`.
2. `predictor(obs['non-ego'])` → `Dict[int, ndarray(N,2)]`. A second `linear` baseline predictor is *always* run alongside for ratio-based scoring.
3. `CompetencyIndex.update(obs)` appends to score-function buffers; `forward()` once `frame >= prediction_len`, else `pad(0.5)`.
4. `controller(**obs['ego'], boxes=persistent_static_boxes, predictions=..., confidence_intervals=..., goal=...)` returns `(velocity, info, minimum, intermediate, terminal, control, minimal)`.
5. Apply `velocity[0]` via `env.step(...)`.

### Module map (`canvas/`)

- `datasets/` — `Dataset` wraps a single `.npy` of shape `(T, n_agents, 2)` with NaN-interpolation; `RegisteredDatasets` (in `datasets/__init__.py`) maps short names → `Dataset`. `dataset_loader.py` provides `DatasetSpec` (background image extent + hand-coded `static_regions` per scene).
- `envs/env.py` — `Environment` replays a dataset and integrates ego unicycle dynamics (`x += dt·v·cosθ`, etc.). `reset()`/`step()`/`render()` mimic gym; `render()` uses per-scene homography in `assets/homographies/<name>.txt`.
- `predictors/` — `Predictors` is a string-dispatched factory (`linear`, `traj`/`tpp`, `eigen`, `gp`, `koopcast`, `socialvae`, `STGCNN`/`socialstgcnn`, `pytorch`). Per-predictor model paths are **hardcoded inside the constructor**, indexed by dataset name (e.g., adding a new dataset requires editing every predictor branch). The submodule layout under `predictors/` (e.g., `eigen/`, `trajectron/`, `koopcast/`, `Social_STGCNN/`, `SocialVAE/`) is independent code per model.
- `controllers/` — `controllers` factory in `controllers/controller.py` only wires `mpc` (`BaseMPC`) and `mppi` (`KernelMPPI`) right now, even though `grid`, `sampling`, `conformal`, `ecp_mpc` modules exist (they're commented out). README claims more options than the factory exposes.
- `conformal_predictors/` — `DelayedACI` (lagged adaptive CP, Dixit et al. 2023). `ScoreFunction` subclasses (`scores.py`): `PositionalDisplacementScoreFunction` (PD), `ActionDivergenceScoreFunction` (AD), `PlanningRegretScoreFunction` (PR). Hindsight variants in `hindsight_scores.py`. Each AD/PR score requires a snapshot dict (`controller`, `action`/`U`, `context`, `prediction`, `obs`) saved each frame via `score.save_snapshot(...)`.
- `competency_indices/core.py` — three CI classes that convert score(s) → `1/(1+s)` ∈ [0,1]: `MovingAverageCompetencyIndex`, `ConformalizedCompetencyIndex` (composes a score + an ACI), `HindsightCompetencyIndex`. Use `register(score, cp, name)` → `update(obs)` each frame → `forward()` to produce CIs; `pad(0.5)` is used until enough history accumulates.
- `detection/` — pedestrian detection utilities (peripheral to the prediction/CI loop).

`ci_mode` in `Simulation.__init__` selects which score/ACI is registered: `'pos'` (PD, no controller dependency), `'act'` (AD, needs controller), `'reg'` (PR, needs controller cost API).

## Repo conventions and gotchas

- **`canvas/__init__.py` is empty (everything commented out).** Many root scripts and the README still write `from canvas import Predictors, region_to_box, RegisteredDatasets, Environment, ...`. As-is these imports fail; either use the submodule paths (`from canvas.predictors import Predictors`, `from canvas.datasets import RegisteredDatasets`, `from canvas.envs.env import Environment`) or re-enable the `__init__` re-exports. `region_to_box` is defined locally in some `examples/simulation_*.py` files — there is no canonical canvas-level export of it.
- **Hardcoded absolute paths for `path_to_frames`** (e.g., `/home/core/Documents/CANVAS/assets/frames`) are scattered across `main_program.py`, `tests/`, and `examples/`. Edit before running on a fresh machine. Listed in the README to-do as future work.
- **Pretrained-model paths inside `Predictors`** are written as strings relative to CWD (`canvas/predictors/eigen/models/...`, `canvas/predictors/koopcast/data/...`, `/checkpoint/social-stgcnn-...`). Run from repo root and place model files at the literal expected paths.
- **`DelayedACI.update` prints `self._alpha_t` every frame** — a debug print left in production code. Strip it if you need quiet logs.
- `Simulation.run` references `self.verbose`, `self.sf`, `self.aci_energy` and `confidence_intervals` (used in the controller call) without ever assigning them in `__init__`. The current `simulation.py` will raise `AttributeError`/`NameError` on the first frame; the working drivers are the experiment-specific scripts (`simulation_mpc_lqt.py`, `simulation_mppi.py`, `simulation_grid.py`, etc.).
- Visualization assumes a frame for every timestep at `assets/frames/<dataset_label>/<t>.png` (except `snu-asri{,-ood}`, which uses the static `assets/snu-asri.png` and explicit `extent`).

## Extension points

- **New predictor:** implement a callable taking `Dict[int, ndarray(H,2)]` → `Dict[int, ndarray(N,2)]`, then add a name + branch in `canvas/predictors/predictor.py::Predictors.__init__` (and per-dataset model paths if needed).
- **New competency metric:** subclass `ScoreFunction` with `compute(...)` returning `(E_model, E_baseline)` (the wrapper applies `(E+ε)/(E_base+ε)` and clip). Register it via `CompetencyIndex.register(score, cp_module, name)`.
- **New dataset:** drop a `.npy` of shape `(T, n, 2)` under `assets/datasets/...`, register it in `canvas/datasets/__init__.py::PATHS_REGISTERED` (set `dt` accordingly: ETH/UCY = 0.4, SNU-ASRI = 0.1), add a `DatasetSpec` (`get_dataset_spec`) and a `_make_regions` entry, and add a per-dataset model path in each predictor branch you need.
