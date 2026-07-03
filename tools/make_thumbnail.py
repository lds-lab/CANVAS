"""
Thumbnail generator for the CANVAS simulator.

Runs ``examples/simulation_mpc_lqt.py`` on a configurable list of
scenes, grabs a representative frame from each run, and composes them
into a single thumbnail figure suitable for the paper / README.

Prerequisites
-------------
The datasets, pretrained model weights, and per-frame background
images must already be on disk.  From the repo root::

    bash assets/download_assets.sh          # datasets + tpp weights
    # (frame folders assets/frames/<scene>/<t>.png must also exist
    #  -- the script uses the same ``path_to_frames`` that
    #  ``examples/simulation_mpc_lqt.py`` uses)

Usage
-----
::

    python tools/make_thumbnail.py \\
        --predictor traj \\
        --scenes zara1 zara2 hotel eth univ snu-asri \\
        --path_to_frames /abs/path/to/frames \\
        --output thumbnail.png

The script is intentionally a thin wrapper around the same primitives
used in ``examples/simulation_mpc_lqt.py``; scene-specific initial
robot poses, goals, and time windows are taken from the identical
``scenario_configs`` dictionary.
"""

import argparse
import os
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canvas.competency_indices.core import ConformalizedCompetencyIndex
from canvas.conformal_predictors import LinearQuantileTracker
from canvas.conformal_predictors.scores import (
    ActionDivergenceScoreFunction,
    PlanningRegretScoreFunction,
    PositionalDisplacementScoreFunction,
)
from canvas.controllers.mpc import BaseMPC  # avoid canvas.controllers.__init__ (pulls pytorch_mppi)
from canvas.datasets import RegisteredDatasets
from canvas.envs.env import Environment
from canvas.predictors import Predictors


def _state(vec):
    return {
        "position_x": float(vec[0]),
        "position_y": float(vec[1]),
        "orientation_z": float(vec[2]),
    }


SCENARIO_CONFIGS = {
    "zara1":    {"init_robot_state": _state([12., 5., np.pi]),       "goal_pos": np.array([3., 6.]),   "t_begin": 1,   "t_end": 100},
    "zara2":    {"init_robot_state": _state([1., 6., 0.]),           "goal_pos": np.array([14., 5.]),  "t_begin": 1,   "t_end": 200},
    "hotel":    {"init_robot_state": _state([-1.5, 0., -np.pi / 2]), "goal_pos": np.array([2., -6.]),  "t_begin": 78,  "t_end": 200},
    "eth":      {"init_robot_state": _state([5., 1., np.pi / 2.]),   "goal_pos": np.array([3., 10.]),  "t_begin": 1,   "t_end": 100},
    "univ":     {"init_robot_state": _state([3.5, 2., np.pi / 4.]),  "goal_pos": np.array([11.5, 8.5]),"t_begin": 1,   "t_end": 300},
    "snu-asri": {"init_robot_state": _state([0., 0., 0.]),           "goal_pos": np.array([6., -5.]), "t_begin": 100, "t_end": 250},
}

# Thumbnail-only window overrides, used to land the robot in a denser
# pedestrian window than the default simulation config provides.
# Applied by ``_snapshot_frame`` only; SCENARIO_CONFIGS itself is left
# identical to examples/simulation_mpc_lqt.py.
DENSE_WINDOW_OVERRIDES = {
    "hotel": {"t_begin": 1615, "t_end": 1700},
}


def _count_nearby(obs, radius=4.0):
    ego = obs["ego"]
    xy = np.array([ego["position_x"], ego["position_y"]])
    n = 0
    for h in obs["non-ego"].values():
        if np.linalg.norm(h[-1] - xy) < radius:
            n += 1
    return n


def _snapshot_frame(
    scene: str,
    predictor: str,
    baseline: str,
    path_to_frames: str,
    snapshot_frac: float,
    out_dir: str,
    min_peds: int = 0,
):
    """Run one scene up to ``snapshot_frac`` of its window, save a PNG."""

    cfg = dict(SCENARIO_CONFIGS[scene])
    cfg.update(DENSE_WINDOW_OVERRIDES.get(scene, {}))
    t_begin, t_end = cfg["t_begin"], cfg["t_end"]
    snap_t = int(t_begin + (t_end - t_begin) * snapshot_frac)
    prediction_horizon, history_len = 16, 8

    dataset = RegisteredDatasets[scene]
    env = Environment(
        dataset=dataset,
        **cfg,
        history_len=history_len,
        prediction_horizon=prediction_horizon,
        path_to_frames=path_to_frames,
        path_to_save=os.path.join(out_dir, f"viz_{scene}"),
    )

    pred = Predictors(
        chosen_predictor=predictor,
        prediction_len=prediction_horizon,
        history_len=history_len,
        dt=env.dt,
        dataset=scene,
        device="cpu",
    )
    pred_base = Predictors(
        chosen_predictor=baseline,
        prediction_len=prediction_horizon,
        history_len=history_len,
        dt=env.dt,
        dataset=scene,
        device="cpu",
    )

    d_min = 0.4 + 0.1 / np.sqrt(2.0)
    mpc = BaseMPC(
        prediction_horizon=prediction_horizon,
        dt=env.dt,
        goal=env.goal,
        d_min=d_min,
        geometry=env.geometry,
        solve_nlp=False,  # skip IPOPT/SNOPT refinement for the thumbnail
    )

    # Register the three conformal CIs so the rendered frame can be
    # optionally annotated with competency values.
    cp_kwargs = dict(target_miscoverage_level=0.4, step_size=0.02,
                     delay=prediction_horizon, sample_size=3)
    pd_s = PositionalDisplacementScoreFunction(prediction_horizon, step=6, clip=100.)
    ad_s = ActionDivergenceScoreFunction(prediction_horizon, clip=100.)
    pr_s = PlanningRegretScoreFunction(prediction_horizon, clip=100.)
    ci = ConformalizedCompetencyIndex(prefix_len=env.t_begin, momentum=0.7)
    ci.register(pd_s, LinearQuantileTracker(**cp_kwargs), name="PD")
    ci.register(ad_s, LinearQuantileTracker(**cp_kwargs), name="AD")
    ci.register(pr_s, LinearQuantileTracker(**cp_kwargs), name="PR")

    obs, info = env.reset()
    frame = 0
    truncated = False
    # Best candidate: render each candidate frame immediately (since
    # env.render reads the current env state for the robot sprite /
    # history trajectory) and keep the PNG of the best one.
    best = None  # (key, timestep, png_path)
    cand_dir = os.path.join(out_dir, f"{scene}_cands")
    os.makedirs(cand_dir, exist_ok=True)
    while not truncated:
        pr_res = pred(obs["non-ego"])
        pr_base = pred_base(obs["non-ego"])

        ci.update(obs)
        if frame >= prediction_horizon:
            ci.forward()
        else:
            ci.pad(0.5)

        u, cinfo = mpc(obs, pr_res)
        u2, cinfo2 = mpc(obs, pr_base)

        ci.save_snapshot({
            "obs": obs, "controller": deepcopy(mpc),
            "action": u, "action_base": u2,
            "U": cinfo["U"], "U_base": cinfo2["U"],
            "prediction": pr_res, "prediction_base": pr_base,
            "context": {},
        })

        # Begin considering snapshot candidates after the CI warmup period.
        if frame >= prediction_horizon:
            n_peds = _count_nearby(obs)
            past_snap = env.timestep >= snap_t
            bonus = 0.5 if past_snap else 0.0
            key = n_peds + bonus

            if past_snap and n_peds >= min_peds:
                cand_fig, _ = env.render(
                    c=ci.get_history(name="PR"),
                    hc=ci.get_history(name="PR"),
                    open_loop=cinfo["X"][:, :2],
                    open_loop_base=cinfo2["X"][:, :2],
                )
                png_path = os.path.join(out_dir, f"{scene}.png")
                cand_fig.savefig(png_path, bbox_inches="tight", pad_inches=0, dpi=150)
                plt.close(cand_fig)
                return png_path

            if best is None or key > best[0]:
                cand_fig, _ = env.render(
                    c=ci.get_history(name="PR"),
                    hc=ci.get_history(name="PR"),
                    open_loop=cinfo["X"][:, :2],
                    open_loop_base=cinfo2["X"][:, :2],
                )
                cand_path = os.path.join(cand_dir, f"t{env.timestep:04d}.png")
                cand_fig.savefig(cand_path, bbox_inches="tight", pad_inches=0, dpi=150)
                plt.close(cand_fig)
                best = (key, env.timestep, cand_path)

        obs, terminated, truncated, info = env.step(u)
        frame += 1
        if terminated:
            break

    if best is None:
        raise RuntimeError(
            f"scene {scene}: no frame captured (snap_t={snap_t})"
        )
    print(
        f"  [{scene}] using fallback t={best[1]} with key={best[0]}"
    )
    png_path = os.path.join(out_dir, f"{scene}.png")
    # Copy best candidate to the canonical path.
    Image.open(best[2]).save(png_path)
    return png_path


def _trim_white_border(im, tol=245):
    """Crop near-white rows/cols from all four edges."""
    arr = np.asarray(im)
    mask = arr.min(axis=-1) <= tol  # True where pixel is not white
    if not mask.any():
        return im
    ys, xs = np.where(mask)
    top, bottom = ys.min(), ys.max() + 1
    left, right = xs.min(), xs.max() + 1
    return im.crop((left, top, right, bottom))


def _load_label_font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _annotate(im, text):
    """Draw a bold label in the upper-left corner with a dark outline."""
    font_size = max(18, im.height // 18)
    font = _load_label_font(font_size)
    margin = max(6, font_size // 3)
    draw = ImageDraw.Draw(im)
    draw.text(
        (margin, margin),
        text,
        font=font,
        fill=(255, 255, 255),
        stroke_width=max(2, font_size // 10),
        stroke_fill=(0, 0, 0),
    )
    return im


def compose_grid(image_paths, out_path, cols=3, pad=0, labels=None):
    imgs = [_trim_white_border(Image.open(p).convert("RGB")) for p in image_paths]
    # Normalize heights
    h = min(im.height for im in imgs)
    imgs = [im.resize((int(im.width * h / im.height), h)) for im in imgs]
    if labels is not None:
        assert len(labels) == len(imgs)
        imgs = [_annotate(im, lbl) for im, lbl in zip(imgs, labels)]
    rows = (len(imgs) + cols - 1) // cols
    row_imgs = []
    for r in range(rows):
        row = imgs[r * cols:(r + 1) * cols]
        w = sum(im.width for im in row) + pad * (len(row) - 1)
        strip = Image.new("RGB", (w, h), "white")
        x = 0
        for im in row:
            strip.paste(im, (x, 0))
            x += im.width + pad
        row_imgs.append(strip)

    total_w = max(im.width for im in row_imgs)
    total_h = sum(im.height for im in row_imgs) + pad * (len(row_imgs) - 1)
    canvas = Image.new("RGB", (total_w, total_h), "white")
    y = 0
    for im in row_imgs:
        canvas.paste(im, (0, y))
        y += im.height + pad
    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=list(SCENARIO_CONFIGS.keys()))
    parser.add_argument("--predictor", default="traj")
    parser.add_argument("--predictor_base", default="linear")
    parser.add_argument("--path_to_frames", required=True)
    parser.add_argument("--snapshot_frac", type=float, default=0.5,
                        help="Fraction of the scene window at which to grab a frame.")
    parser.add_argument("--output", default="thumbnail.png")
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--pad", type=int, default=0,
                        help="Pixel gap between tiles (default: 0, no margin).")
    parser.add_argument("--min_peds_ethucy", type=int, default=3,
                        help="Minimum nearby pedestrians for ETH/UCY scenes.")
    parser.add_argument("--tmp_dir", default="tmp_thumbnail")
    parser.add_argument("--frames_dir", default="thumbnail_frames",
                        help="Directory to also store unlabeled per-scene PNGs.")
    args = parser.parse_args()

    ethucy = {"eth", "hotel", "zara1", "zara2", "univ"}
    os.makedirs(args.tmp_dir, exist_ok=True)
    os.makedirs(args.frames_dir, exist_ok=True)
    pngs = []
    for scene in args.scenes:
        min_peds = args.min_peds_ethucy if scene in ethucy else 0
        print(f"[{scene}] rendering thumbnail (min_peds={min_peds})...")
        png = _snapshot_frame(
            scene=scene,
            predictor=args.predictor,
            baseline=args.predictor_base,
            path_to_frames=args.path_to_frames,
            snapshot_frac=args.snapshot_frac,
            out_dir=args.tmp_dir,
            min_peds=min_peds,
        )
        pngs.append(png)
        Image.open(png).save(os.path.join(args.frames_dir, f"{scene}.png"))

    compose_grid(pngs, args.output, cols=args.cols, pad=args.pad,
                 labels=[s.lower() for s in args.scenes])
    print(f"thumbnail saved to {args.output}")
    print(f"unlabeled per-scene frames saved under {args.frames_dir}/")


if __name__ == "__main__":
    main()
