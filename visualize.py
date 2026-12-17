"""
Rollout evaluation and visualization utility for evolved LASeR robot designs.

Supports:
  - Automatic selection of the top-ranked robot in an experiment directory (or a specific
    `--generation` and `--label`, or explicit `--body` and `--ctrl` files).
  - Headless deterministic rollout verification (`--no-render`).
  - GIF export (`--out-gif robot.gif`; run under `xvfb-run -a` on headless Linux servers).
  - Live OpenGL window rendering (`--screen`).

Example usage:
  # Headless rollout check of the best robot in an experiment
  python visualize.py --exp-dir saved_data/Carrier-v0_LASeR_seed0 --env-name Carrier-v0 --no-render

  # Export an animated GIF on a headless Linux server
  xvfb-run -a python visualize.py \
      --exp-dir saved_data/Carrier-v0_LASeR_seed0 \
      --env-name Carrier-v0 \
      --out-gif carrier_best.gif
"""

import argparse
import json
import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
for _ext in (
    _ROOT_DIR,
    os.path.join(_ROOT_DIR, "externals", "pytorch_a2c_ppo_acktr_gail"),
    os.path.abspath(os.path.join(_ROOT_DIR, "..", "externals", "pytorch_a2c_ppo_acktr_gail")),
):
    if os.path.isdir(_ext) and _ext not in sys.path:
        sys.path.insert(0, _ext)

import evogym.envs  # noqa: F401
from evogym.utils import get_full_connectivity

from ppo.envs import make_vec_envs
from ppo.utils import get_vec_normalize


def _load_controller(ctrl_path: str):
    try:
        return torch.load(ctrl_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(ctrl_path, map_location="cpu")


def _resolve_best_from_exp(
    exp_dir: str,
    generation: Optional[int] = None,
    label: Optional[str] = None,
) -> Tuple[str, str, int, str, float]:
    """Locate `(body_npz_path, ctrl_pt_path, gen, label, fitness)` from `exp_dir`."""
    if generation is not None:
        candidate_gens = [int(generation)]
    else:
        candidate_gens = sorted(
            int(d.split("_", 1)[1])
            for d in os.listdir(exp_dir)
            if d.startswith("generation_") and d.split("_", 1)[1].isdigit()
        )
    if not candidate_gens:
        raise ValueError("No generation_* directories found in {}".format(exp_dir))

    best_entry: Optional[Tuple[str, str, int, str, float]] = None
    for g in candidate_gens:
        gdir = os.path.join(exp_dir, "generation_{}".format(g))
        out_txt = os.path.join(gdir, "output.txt")
        if not os.path.isfile(out_txt):
            continue
        with open(out_txt, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) < 2:
                    continue
                lbl, fit = parts[0], float(parts[1])
                if label is not None and lbl != str(label):
                    continue
                body_p = os.path.join(gdir, "structure", "{}.npz".format(lbl))
                ctrl_p = os.path.join(
                    gdir, "controller", "robot_{}_controller.pt".format(lbl)
                )
                if os.path.isfile(body_p) and os.path.isfile(ctrl_p):
                    if best_entry is None or fit >= best_entry[4]:
                        best_entry = (body_p, ctrl_p, g, lbl, fit)
                if label is not None and best_entry is not None:
                    return best_entry

    if best_entry is None:
        raise FileNotFoundError(
            "Could not find matching structure (.npz) and controller (.pt) in {}".format(
                exp_dir
            )
        )
    return best_entry


def build_visualize_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize or verify evolved LASeR robots")
    parser.add_argument("--env-name", type=str, default=None, help="EvoGym task name (e.g. Carrier-v0)")
    parser.add_argument("--exp-dir", type=str, default=None, help="path to saved_data/<experiment>")
    parser.add_argument("--generation", type=int, default=None, help="specific 0-indexed generation")
    parser.add_argument("--label", type=str, default=None, help="specific robot label in generation")
    parser.add_argument("--body", type=str, default=None, help="direct path to structure .npz/.npy")
    parser.add_argument("--ctrl", type=str, default=None, help="direct path to controller .pt")
    parser.add_argument("--seed", type=int, default=0, help="evaluation seed (default: 0)")
    parser.add_argument("--out-gif", type=str, default=None, help="output GIF file path")
    parser.add_argument("--resolution", type=str, default="800x400", help="render WxH (default: 800x400)")
    parser.add_argument("--fps", type=int, default=50, help="output GIF frames per second (default: 50)")
    parser.add_argument("--screen", action="store_true", default=False, help="render to interactive window")
    parser.add_argument("--no-render", action="store_true", default=False, help="run rollout without OpenGL rendering")
    parser.add_argument("--stochastic", action="store_true", default=False, help="sample stochastic actions instead of deterministic mean")
    return parser


def main() -> None:
    args = build_visualize_parser().parse_args()

    if args.body and args.ctrl:
        body_path, ctrl_path = args.body, args.ctrl
    elif args.exp_dir:
        body_path, ctrl_path, gen, lbl, fit = _resolve_best_from_exp(
            args.exp_dir, generation=args.generation, label=args.label
        )
        print(
            "Selected generation {} robot {} (recorded fitness {:.4f})".format(
                gen, lbl, fit
            )
        )
    else:
        raise ValueError("Specify either --exp-dir or both --body and --ctrl.")

    env_name = args.env_name
    if env_name is None and args.exp_dir:
        meta_json = os.path.join(args.exp_dir, "metadata.json")
        if os.path.isfile(meta_json):
            with open(meta_json, "r", encoding="utf-8") as f:
                env_name = json.load(f).get("env_name")
    if not env_name:
        raise ValueError("--env-name is required when metadata.json is not present.")

    if body_path.endswith(".npy"):
        body = np.asarray(np.load(body_path), dtype=np.int64)
        conn = get_full_connectivity(body)
    else:
        z = np.load(body_path)
        body = np.asarray(z[z.files[0]], dtype=np.int64)
        conn = z[z.files[1]] if len(z.files) > 1 else get_full_connectivity(body)

    print("Morphology:\n{}".format(body))

    # Match `ppo/evaluate.py` deterministic evaluation seed offset (`seed + 1` for 1 eval env)
    env = make_vec_envs(
        env_name, (body, conn), args.seed + 1, 1, None, None, "cpu", True
    )
    try:
        render_img = args.out_gif is not None and not args.no_render
        render_screen = args.screen and not args.no_render

        if render_img or render_screen:
            w, h = [int(x) for x in args.resolution.lower().split("x")]
            try:
                env.get_attr("default_viewer", indices=None)[0].set_resolution((w, h))
            except Exception:
                pass

        actor_critic, obs_rms = _load_controller(ctrl_path)
        vec_norm = get_vec_normalize(env)
        if vec_norm is not None:
            vec_norm.eval()
            vec_norm.obs_rms = obs_rms

        rhs = torch.zeros(1, actor_critic.recurrent_hidden_state_size)
        masks = torch.zeros(1, 1)
        obs = env.reset()

        frames = []
        if render_img:
            frames.append(env.render(mode="img"))
        elif render_screen:
            env.render(mode="screen")

        done = False
        steps = 0
        raw_reward_sum = 0.0
        episode_reward = None

        while not done:
            with torch.no_grad():
                _, action, _, rhs = actor_critic.act(
                    obs, rhs, masks, deterministic=not args.stochastic
                )
            obs, reward, done_arr, infos = env.step(action)
            done = bool(done_arr[0])
            steps += 1
            raw_reward_sum += float(reward[0][0])
            if "episode" in infos[0]:
                episode_reward = float(infos[0]["episode"]["r"])
            if not done:
                if render_img:
                    frames.append(env.render(mode="img"))
                elif render_screen:
                    env.render(mode="screen")
            masks.fill_(0.0 if done else 1.0)

        reported = episode_reward if episode_reward is not None else raw_reward_sum
        print(
            "Rollout completed in {} steps | Cumulative episode reward: {:.4f}".format(
                steps, reported
            )
        )

        if render_img and frames and args.out_gif:
            import imageio

            out_parent = os.path.dirname(os.path.abspath(args.out_gif))
            if out_parent:
                os.makedirs(out_parent, exist_ok=True)
            imageio.mimsave(args.out_gif, frames, fps=args.fps)
            print("Saved GIF ({} frames) to {}".format(len(frames), args.out_gif))
    finally:
        env.close()


if __name__ == "__main__":
    main()
