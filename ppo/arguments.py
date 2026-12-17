"""
Unified command-line argument parser for LASeR outer-loop evolution
and PPO inner-loop policy optimization.

All default hyperparameters match Section 4.1 and Appendix C (Table 3)
of Song et al., ICLR 2025.
"""

import argparse
from typing import List, Optional

import torch


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LASeR: LLM-Aided Evolutionary Search for Robot Design Automation (ICLR 2025)"
    )

    # --- LASeR evolutionary outer-loop arguments (Table 3 & Section 4.1) ---
    laser_group = parser.add_argument_group("LASeR Evolutionary Outer Loop")
    laser_group.add_argument(
        "--tasks",
        nargs="+",
        default=["Carrier-v0"],
        help="EvoGym task(s) to evolve (e.g. Walker-v0 Carrier-v0 Pusher-v0 Catcher-v0)",
    )
    laser_group.add_argument(
        "--pop-size",
        type=int,
        default=25,
        help="population size N per generation (default: 25)",
    )
    laser_group.add_argument(
        "--structure-shape",
        type=int,
        nargs=2,
        default=[5, 5],
        metavar=("HEIGHT", "WIDTH"),
        help="robot voxel grid bounding box H W (default: 5 5; use 10 10 for Appendix G)",
    )
    laser_group.add_argument(
        "--max-evaluations",
        type=int,
        default=1000,
        help="maximum number of unique robot evaluations M (default: 1000)",
    )
    laser_group.add_argument(
        "--train-iters",
        type=int,
        default=1000,
        help="number of PPO policy update iterations per robot evaluation (default: 1000)",
    )
    laser_group.add_argument(
        "--num-cores",
        type=int,
        default=25,
        help="number of parallel robot PPO jobs per generation (default: 25)",
    )
    laser_group.add_argument(
        "--warm-start-gens",
        type=int,
        default=5,
        help="number of initial generations using traditional EA warm start (default: 5, i.e. gens 0..4)",
    )
    laser_group.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="custom experiment folder name under saved_data/ (auto-named if omitted)",
    )
    laser_group.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="parent directory for saved_data/ (defaults to repository root)",
    )
    laser_group.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="overwrite existing experiment directory non-interactively if it exists",
    )
    laser_group.add_argument(
        "--resume-gen",
        type=int,
        default=None,
        help="resume an existing experiment from a 0-indexed generation directory",
    )
    laser_group.add_argument(
        "--init-dir",
        type=str,
        default=None,
        help="directory of zero-shot robot proposals (.npy/.npz) for knowledge-transfer initialization (Section 3.4)",
    )

    # --- LLM & DiRect mechanism arguments (Section 3.2, 3.3, 4.3) ---
    llm_group = parser.add_argument_group("LLM Search Operator & DiRect")
    llm_group.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI-compatible chat model name (default: gpt-4o-mini)",
    )
    llm_group.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key (defaults to OPENAI_API_KEY environment variable)",
    )
    llm_group.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (defaults to OPENAI_BASE_URL environment variable)",
    )
    llm_group.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="LLM sampling temperature for offspring generation (default: 0.7; Section 4.1 & 4.3.3)",
    )
    llm_group.add_argument(
        "--direct-temperature",
        type=float,
        default=0.7,
        help="LLM sampling temperature during DiRect reflection (default: 0.7)",
    )
    llm_group.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="max output tokens per LLM call (default: 1024; auto-scaled to >=4096 for 10x10+ grids)",
    )
    llm_group.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="nucleus sampling top_p parameter (default: 0.8)",
    )
    llm_group.add_argument(
        "--presence-penalty",
        type=float,
        default=1.1,
        help="presence penalty parameter (default: 1.1)",
    )
    llm_group.add_argument(
        "--max-llm-attempts",
        type=int,
        default=200,
        help="upper limit L of LLM offspring calls per generation before EA fallback (default: 200; Table 3)",
    )
    llm_group.add_argument(
        "--direct-prob",
        type=float,
        default=0.4,
        help="probability p of similarity check in DiRect (default: 0.4; Table 3)",
    )
    llm_group.add_argument(
        "--no-direct",
        action="store_true",
        default=False,
        help="disable DiRect diversity reflection (sets direct_prob=0.0; Section 4.3.1 ablation)",
    )
    llm_group.add_argument(
        "--direct-mode",
        choices=["llm", "random"],
        default="llm",
        help="reflection operator when similarity check fails: 'llm' (DiRect) or 'random' (Appendix E ablation)",
    )
    llm_group.add_argument(
        "--similarity-threshold",
        type=int,
        default=None,
        help="DiRect threshold s: max identical voxels allowed (default: 80%% of grid, i.e. 20 for 5x5, 80 for 10x10)",
    )
    llm_group.add_argument(
        "--max-voxel-edits",
        type=int,
        default=3,
        help="max voxels DiRect is instructed to edit during reflection (default: 3; Appendix A.3)",
    )
    llm_group.add_argument(
        "--target-factor",
        type=float,
        default=1.2,
        help="target fitness multiplier for just-ask query (default: 1.2; Section 3.2 & Algorithm 1)",
    )
    llm_group.add_argument(
        "--max-empty-ratio",
        type=float,
        default=0.4,
        help="maximum recommended ratio of empty voxels in prompt (default: 0.4, i.e. 10 for 5x5, 40 for 10x10)",
    )
    llm_group.add_argument(
        "--custom-task-desc",
        type=str,
        default=None,
        help="custom natural-language task objective overriding the built-in registry",
    )

    # --- Prompt ablation & interpretability flags (Section 4.3.2, Appendix H & K) ---
    ablation_group = parser.add_argument_group("Prompt Ablations & Interpretability")
    ablation_group.add_argument(
        "--no-task-metadata",
        action="store_true",
        default=False,
        help="remove both simulation and task objective descriptions (Section 4.3.2 Figure 5a)",
    )
    ablation_group.add_argument(
        "--no-env-desc",
        action="store_true",
        default=False,
        help="remove simulation engine description from prompt (Appendix K ablation a)",
    )
    ablation_group.add_argument(
        "--no-task-desc",
        action="store_true",
        default=False,
        help="remove task objective description from prompt (Appendix K ablation b)",
    )
    ablation_group.add_argument(
        "--no-just-ask",
        action="store_true",
        default=False,
        help="remove target fitness score from prompt (Appendix K ablation c)",
    )
    ablation_group.add_argument(
        "--no-ordering",
        action="store_true",
        default=False,
        help="remove ascending fitness sorting of elite examples (Appendix K ablation d)",
    )
    ablation_group.add_argument(
        "--explain",
        action="store_true",
        default=False,
        help="prompt LLM to explicitly explain design principles before <solution> (Appendix H)",
    )

    # --- PPO inner-loop policy optimization arguments (Table 3) ---
    ppo_group = parser.add_argument_group("PPO Inner-Loop Policy Optimization")
    ppo_group.add_argument(
        "--algo", default="ppo", choices=["a2c", "ppo", "acktr"], help="RL algorithm (default: ppo)"
    )
    ppo_group.add_argument(
        "--gail", action="store_true", default=False, help="enable GAIL imitation learning"
    )
    ppo_group.add_argument(
        "--gail-experts-dir",
        default="./gail_experts",
        help="directory containing expert demonstrations for GAIL",
    )
    ppo_group.add_argument(
        "--gail-batch-size", type=int, default=128, help="GAIL batch size (default: 128)"
    )
    ppo_group.add_argument(
        "--gail-epoch", type=int, default=5, help="GAIL epochs (default: 5)"
    )
    ppo_group.add_argument(
        "--lr", type=float, default=2.5e-4, help="PPO learning rate (default: 2.5e-4; Table 3)"
    )
    ppo_group.add_argument(
        "--eps", type=float, default=1e-5, help="optimizer epsilon (default: 1e-5)"
    )
    ppo_group.add_argument(
        "--alpha", type=float, default=0.99, help="RMSprop alpha (default: 0.99)"
    )
    ppo_group.add_argument(
        "--gamma", type=float, default=0.99, help="reward discount factor (default: 0.99)"
    )
    ppo_group.add_argument(
        "--use-gae",
        action="store_true",
        default=True,
        help="use Generalized Advantage Estimation (default: True)",
    )
    ppo_group.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda parameter (default: 0.95; Table 3)",
    )
    ppo_group.add_argument(
        "--entropy-coef",
        type=float,
        default=0.01,
        help="entropy bonus coefficient (default: 0.01)",
    )
    ppo_group.add_argument(
        "--value-loss-coef",
        type=float,
        default=0.5,
        help="value loss coefficient (default: 0.5)",
    )
    ppo_group.add_argument(
        "--max-grad-norm",
        type=float,
        default=0.5,
        help="max gradient norm for clipping (default: 0.5)",
    )
    ppo_group.add_argument(
        "--seed", type=int, default=0, help="global random seed for evolution and PPO (default: 0)"
    )
    ppo_group.add_argument(
        "--cuda-deterministic",
        action="store_true",
        default=False,
        help="enable deterministic cuDNN flags when using CUDA",
    )
    ppo_group.add_argument(
        "--num-processes",
        type=int,
        default=4,
        help="parallel environment sampling processes per robot (default: 4; Table 3)",
    )
    ppo_group.add_argument(
        "--num-steps",
        type=int,
        default=128,
        help="rollout time steps per process per PPO iteration (default: 128; Table 3)",
    )
    ppo_group.add_argument(
        "--ppo-epoch",
        type=int,
        default=4,
        help="PPO optimization epochs per iteration (default: 4; Table 3)",
    )
    ppo_group.add_argument(
        "--num-mini-batch",
        type=int,
        default=4,
        help="number of PPO mini-batches per epoch (default: 4; Table 3)",
    )
    ppo_group.add_argument(
        "--clip-param",
        type=float,
        default=0.1,
        help="PPO surrogate clip epsilon (default: 0.1; Table 3)",
    )
    ppo_group.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="print training status every n updates (default: 100)",
    )
    ppo_group.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="checkpoint interval (default: 100)",
    )
    ppo_group.add_argument(
        "--num-evals",
        type=int,
        default=1,
        help="deterministic evaluation episodes per check (default: 1)",
    )
    ppo_group.add_argument(
        "--eval-interval",
        type=int,
        default=50,
        help="evaluate policy every n updates (default: 50)",
    )
    ppo_group.add_argument(
        "--num-env-steps",
        type=int,
        default=10000000,
        help="upper bound on environment steps (default: 10000000; terminated by --train-iters)",
    )
    ppo_group.add_argument(
        "--log-dir",
        default="logs",
        help="relative subdirectory for per-robot monitor logs (default: logs)",
    )
    ppo_group.add_argument(
        "--save-dir",
        default="./trained_models/",
        help="fallback directory for standalone single-robot policy saves",
    )
    ppo_group.add_argument(
        "--cuda",
        action="store_true",
        default=False,
        help="enable CUDA acceleration for PPO policy training (default: CPU)",
    )
    ppo_group.add_argument(
        "--no-cuda",
        action="store_true",
        default=True,
        help="run PPO on CPU (default: True)",
    )
    ppo_group.add_argument(
        "--use-proper-time-limits",
        action="store_true",
        default=False,
        help="account for time-limit truncations in return computation",
    )
    ppo_group.add_argument(
        "--recurrent-policy",
        action="store_true",
        default=False,
        help="use recurrent GRU policy base instead of MLP",
    )
    ppo_group.add_argument(
        "--use-linear-lr-decay",
        action="store_true",
        default=True,
        help="decay learning rate linearly over updates (default: True)",
    )
    return parser


def get_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cuda:
        args.no_cuda = False
    args.cuda = (not args.no_cuda) and torch.cuda.is_available()

    if args.no_direct:
        args.direct_prob = 0.0

    if not (0.0 <= args.direct_prob <= 1.0):
        parser.error("--direct-prob must lie in [0.0, 1.0], got {}".format(args.direct_prob))

    if args.recurrent_policy and args.algo not in ("a2c", "ppo"):
        parser.error("Recurrent policy is only supported for a2c and ppo.")

    return args
