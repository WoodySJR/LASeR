"""
Inter-Task Knowledge Transfer & Zero-Shot Robot Design Proposal Module
(Section 3.4, Section 4.2.2, Appendix A.4, and Appendix M of Song et al., ICLR 2025).

Given elite robot designs discovered in a source task (either a completed `saved_data/<exp>`
directory or a folder of `.npy`/`.npz` morphologies), prompts an LLM to reason about
task similarities/differences, identify transferable functional substructures, and
propose `K` zero-shot robot designs for a target task.

Optionally evaluates the zero-shot proposals against random designs and/or source elites
on the target task via PPO (`--evaluate`), and saves `.npy`/`.npz` proposals ready for
`python main.py --tasks <TargetTask> --init-dir <out_dir>`.

Example usage:
  python transfer.py \
      --source-task Walker-v0 \
      --source-exp saved_data/Walker-v0_LASeR_seed0 \
      --target-task BridgeWalker-v0 \
      --num-proposals 10 \
      --out-dir saved_transfer/walker_to_bridgewalker
"""

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from evogym import hashable, sample_robot
from evogym.utils import get_full_connectivity

from LLM.client import LLMClient
from LLM.parser_llm import is_valid_morphology, parse_multiple_morphologies
from LLM.prompts import build_inter_task_transfer_prompt
from ppo.arguments import get_args as get_ppo_args
from ppo.run import run_ppo
import utils.mp_group as mp
from utils.algo_utils import Structure, TerminationCondition


def extract_elites_from_experiment(
    exp_dir: str,
    top_k: int = 15,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> List[Tuple[np.ndarray, float]]:
    """
    Collect the top-`top_k` distinct robot designs and their highest achieved fitnesses
    across all generations of a saved LASeR/EvoGym experiment directory.
    """
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError("Source experiment directory not found: {}".format(exp_dir))

    best_by_hash: Dict[str, Tuple[np.ndarray, float]] = {}

    # Prefer `history.jsonl` if available, else scan `generation_*/output.txt`
    history_path = os.path.join(exp_dir, "history.jsonl")
    if os.path.isfile(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                body = np.asarray(rec["body"], dtype=np.int64)
                if expected_shape is not None and tuple(body.shape) != tuple(expected_shape):
                    continue
                fit = float(rec["fitness"])
                h_key = hashable(body)
                if h_key not in best_by_hash or fit > best_by_hash[h_key][1]:
                    best_by_hash[h_key] = (body, fit)

    if not best_by_hash:
        gen_dirs = []
        for entry in os.listdir(exp_dir):
            if entry.startswith("generation_"):
                suffix = entry.split("_", 1)[1]
                if suffix.isdigit():
                    gen_dirs.append((int(suffix), os.path.join(exp_dir, entry)))
        gen_dirs.sort(key=lambda x: x[0])

        for _, gdir in gen_dirs:
            out_txt = os.path.join(gdir, "output.txt")
            struct_dir = os.path.join(gdir, "structure")
            if not (os.path.isfile(out_txt) and os.path.isdir(struct_dir)):
                continue
            with open(out_txt, "r", encoding="utf-8") as f:
                for ln in f:
                    parts = ln.strip().split()
                    if len(parts) < 2:
                        continue
                    label, fit = parts[0], float(parts[1])
                    npz_path = os.path.join(struct_dir, "{}.npz".format(label))
                    if not os.path.isfile(npz_path):
                        continue
                    np_data = np.load(npz_path)
                    body = np.asarray(np_data[np_data.files[0]], dtype=np.int64)
                    if expected_shape is not None and tuple(body.shape) != tuple(expected_shape):
                        continue
                    h_key = hashable(body)
                    if h_key not in best_by_hash or fit > best_by_hash[h_key][1]:
                        best_by_hash[h_key] = (body, fit)

    if not best_by_hash:
        raise ValueError("No evaluated morphologies found in {}".format(exp_dir))

    ranked = sorted(best_by_hash.values(), key=lambda item: item[1], reverse=True)
    return ranked[:top_k]


def load_elites_from_directory(
    morph_dir: str,
    max_count: int = 15,
    expected_shape: Tuple[int, int] = (5, 5),
) -> List[np.ndarray]:
    """Load distinct valid `.npy`/`.npz` morphologies from a flat directory."""
    if not os.path.isdir(morph_dir):
        raise FileNotFoundError("Source morphology directory not found: {}".format(morph_dir))

    bodies: List[np.ndarray] = []
    seen = set()
    for fname in sorted(os.listdir(morph_dir)):
        if len(bodies) >= max_count:
            break
        if not (fname.endswith(".npy") or fname.endswith(".npz")):
            continue
        fpath = os.path.join(morph_dir, fname)
        if fname.endswith(".npy"):
            body = np.asarray(np.load(fpath), dtype=np.int64)
        else:
            data = np.load(fpath)
            body = np.asarray(data[data.files[0]], dtype=np.int64)
        if not is_valid_morphology(body, expected_shape=expected_shape):
            continue
        h_key = hashable(body)
        if h_key not in seen:
            seen.add(h_key)
            bodies.append(body)

    if not bodies:
        raise ValueError("No valid morphologies found in {}".format(morph_dir))
    return bodies


def generate_zero_shot_proposals(
    llm_client: LLMClient,
    source_task: str,
    target_task: str,
    source_elite_bodies: Sequence[np.ndarray],
    num_proposals: int = 10,
    structure_shape: Tuple[int, int] = (5, 5),
    include_metadata: bool = True,
    temperature: float = 0.7,
    max_rounds: int = 15,
    custom_source_desc: Optional[str] = None,
    custom_target_desc: Optional[str] = None,
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Query the LLM to analyze inter-task transferability and propose `num_proposals`
    distinct, valid VSR designs for `target_task` (Section 3.4 & Appendix A.4).
    """
    proposals: List[np.ndarray] = []
    reasoning_logs: List[str] = []
    seen_hashes = set()
    grid_cells = int(structure_shape[0]) * int(structure_shape[1])
    max_tokens = 4096 if (num_proposals > 5 or grid_cells >= 100) else 2048

    for round_idx in range(max_rounds):
        if len(proposals) >= num_proposals:
            break
        remaining = num_proposals - len(proposals)
        ask_count = num_proposals if round_idx == 0 else max(remaining, 3)

        prompt = build_inter_task_transfer_prompt(
            source_env_name=source_task,
            target_env_name=target_task,
            source_elite_bodies=source_elite_bodies,
            num_proposals=ask_count,
            structure_shape=structure_shape,
            include_metadata=include_metadata,
            custom_source_desc=custom_source_desc,
            custom_target_desc=custom_target_desc,
        )
        if proposals:
            existing_str = ", ".join(
                np.array2string(p, separator=",") for p in proposals
            )
            prompt += (
                "\n\nNote: You have already proposed the following designs, so make sure "
                "all newly proposed designs are distinct from them:\n{}".format(existing_str)
            )

        response_text = llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reasoning_logs.append(response_text)

        candidates = parse_multiple_morphologies(
            response_text, expected_shape=structure_shape
        )
        for cand in candidates:
            if len(proposals) >= num_proposals:
                break
            if not is_valid_morphology(cand, expected_shape=structure_shape):
                continue
            h_key = hashable(cand)
            if h_key in seen_hashes:
                continue
            seen_hashes.add(h_key)
            proposals.append(cand)

    return proposals, reasoning_logs


def evaluate_design_group(
    bodies: Sequence[np.ndarray],
    env_name: str,
    save_dir: str,
    train_iters: int = 1000,
    num_cores: int = 10,
    seed: int = 0,
) -> List[float]:
    """Train PPO controllers for a batch of morphologies and return their fitnesses."""
    os.makedirs(save_dir, exist_ok=True)
    ppo_args = get_ppo_args(["--seed", str(seed)])
    tc = TerminationCondition(train_iters)

    structures = [
        Structure(np.asarray(b, dtype=np.int64), get_full_connectivity(b), idx, 0)
        for idx, b in enumerate(bodies)
    ]
    group = mp.Group()
    for idx, st in enumerate(structures):
        group.add_job(
            run_ppo,
            (idx, ppo_args, env_name, st, tc, (save_dir, st.label)),
            callback=st.set_reward,
        )
    group.run_jobs(num_cores)
    return [float(st.compute_fitness()) for st in structures]


def build_transfer_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LASeR Inter-Task Knowledge Transfer & Zero-Shot Proposal Generator"
    )
    parser.add_argument(
        "--source-task",
        type=str,
        required=True,
        help="source EvoGym task name (e.g. Walker-v0)",
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--source-exp",
        type=str,
        help="path to a completed source experiment directory (e.g. saved_data/Walker-v0_...)",
    )
    src_group.add_argument(
        "--source-dir",
        type=str,
        help="path to a folder containing source elite .npy/.npz morphologies",
    )
    parser.add_argument(
        "--target-task",
        type=str,
        required=True,
        help="target EvoGym task name (e.g. BridgeWalker-v0, UpStepper-v0, Jumper-v0)",
    )
    parser.add_argument(
        "--num-source-elites",
        type=int,
        default=15,
        help="number of top source task elites to include in prompt (default: 15)",
    )
    parser.add_argument(
        "--num-proposals",
        type=int,
        default=10,
        help="number of distinct zero-shot robot designs to generate (default: 10; Section 4.2.2)",
    )
    parser.add_argument(
        "--structure-shape",
        type=int,
        nargs=2,
        default=[5, 5],
        metavar=("HEIGHT", "WIDTH"),
        help="voxel grid dimensions H W (default: 5 5)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        required=True,
        help="output directory to store zero-shot proposals and LLM transfer reasoning",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI-compatible chat model name (default: gpt-4o-mini)",
    )
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=15,
        help="maximum LLM query rounds to collect distinct valid proposals (default: 15)",
    )
    parser.add_argument(
        "--no-task-metadata",
        action="store_true",
        default=False,
        help="ablate task/environment metadata during transfer",
    )
    parser.add_argument("--custom-source-desc", type=str, default=None)
    parser.add_argument("--custom-target-desc", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)

    # Optional zero-shot benchmark evaluation (Figure 3b & Figure 20a)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=False,
        help="evaluate zero-shot proposals on target-task with PPO",
    )
    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        default=False,
        help="when --evaluate is set, also evaluate random sampling and direct source elites on target-task (Figure 3b)",
    )
    parser.add_argument("--train-iters", type=int, default=1000)
    parser.add_argument("--num-cores", type=int, default=10)
    return parser


def main() -> None:
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    args = build_transfer_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    shape = (int(args.structure_shape[0]), int(args.structure_shape[1]))
    os.makedirs(args.out_dir, exist_ok=True)

    if args.source_exp:
        elite_pairs = extract_elites_from_experiment(
            args.source_exp,
            top_k=args.num_source_elites,
            expected_shape=shape,
        )
        source_elites = [pair[0] for pair in elite_pairs]
    else:
        source_elites = load_elites_from_directory(
            args.source_dir,
            max_count=args.num_source_elites,
            expected_shape=shape,
        )

    client = LLMClient(
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )

    proposals, reasoning_logs = generate_zero_shot_proposals(
        llm_client=client,
        source_task=args.source_task,
        target_task=args.target_task,
        source_elite_bodies=source_elites,
        num_proposals=args.num_proposals,
        structure_shape=shape,
        include_metadata=not args.no_task_metadata,
        temperature=args.temperature,
        max_rounds=args.max_rounds,
        custom_source_desc=args.custom_source_desc,
        custom_target_desc=args.custom_target_desc,
    )

    for idx, body in enumerate(proposals):
        np.save(os.path.join(args.out_dir, "{}.npy".format(idx)), body)
        np.savez(
            os.path.join(args.out_dir, "{}.npz".format(idx)),
            body,
            get_full_connectivity(body),
        )

    reasoning_path = os.path.join(args.out_dir, "transfer_reasoning.txt")
    with open(reasoning_path, "w", encoding="utf-8") as f:
        for r_idx, text in enumerate(reasoning_logs):
            f.write("=== Round {} ===\n{}\n\n".format(r_idx + 1, text))

    meta: Dict[str, object] = {
        "source_task": args.source_task,
        "target_task": args.target_task,
        "num_source_elites": len(source_elites),
        "requested_proposals": args.num_proposals,
        "generated_proposals": len(proposals),
        "structure_shape": list(shape),
        "model": args.model,
        "temperature": args.temperature,
        "include_metadata": not args.no_task_metadata,
        "seed": args.seed,
    }

    if args.evaluate and proposals:
        eval_root = os.path.join(args.out_dir, "zero_shot_eval")
        llm_scores = evaluate_design_group(
            proposals,
            env_name=args.target_task,
            save_dir=os.path.join(eval_root, "llm_proposals"),
            train_iters=args.train_iters,
            num_cores=args.num_cores,
            seed=args.seed,
        )
        eval_summary: Dict[str, object] = {
            "llm_proposals_fitnesses": llm_scores,
            "llm_proposals_mean": float(np.mean(llm_scores)),
            "llm_proposals_std": float(np.std(llm_scores)),
        }

        if args.compare_baselines:
            rand_bodies: List[np.ndarray] = []
            rand_hashes = set()
            while len(rand_bodies) < len(proposals):
                rb, _ = sample_robot(shape)
                rb_int = np.asarray(rb, dtype=np.int64)
                hk = hashable(rb_int)
                if hk not in rand_hashes:
                    rand_hashes.add(hk)
                    rand_bodies.append(rb_int)
            rand_scores = evaluate_design_group(
                rand_bodies,
                env_name=args.target_task,
                save_dir=os.path.join(eval_root, "random_sampling"),
                train_iters=args.train_iters,
                num_cores=args.num_cores,
                seed=args.seed,
            )
            eval_summary["random_sampling_fitnesses"] = rand_scores
            eval_summary["random_sampling_mean"] = float(np.mean(rand_scores))
            eval_summary["random_sampling_std"] = float(np.std(rand_scores))

            src_eval_subset = source_elites[: len(proposals)]
            src_scores = evaluate_design_group(
                src_eval_subset,
                env_name=args.target_task,
                save_dir=os.path.join(eval_root, "source_elites"),
                train_iters=args.train_iters,
                num_cores=args.num_cores,
                seed=args.seed,
            )
            eval_summary["source_elites_fitnesses"] = src_scores
            eval_summary["source_elites_mean"] = float(np.mean(src_scores))
            eval_summary["source_elites_std"] = float(np.std(src_scores))

        meta["zero_shot_evaluation"] = eval_summary

    with open(os.path.join(args.out_dir, "transfer_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        "Generated {}/{} zero-shot designs for {} -> {} in {}".format(
            len(proposals),
            args.num_proposals,
            args.source_task,
            args.target_task,
            args.out_dir,
        )
    )


if __name__ == "__main__":
    main()
