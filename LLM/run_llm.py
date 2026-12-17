"""
Core LASeR evolutionary search engine with Diversity Reflection (DiRect).

Implements Algorithm 1 (Appendix P) of:
  "LASeR: Towards Diversified and Generalizable Robot Design with Large Language Models"
  Junru Song, Yang Yang, Huan Xiao, Wei Peng, Wen Yao, Feifei Wang (ICLR 2025).
"""

import json
import math
import os
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_CURR_DIR, ".."))
for _p in (
    os.path.abspath(os.path.join(_ROOT_DIR, "..", "externals", "pytorch_a2c_ppo_acktr_gail")),
    os.path.join(_ROOT_DIR, "externals", "pytorch_a2c_ppo_acktr_gail"),
    _ROOT_DIR,
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from evogym import hashable, sample_robot
from evogym.utils import get_full_connectivity

from LLM.client import LLMClient
from LLM.parser_llm import MorphologyParseError, is_valid_morphology, parse_morphology
from LLM.prompts import (
    build_direct_reflection_prompts,
    build_offspring_user_prompt,
    build_system_prompt,
)
from LLM.vec2morph import (
    default_similarity_threshold,
    edit_distance,
    max_identical_voxels,
)
from ppo.run import run_ppo
import utils.mp_group as mp
from utils.algo_utils import (
    Structure,
    TerminationCondition,
    get_percent_survival_evals,
    mutate,
)


def _load_morphology_file(path: str) -> np.ndarray:
    """Load a 2D morphology matrix from either `.npy` or `.npz`."""
    if path.endswith(".npy"):
        arr = np.load(path)
        return np.asarray(arr, dtype=np.int64)
    data = np.load(path)
    first_key = list(data.keys())[0]
    return np.asarray(data[first_key], dtype=np.int64)


def _load_zero_shot_initializers(
    init_dir: str,
    structure_shape: Tuple[int, int],
    max_count: int,
) -> List[np.ndarray]:
    """
    Load validated, distinct zero-shot robot designs from `init_dir`
    for knowledge-transfer initialization (Section 3.4 & Section 4.2.2).
    """
    if not os.path.isdir(init_dir):
        raise FileNotFoundError(
            "Zero-shot initialization directory does not exist: {}".format(init_dir)
        )

    files = sorted(
        f for f in os.listdir(init_dir) if f.endswith(".npy") or f.endswith(".npz")
    )
    loaded: List[np.ndarray] = []
    seen = set()

    for fname in files:
        if len(loaded) >= max_count:
            break
        fpath = os.path.join(init_dir, fname)
        try:
            body = _load_morphology_file(fpath)
        except Exception as exc:
            print("Warning: skipping unreadable initializer {}: {}".format(fpath, exc))
            continue

        if not is_valid_morphology(body, expected_shape=structure_shape):
            print(
                "Warning: skipping invalid initializer {} (violates shape/connectivity/actuator constraints).".format(
                    fpath
                )
            )
            continue

        h_key = hashable(body)
        if h_key in seen:
            continue
        seen.add(h_key)
        loaded.append(body)

    if not loaded:
        raise ValueError(
            "No valid morphologies matching shape {} found in {}".format(
                structure_shape, init_dir
            )
        )
    return loaded


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _reconstruct_state_for_resume(
    exp_dir: str,
    start_gen: int,
    structure_shape: Tuple[int, int],
) -> Tuple[List[Structure], Dict[str, bool], List[np.ndarray], List[float], bool]:
    """
    Accurately reconstruct evaluated archive, hash table, and generation `start_gen`
    population from saved disk artifacts (`output.txt` and `structure/*.npz`).

    Returns:
      `(structures, population_hashes, evaluated_bodies, evaluated_fitnesses, start_gen_already_evaluated)`
    """
    population_hashes: Dict[str, bool] = {}
    hash_to_fitness: Dict[str, float] = {}
    evaluated_bodies: List[np.ndarray] = []
    evaluated_fitnesses: List[float] = []
    structures: List[Structure] = []
    start_gen_evaluated = False

    for g in range(start_gen + 1):
        gen_dir = os.path.join(exp_dir, "generation_{}".format(g))
        struct_dir = os.path.join(gen_dir, "structure")
        output_file = os.path.join(gen_dir, "output.txt")

        if not os.path.isdir(struct_dir):
            raise FileNotFoundError(
                "Cannot resume at generation {}: missing directory {}".format(g, struct_dir)
            )

        if os.path.isfile(output_file):
            with open(output_file, "r", encoding="utf-8") as fin:
                lines = [ln.strip() for ln in fin if ln.strip()]

            gen_structures: List[Structure] = []
            for ln in lines:
                parts = ln.split()
                label_str = parts[0]
                fitness_val = float(parts[1])
                prev_label = parts[2] if len(parts) > 2 else "999"

                npz_path = os.path.join(struct_dir, "{}.npz".format(label_str))
                np_data = np.load(npz_path)
                items = [np_data[k] for k in np_data.files]
                body = np.asarray(items[0], dtype=np.int64)
                conn = items[1] if len(items) > 1 else get_full_connectivity(body)

                if tuple(body.shape) != tuple(structure_shape):
                    raise ValueError(
                        "Structure {} has shape {}, expected {}".format(
                            npz_path, body.shape, structure_shape
                        )
                    )

                h_key = hashable(body)
                if h_key not in population_hashes:
                    population_hashes[h_key] = True
                    evaluated_bodies.append(body)
                    evaluated_fitnesses.append(fitness_val)
                hash_to_fitness[h_key] = fitness_val

                if g == start_gen:
                    label_val: Any = int(label_str) if label_str.isdigit() else label_str
                    st = Structure(body, conn, label_val, 0)
                    st.set_reward(fitness_val)
                    st.prev_gen_label = (
                        int(prev_label) if str(prev_label).isdigit() else prev_label
                    )
                    st.is_survivor = True
                    gen_structures.append(st)

            if g == start_gen:
                structures = gen_structures
                start_gen_evaluated = True
        else:
            if g != start_gen:
                raise FileNotFoundError(
                    "Missing ranking file {} required to resume generation {}".format(
                        output_file, start_gen
                    )
                )
            # Generation `start_gen` was interrupted before `output.txt` was written
            npz_files = sorted(
                f for f in os.listdir(struct_dir) if f.endswith(".npz")
            )
            for fname in npz_files:
                label_str = fname[:-4]
                npz_path = os.path.join(struct_dir, fname)
                np_data = np.load(npz_path)
                items = [np_data[k] for k in np_data.files]
                body = np.asarray(items[0], dtype=np.int64)
                conn = items[1] if len(items) > 1 else get_full_connectivity(body)

                h_key = hashable(body)
                label_val = int(label_str) if label_str.isdigit() else label_str
                st = Structure(body, conn, label_val, 0)

                if h_key in hash_to_fitness:
                    # Already evaluated in an earlier generation (survivor)
                    st.set_reward(hash_to_fitness[h_key])
                    st.is_survivor = True
                else:
                    population_hashes[h_key] = True
                structures.append(st)
            start_gen_evaluated = False

    return (
        structures,
        population_hashes,
        evaluated_bodies,
        evaluated_fitnesses,
        start_gen_evaluated,
    )


def run(
    args: Any,
    experiment_name: str,
    structure_shape: Tuple[int, int] = (5, 5),
    pop_size: int = 25,
    max_evaluations: int = 1000,
    train_iters: int = 1000,
    num_cores: int = 25,
    env_name: str = "Carrier-v0",
) -> Dict[str, Any]:
    """
    Execute a complete LASeR evolutionary design run on `env_name`.

    Returns a summary dictionary containing the best discovered design, best fitness,
    and total number of evaluated designs.
    """
    structure_shape = (int(structure_shape[0]), int(structure_shape[1]))
    pop_size = int(pop_size)
    max_evaluations = int(max_evaluations)
    train_iters = int(train_iters)
    num_cores = int(num_cores)

    if pop_size < 2:
        raise ValueError("pop_size must be at least 2, got {}".format(pop_size))
    if max_evaluations < 1:
        raise ValueError("max_evaluations must be >= 1, got {}".format(max_evaluations))

    # Extract LASeR & ablation configuration from `args` (with paper-faithful defaults)
    save_root = getattr(args, "save_root", None) or _ROOT_DIR
    warm_start_gens = max(0, int(getattr(args, "warm_start_gens", 5)))
    model_name = str(getattr(args, "model", "gpt-4o-mini"))
    api_key = getattr(args, "api_key", None)
    base_url = getattr(args, "base_url", None)
    temperature = float(getattr(args, "temperature", 0.7))
    direct_temperature = float(getattr(args, "direct_temperature", 0.7))
    base_max_tokens = int(getattr(args, "max_tokens", 1024))
    grid_cells = structure_shape[0] * structure_shape[1]
    max_tokens = max(base_max_tokens, 4096) if grid_cells >= 100 else base_max_tokens
    top_p = getattr(args, "top_p", 0.8)
    presence_penalty = getattr(args, "presence_penalty", 1.1)
    max_llm_attempts = int(getattr(args, "max_llm_attempts", 200))

    no_direct = bool(getattr(args, "no_direct", False))
    direct_prob = 0.0 if no_direct else float(getattr(args, "direct_prob", 0.4))
    direct_mode = str(getattr(args, "direct_mode", "llm"))
    sim_thresh_arg = getattr(args, "similarity_threshold", None)
    similarity_threshold = (
        int(sim_thresh_arg)
        if sim_thresh_arg is not None
        else default_similarity_threshold(structure_shape)
    )
    max_voxel_edits = int(getattr(args, "max_voxel_edits", 3))
    target_factor = float(getattr(args, "target_factor", 1.2))
    max_empty_ratio = float(getattr(args, "max_empty_ratio", 0.4))
    custom_task_desc = getattr(args, "custom_task_desc", None)

    no_task_metadata = bool(getattr(args, "no_task_metadata", False))
    include_env_desc = (not no_task_metadata) and (not bool(getattr(args, "no_env_desc", False)))
    include_task_desc = (not no_task_metadata) and (not bool(getattr(args, "no_task_desc", False)))
    include_just_ask = not bool(getattr(args, "no_just_ask", False))
    sort_ascending = not bool(getattr(args, "no_ordering", False))
    explain = bool(getattr(args, "explain", False))

    overwrite = bool(getattr(args, "overwrite", False))
    resume_gen = getattr(args, "resume_gen", None)
    init_dir = getattr(args, "init_dir", None)
    seed = int(getattr(args, "seed", 0))

    rng = np.random.RandomState(seed)

    llm_client = LLMClient(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
    )

    home_path = os.path.join(save_root, "saved_data", experiment_name)
    start_gen = 0
    is_continuing = False

    tc = TerminationCondition(train_iters)

    if os.path.exists(home_path):
        if resume_gen is not None:
            start_gen = int(resume_gen)
            is_continuing = True
        elif overwrite:
            shutil.rmtree(home_path)
            os.makedirs(home_path, exist_ok=True)
        elif sys.stdin is not None and sys.stdin.isatty():
            print("THIS EXPERIMENT ({}) ALREADY EXISTS".format(experiment_name))
            print("Override? (y/n/c): ", end="", flush=True)
            ans = input().strip().lower()
            if ans == "y":
                shutil.rmtree(home_path)
                os.makedirs(home_path, exist_ok=True)
            elif ans == "c":
                print("Enter gen to start training on (0-indexed): ", end="", flush=True)
                start_gen = int(input().strip())
                is_continuing = True
            else:
                return {}
        else:
            raise FileExistsError(
                "Experiment directory {} already exists. Pass --overwrite or --resume-gen <g>.".format(
                    home_path
                )
            )
    else:
        if resume_gen is not None:
            raise FileNotFoundError(
                "Cannot resume non-existent experiment directory: {}".format(home_path)
            )
        os.makedirs(home_path, exist_ok=True)

    history_path = os.path.join(home_path, "history.jsonl")

    # Store or reload experiment metadata
    meta_txt_path = os.path.join(home_path, "metadata.txt")
    meta_json_path = os.path.join(home_path, "metadata.json")
    if not is_continuing:
        with open(meta_txt_path, "w", encoding="utf-8") as f:
            f.write("POP_SIZE: {}\n".format(pop_size))
            f.write("STRUCTURE_SHAPE: {} {}\n".format(structure_shape[0], structure_shape[1]))
            f.write("MAX_EVALUATIONS: {}\n".format(max_evaluations))
            f.write("TRAIN_ITERS: {}\n".format(train_iters))

        meta_record = {
            "experiment_name": experiment_name,
            "env_name": env_name,
            "seed": seed,
            "pop_size": pop_size,
            "structure_shape": list(structure_shape),
            "max_evaluations": max_evaluations,
            "train_iters": train_iters,
            "num_cores": num_cores,
            "warm_start_gens": warm_start_gens,
            "model": model_name,
            "temperature": temperature,
            "direct_temperature": direct_temperature,
            "max_llm_attempts": max_llm_attempts,
            "direct_prob": direct_prob,
            "direct_mode": direct_mode,
            "similarity_threshold": similarity_threshold,
            "max_voxel_edits": max_voxel_edits,
            "target_factor": target_factor,
            "max_empty_ratio": max_empty_ratio,
            "include_env_desc": include_env_desc,
            "include_task_desc": include_task_desc,
            "include_just_ask": include_just_ask,
            "sort_ascending": sort_ascending,
            "explain": explain,
            "init_dir": init_dir,
        }
        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump(meta_record, f, indent=2)
    else:
        with open(meta_txt_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if len(lines) >= 4:
            pop_size = int(lines[0].split()[1])
            structure_shape = (int(lines[1].split()[1]), int(lines[1].split()[2]))
            max_evaluations = int(lines[2].split()[1])
            train_iters = int(lines[3].split()[1])
            tc.change_target(train_iters)
        print(
            "Resuming experiment at generation {} with pop_size={}, shape={}, "
            "max_evaluations={}, train_iters={}.".format(
                start_gen, pop_size, structure_shape, max_evaluations, train_iters
            )
        )

    # Initialize or restore population and evaluated archive S
    structures: List[Structure] = []
    population_structure_hashes: Dict[str, bool] = {}
    evaluated_bodies: List[np.ndarray] = []
    evaluated_fitnesses: List[float] = []
    structure_sources: Dict[str, str] = {}
    resume_gen_already_evaluated = False

    if not is_continuing:
        init_count = min(pop_size, max_evaluations)
        loaded_zs: List[np.ndarray] = []
        if init_dir:
            loaded_zs = _load_zero_shot_initializers(
                init_dir=init_dir,
                structure_shape=structure_shape,
                max_count=init_count,
            )
            print(
                "Initialized {}/{} population slots with zero-shot transfer designs from {}.".format(
                    len(loaded_zs), init_count, init_dir
                )
            )

        for idx, zs_body in enumerate(loaded_zs):
            conn = get_full_connectivity(zs_body)
            st = Structure(zs_body, conn, idx, 0)
            h_key = hashable(zs_body)
            structures.append(st)
            population_structure_hashes[h_key] = True
            structure_sources[h_key] = "zero_shot"

        for idx in range(len(loaded_zs), init_count):
            temp_structure = sample_robot(structure_shape)
            while hashable(temp_structure[0]) in population_structure_hashes:
                temp_structure = sample_robot(structure_shape)
            body = np.asarray(temp_structure[0], dtype=np.int64)
            conn = temp_structure[1]
            st = Structure(body, conn, idx, 0)
            h_key = hashable(body)
            structures.append(st)
            population_structure_hashes[h_key] = True
            structure_sources[h_key] = "random_init"

        num_evaluations = len(structures)
        generation = 0
    else:
        (
            structures,
            population_structure_hashes,
            evaluated_bodies,
            evaluated_fitnesses,
            resume_gen_already_evaluated,
        ) = _reconstruct_state_for_resume(home_path, start_gen, structure_shape)
        num_evaluations = len(population_structure_hashes)
        generation = start_gen

    system_prompt = build_system_prompt(structure_shape=structure_shape, explain=explain)
    reflection_prompt, synthesis_prompt = build_direct_reflection_prompts(
        max_voxel_edits=max_voxel_edits
    )

    while True:
        direct_trials = 0
        direct_successes = 0
        direct_edit_counts: List[int] = []

        percent_survival = get_percent_survival_evals(num_evaluations, max_evaluations)
        num_survivors = min(
            len(structures), max(2, math.ceil(pop_size * percent_survival))
        )

        gen_dir = os.path.join(home_path, "generation_{}".format(generation))
        save_path_structure = os.path.join(gen_dir, "structure")
        save_path_controller = os.path.join(gen_dir, "controller")
        save_path_before_modify = os.path.join(gen_dir, "before_modify")
        save_path_after_modify = os.path.join(gen_dir, "after_modify")

        os.makedirs(save_path_structure, exist_ok=True)
        os.makedirs(save_path_controller, exist_ok=True)

        # Save morphologies for this generation
        for st in structures:
            temp_path = os.path.join(save_path_structure, str(st.label))
            np.savez(temp_path, st.body, st.connections)

        # Inner-loop PPO controller training & fitness evaluation
        skip_eval_on_resume = is_continuing and generation == start_gen and resume_gen_already_evaluated
        if not skip_eval_on_resume:
            group = mp.Group()
            job_idx = 0
            for st in structures:
                if st.is_survivor:
                    dst_ctrl = os.path.join(
                        save_path_controller,
                        "robot_{}_controller.pt".format(st.label),
                    )
                    src_ctrl = os.path.join(
                        home_path,
                        "generation_{}".format(generation - 1),
                        "controller",
                        "robot_{}_controller.pt".format(st.prev_gen_label),
                    )
                    if not os.path.isfile(dst_ctrl) and os.path.isfile(src_ctrl):
                        shutil.copy2(src_ctrl, dst_ctrl)
                    elif not os.path.isfile(dst_ctrl):
                        print(
                            "Warning: previous controller not found at {}".format(src_ctrl)
                        )
                else:
                    ppo_args = (
                        job_idx,
                        args,
                        env_name,
                        st,
                        tc,
                        (save_path_controller, st.label),
                    )
                    group.add_job(run_ppo, ppo_args, callback=st.set_reward)
                    job_idx += 1

            group.run_jobs(num_cores)

            for st in structures:
                st.compute_fitness()
                if not st.is_survivor:
                    body_int = np.asarray(st.body, dtype=np.int64)
                    h_key = hashable(body_int)
                    evaluated_bodies.append(body_int)
                    evaluated_fitnesses.append(float(st.fitness))
                    _append_jsonl(
                        history_path,
                        {
                            "eval_index": len(evaluated_fitnesses),
                            "generation": generation,
                            "label": str(st.label),
                            "source": structure_sources.get(h_key, "unknown"),
                            "fitness": float(st.fitness),
                            "body": body_int.tolist(),
                        },
                    )

        # Rank current population in descending order of fitness
        structures = sorted(structures, key=lambda s: s.fitness, reverse=True)

        output_txt_path = os.path.join(gen_dir, "output.txt")
        with open(output_txt_path, "w", encoding="utf-8") as f:
            for st in structures:
                f.write(
                    "{}\t\t{}\t\t{}\n".format(st.label, st.fitness, st.prev_gen_label)
                )

        # Check evaluation budget termination
        if num_evaluations >= max_evaluations:
            best_idx = int(np.argmax(np.asarray(evaluated_fitnesses, dtype=np.float64)))
            best_fitness = float(evaluated_fitnesses[best_idx])
            best_body = evaluated_bodies[best_idx]
            summary = {
                "experiment_name": experiment_name,
                "env_name": env_name,
                "num_evaluations": len(evaluated_fitnesses),
                "final_generation": generation,
                "best_fitness": best_fitness,
                "best_body": best_body.tolist(),
            }
            with open(os.path.join(home_path, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(
                "Completed {} robot evaluations. Best fitness: {:.4f}".format(
                    num_evaluations, best_fitness
                )
            )
            return summary

        print(
            "FINISHED GENERATION {} - TOP {} SURVIVORS ({}%):\n{}".format(
                generation,
                num_survivors,
                round(percent_survival * 100),
                structures[:num_survivors],
            )
        )

        # Natural selection: retain elite survivors without retraining
        survivors = structures[:num_survivors]
        for i, surv in enumerate(survivors):
            surv.is_survivor = True
            surv.prev_gen_label = surv.label
            surv.label = i

        remaining_budget = max_evaluations - num_evaluations
        target_pop_size = min(pop_size, len(survivors) + remaining_budget)
        next_structures: List[Structure] = list(survivors)

        # Phase 1: Traditional EA warm start (default: first 5 generations, gens 0..4)
        if generation < warm_start_gens - 1:
            while len(next_structures) < target_pop_size and num_evaluations < max_evaluations:
                parent = random.choice(survivors)
                child, _ = mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
                if child is not None and hashable(child[0]) not in population_structure_hashes:
                    child_body = np.asarray(child[0], dtype=np.int64)
                    child_conn = child[1]
                    child_label = "{}-GA".format(len(next_structures))
                    st = Structure(child_body, child_conn, child_label, 0)
                    st.prev_gen_label = parent.prev_gen_label
                    h_key = hashable(child_body)
                    next_structures.append(st)
                    population_structure_hashes[h_key] = True
                    structure_sources[h_key] = "ga_warmstart"
                    num_evaluations += 1

        # Phase 2: LLM as Intelligent Search Operator + DiRect (Section 3.2 & 3.3)
        else:
            os.makedirs(save_path_before_modify, exist_ok=True)
            os.makedirs(save_path_after_modify, exist_ok=True)
            direct_log_path = os.path.join(gen_dir, "direct_log.jsonl")

            # Prepare elite design-fitness pairs from evaluated archive
            sorted_archive_indices = np.argsort(
                np.asarray(evaluated_fitnesses, dtype=np.float64)
            )
            elite_indices = sorted_archive_indices[-num_survivors:]
            elite_bodies = [evaluated_bodies[int(i)] for i in elite_indices]
            elite_scores = [float(evaluated_fitnesses[int(i)]) for i in elite_indices]
            current_max_fitness = float(np.max(evaluated_fitnesses))

            llm_attempts = 0
            llm_robots = 0

            while (
                len(next_structures) < target_pop_size
                and num_evaluations < max_evaluations
                and llm_attempts < max_llm_attempts
            ):
                user_prompt = build_offspring_user_prompt(
                    env_name=env_name,
                    elite_bodies=elite_bodies,
                    elite_fitnesses=elite_scores,
                    max_fitness=current_max_fitness,
                    structure_shape=structure_shape,
                    target_factor=target_factor,
                    max_empty_ratio=max_empty_ratio,
                    include_env_desc=include_env_desc,
                    include_task_desc=include_task_desc,
                    include_just_ask=include_just_ask,
                    sort_ascending=sort_ascending,
                    explain=explain,
                    custom_task_desc=custom_task_desc,
                    rng=rng,
                )

                llm_attempts += 1
                try:
                    content = llm_client.chat(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p,
                        presence_penalty=presence_penalty,
                    )
                except Exception as api_err:
                    if "Missing OpenAI API key" in str(api_err):
                        raise
                    print("LLM API call failed (attempt {}): {}".format(llm_attempts, api_err))
                    continue

                try:
                    robot = parse_morphology(content, expected_shape=structure_shape)
                except MorphologyParseError as parse_err:
                    print("Invalid LLM output format (attempt {}): {}".format(llm_attempts, parse_err))
                    continue

                h_key = hashable(robot)
                if h_key in population_structure_hashes:
                    print("Duplicate proposal skipped (attempt {}).".format(llm_attempts))
                    continue

                if not is_valid_morphology(robot, expected_shape=structure_shape):
                    print(
                        "Proposal violated connectivity/actuator constraints (attempt {}).".format(
                            llm_attempts
                        )
                    )
                    continue

                # Probabilistic Diversity Reflection (DiRect) check with probability `direct_prob`
                u = random.uniform(0.0, 1.0)
                if u >= direct_prob:
                    label = "{}-LLM".format(len(next_structures))
                    next_structures.append(
                        Structure(robot, get_full_connectivity(robot), label, 0)
                    )
                    population_structure_hashes[h_key] = True
                    structure_sources[h_key] = "llm"
                    num_evaluations += 1
                    llm_robots += 1
                else:
                    shared_voxels = max_identical_voxels(evaluated_bodies, robot)
                    if shared_voxels <= similarity_threshold:
                        label = "{}-LLM".format(len(next_structures))
                        next_structures.append(
                            Structure(robot, get_full_connectivity(robot), label, 0)
                        )
                        population_structure_hashes[h_key] = True
                        structure_sources[h_key] = "llm"
                        num_evaluations += 1
                        llm_robots += 1
                    else:
                        # Failed similarity check -> trigger DiRect (or random editing ablation)
                        direct_trials += 1
                        pre_edit_robot = robot.copy()
                        np.save(
                            os.path.join(
                                save_path_before_modify, "{}.npy".format(direct_trials)
                            ),
                            pre_edit_robot,
                        )

                        modified_robot: Optional[np.ndarray] = None
                        reflection_reasoning = ""

                        if direct_mode == "random":
                            # Appendix E ablation: replace DiRect with random voxel mutation (rate 0.1)
                            mutated, _ = mutate(
                                pre_edit_robot.copy(), mutation_rate=0.1, num_attempts=50
                            )
                            if mutated is not None:
                                modified_robot = np.asarray(mutated[0], dtype=np.int64)
                                reflection_reasoning = "random_voxel_mutation(rate=0.1)"
                        else:
                            try:
                                reflection_reasoning = llm_client.chat(
                                    messages=[
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": user_prompt},
                                        {"role": "assistant", "content": content},
                                        {"role": "user", "content": reflection_prompt},
                                    ],
                                    temperature=direct_temperature,
                                    max_tokens=max_tokens,
                                    top_p=top_p,
                                    presence_penalty=presence_penalty,
                                )
                                new_content = llm_client.chat(
                                    messages=[
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": user_prompt},
                                        {"role": "assistant", "content": content},
                                        {"role": "user", "content": reflection_prompt},
                                        {
                                            "role": "assistant",
                                            "content": reflection_reasoning,
                                        },
                                        {"role": "user", "content": synthesis_prompt},
                                    ],
                                    temperature=direct_temperature,
                                    max_tokens=max_tokens,
                                    top_p=top_p,
                                    presence_penalty=presence_penalty,
                                )
                                modified_robot = parse_morphology(
                                    new_content, expected_shape=structure_shape
                                )
                            except Exception as direct_err:
                                print(
                                    "DiRect reflection failed (trial {}): {}".format(
                                        direct_trials, direct_err
                                    )
                                )

                        accepted_after_direct = False
                        edited_voxels = 0
                        post_shared_voxels: Optional[int] = None

                        if modified_robot is not None:
                            np.save(
                                os.path.join(
                                    save_path_after_modify,
                                    "{}.npy".format(direct_trials),
                                ),
                                modified_robot,
                            )
                            edited_voxels = edit_distance(pre_edit_robot, modified_robot)
                            direct_edit_counts.append(edited_voxels)
                            post_shared_voxels = max_identical_voxels(
                                evaluated_bodies, modified_robot
                            )
                            mod_hash = hashable(modified_robot)

                            if (
                                mod_hash not in population_structure_hashes
                                and is_valid_morphology(
                                    modified_robot, expected_shape=structure_shape
                                )
                                and post_shared_voxels <= similarity_threshold
                            ):
                                accepted_after_direct = True
                                direct_successes += 1
                                label = "{}-LLM".format(len(next_structures))
                                next_structures.append(
                                    Structure(
                                        modified_robot,
                                        get_full_connectivity(modified_robot),
                                        label,
                                        0,
                                    )
                                )
                                population_structure_hashes[mod_hash] = True
                                structure_sources[mod_hash] = (
                                    "llm_direct"
                                    if direct_mode == "llm"
                                    else "llm_random_edit"
                                )
                                num_evaluations += 1
                                llm_robots += 1

                        _append_jsonl(
                            direct_log_path,
                            {
                                "trial": direct_trials,
                                "mode": direct_mode,
                                "pre_max_shared_voxels": shared_voxels,
                                "post_max_shared_voxels": post_shared_voxels,
                                "edited_voxels": edited_voxels,
                                "accepted": accepted_after_direct,
                                "before_body": pre_edit_robot.tolist(),
                                "after_body": (
                                    modified_robot.tolist()
                                    if modified_robot is not None
                                    else None
                                ),
                                "reasoning": reflection_reasoning,
                            },
                        )

            # Traditional EA fallback when LLM interaction budget L is exhausted
            ga_robots = 0
            while len(next_structures) < target_pop_size and num_evaluations < max_evaluations:
                parent = random.choice(survivors)
                child, _ = mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
                if child is not None and hashable(child[0]) not in population_structure_hashes:
                    child_body = np.asarray(child[0], dtype=np.int64)
                    child_conn = child[1]
                    child_label = "{}-GA".format(len(next_structures))
                    st = Structure(child_body, child_conn, child_label, 0)
                    st.prev_gen_label = parent.prev_gen_label
                    h_key = hashable(child_body)
                    next_structures.append(st)
                    population_structure_hashes[h_key] = True
                    structure_sources[h_key] = "ga_fallback"
                    num_evaluations += 1
                    ga_robots += 1

            attempts_txt_path = os.path.join(gen_dir, "attempts.txt")
            with open(attempts_txt_path, "w", encoding="utf-8") as f:
                f.write(
                    "{}\t\t{}\t\t{}\n{}\t\t{}\n".format(
                        llm_attempts,
                        llm_robots,
                        ga_robots,
                        direct_trials,
                        direct_successes,
                    )
                )

            stats_json_path = os.path.join(gen_dir, "stats.json")
            with open(stats_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "generation": generation,
                        "llm_attempts": llm_attempts,
                        "llm_robots": llm_robots,
                        "ga_fallback_robots": ga_robots,
                        "direct_trials": direct_trials,
                        "direct_successes": direct_successes,
                        "mean_direct_edited_voxels": (
                            float(np.mean(direct_edit_counts))
                            if direct_edit_counts
                            else None
                        ),
                    },
                    f,
                    indent=2,
                )

        structures = next_structures
        generation += 1
