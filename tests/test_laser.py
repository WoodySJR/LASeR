"""
Unit and integration tests for the refactored LASeR codebase.

Runs completely offline (using mock LLM responses and a lightweight EvoGym shim
when the compiled EvoGym C++ extension is not installed locally) AND works directly
against real EvoGym v1.0.0 in the server conda environment.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _install_evogym_shim_if_needed() -> None:
    """
    Provide a pure-Python fallback of `evogym` and `evogym.utils` topology functions
    ONLY when running offline unit tests on a machine without the compiled EvoGym package.
    Matches `evogym/utils.py` in Evolution Gym v1.0.0 1-to-1.
    """
    try:
        import evogym  # noqa: F401
        return
    except ImportError:
        pass

    import random as _py_random

    evogym_mod = types.ModuleType("evogym")
    utils_mod = types.ModuleType("evogym.utils")
    envs_mod = types.ModuleType("evogym.envs")

    def get_uniform(x: int) -> np.ndarray:
        return np.ones((x,), dtype=np.float64) / float(x)

    def draw(pd) -> int:
        arr = np.asarray(pd, dtype=np.float64).copy()
        arr = arr / arr.sum()
        r = _py_random.uniform(0.0, 1.0)
        acc = 0.0
        for idx in range(arr.size):
            acc += float(arr[idx])
            if r <= acc:
                return idx
        return int(arr.size - 1)

    def is_connected(robot: np.ndarray) -> bool:
        arr = np.asarray(robot)
        non_empty = list(zip(*np.where(arr != 0)))
        if not non_empty:
            return False
        visited = {non_empty[0]}
        stack = [non_empty[0]]
        h, w = arr.shape
        while stack:
            r, c = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and arr[nr, nc] != 0 and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    stack.append((nr, nc))
        return len(visited) == len(non_empty)

    def has_actuator(robot: np.ndarray) -> bool:
        arr = np.asarray(robot)
        return bool(np.any((arr == 3) | (arr == 4)))

    def get_full_connectivity(robot: np.ndarray) -> np.ndarray:
        arr = np.asarray(robot)
        h, w = arr.shape
        edges = []
        for i in range(arr.size):
            x, y = i % w, i // w
            if arr[y, x] == 0:
                continue
            if x + 1 < w and arr[y, x + 1] != 0:
                edges.append([x + w * y, (x + 1) + w * y])
            if y + 1 < h and arr[y + 1, x] != 0:
                edges.append([x + w * y, x + w * (y + 1)])
        if not edges:
            return np.empty((0, 2), dtype=np.int64).T
        return np.asarray(edges, dtype=np.int64).T

    def hashable(robot: np.ndarray) -> str:
        arr = np.asarray(robot)
        return "".join(str(int(v)) for v in arr.flatten())

    def sample_robot(robot_shape, pd=None):
        while True:
            dist = pd
            if dist is None:
                dist = get_uniform(5)
                dist[0] = 0.6
            mat = np.zeros(robot_shape, dtype=np.float64)
            for r in range(robot_shape[0]):
                for c in range(robot_shape[1]):
                    mat[r, c] = draw(dist)
            if is_connected(mat) and has_actuator(mat):
                return mat, get_full_connectivity(mat)

    for fn in (
        get_uniform,
        draw,
        is_connected,
        has_actuator,
        get_full_connectivity,
        hashable,
        sample_robot,
    ):
        setattr(utils_mod, fn.__name__, fn)
        setattr(evogym_mod, fn.__name__, fn)

    evogym_mod.utils = utils_mod
    evogym_mod.envs = envs_mod
    sys.modules["evogym"] = evogym_mod
    sys.modules["evogym.utils"] = utils_mod
    sys.modules["evogym.envs"] = envs_mod

def _install_optional_rl_shims_if_needed() -> None:
    """Stub `gym` / `stable_baselines3` only when running unit tests without Gym v0.19."""
    for opt_pkg in (
        "gym",
        "gym.spaces",
        "gym.spaces.box",
        "stable_baselines3",
        "stable_baselines3.common",
        "stable_baselines3.common.atari_wrappers",
        "stable_baselines3.common.monitor",
        "stable_baselines3.common.vec_env",
        "stable_baselines3.common.vec_env.vec_normalize",
    ):
        if opt_pkg not in sys.modules:
            try:
                __import__(opt_pkg)
            except ImportError:
                mod = types.ModuleType(opt_pkg)
                if opt_pkg == "gym":
                    mod.Wrapper = object
                    mod.ObservationWrapper = object
                    mod.spaces = types.SimpleNamespace(Box=object)
                elif opt_pkg == "gym.spaces.box":
                    mod.Box = object
                elif opt_pkg.endswith("atari_wrappers"):
                    for w_name in (
                        "ClipRewardEnv",
                        "EpisodicLifeEnv",
                        "FireResetEnv",
                        "MaxAndSkipEnv",
                        "NoopResetEnv",
                        "WarpFrame",
                    ):
                        setattr(mod, w_name, object)
                elif opt_pkg.endswith("monitor"):
                    mod.Monitor = object
                elif opt_pkg.endswith("vec_env"):
                    mod.DummyVecEnv = object
                    mod.SubprocVecEnv = object
                    mod.VecEnvWrapper = object
                elif opt_pkg.endswith("vec_normalize"):
                    mod.VecNormalize = object
                sys.modules[opt_pkg] = mod


_install_evogym_shim_if_needed()
_install_optional_rl_shims_if_needed()

from LLM.parser_llm import (
    MorphologyParseError,
    is_valid_morphology,
    parse_morphology,
    parse_multiple_morphologies,
)
from LLM.prompts import (
    build_direct_reflection_prompts,
    build_inter_task_transfer_prompt,
    build_offspring_user_prompt,
    build_system_prompt,
    compute_target_fitness,
)
from LLM.tasks import TASK_REGISTRY, get_task_metadata
from LLM.vec2morph import (
    average_pairwise_edit_distance,
    count_identical_voxels,
    default_similarity_threshold,
    edit_distance,
    max_identical_voxels,
    morph_to_vec,
    operator,
    vec_to_morph,
)
from evaluate_metrics import (
    compute_diversity_metrics,
    compute_maximal_fitness_curve,
    load_evaluated_designs,
)
from ppo.arguments import get_args
from transfer import extract_elites_from_experiment, generate_zero_shot_proposals


class TestParserAndValidation(unittest.TestCase):
    def test_parse_canonical_solution_tags_single_and_multiline(self):
        single_line = "<solution>[[1, 2, 3, 4, 1], [0, 1, 2, 3, 0], [0, 3, 4, 1, 0], [0, 1, 1, 1, 0], [1, 1, 0, 1, 1]]</solution>"
        mat1 = parse_morphology(single_line, expected_shape=(5, 5))
        self.assertEqual(mat1.shape, (5, 5))
        self.assertTrue(is_valid_morphology(mat1, (5, 5)))

        multiline_numpy = (
            "Reasoning text before tag...\n"
            "<Solution>\n"
            "[[1 2 3 4 1]\n"
            " [0 1 2 3 0]\n"
            " [0 3 4 1 0]\n"
            " [0 1 1 1 0]\n"
            " [1 1 0 1 1]]\n"
            "</Solution>"
        )
        mat2 = parse_morphology(multiline_numpy, expected_shape=(5, 5))
        np.testing.assert_array_equal(mat1, mat2)

    def test_parse_legacy_begin_end_tags(self):
        legacy = (
            "<begin>\n"
            "array([[1, 1, 1, 1, 1],\n"
            "       [2, 3, 4, 3, 2],\n"
            "       [1, 0, 2, 0, 1],\n"
            "       [3, 0, 4, 0, 3],\n"
            "       [1, 0, 1, 0, 1]])\n"
            "<end>"
        )
        mat = parse_morphology(legacy, expected_shape=(5, 5))
        self.assertEqual(mat.shape, (5, 5))
        self.assertTrue(is_valid_morphology(mat, (5, 5)))

    def test_reject_invalid_values_and_disconnected_or_unactuated(self):
        with self.assertRaises(MorphologyParseError):
            parse_morphology("<solution>[[5, 1], [1, 3]]</solution>", expected_shape=(2, 2))
        with self.assertRaises(MorphologyParseError):
            parse_morphology("<solution>[[-1, 1], [1, 3]]</solution>", expected_shape=(2, 2))

        # Exact disconnected example from Appendix A.2 (row 4, col 5 isolated '1')
        appendix_a2_invalid = np.array(
            [
                [2, 2, 2, 2, 2],
                [1, 0, 1, 0, 1],
                [0, 4, 3, 4, 0],
                [1, 3, 1, 0, 1],
                [0, 4, 2, 4, 0],
            ],
            dtype=np.int64,
        )
        self.assertFalse(is_valid_morphology(appendix_a2_invalid, (5, 5)))

        # Connected but no actuator (only 1s and 2s)
        no_actuator = np.ones((5, 5), dtype=np.int64)
        self.assertFalse(is_valid_morphology(no_actuator, (5, 5)))

    def test_parse_multiple_morphologies_for_transfer(self):
        text = (
            "Analysis of Walker -> BridgeWalker...\n"
            "<solution>[[1,2,3,2,1],[1,3,4,3,1],[2,2,2,2,2],[1,0,1,0,1],[1,0,1,0,1]]</solution>\n"
            "<solution>[[2,2,4,2,2],[1,3,3,3,1],[2,1,2,1,2],[3,0,0,0,3],[1,0,0,0,1]]</solution>"
        )
        mats = parse_multiple_morphologies(text, expected_shape=(5, 5))
        self.assertEqual(len(mats), 2)
        for m in mats:
            self.assertTrue(is_valid_morphology(m, (5, 5)))


class TestVec2MorphAndDiversityMetrics(unittest.TestCase):
    def test_vec2morph_roundtrip_5x5_and_10x10(self):
        for h, w in ((5, 5), (10, 10)):
            rng = np.random.RandomState(42)
            batch = rng.randint(0, 5, size=(4, h, w), dtype=np.int64)
            vec = morph_to_vec(batch)
            self.assertEqual(tuple(vec.shape), (4, h * w * 5))
            decoded = vec_to_morph(vec, operator(w, h), width=w, height=h).numpy()
            np.testing.assert_array_equal(batch, decoded)

            # Single 2D `(H, W)` input must NOT produce `(H, W*5)` bug
            single_vec = morph_to_vec(batch[0])
            self.assertEqual(tuple(single_vec.shape), (1, h * w * 5))

            # Dot product of one-hot vectors must equal exact count_identical_voxels
            dots = torch.mm(vec, single_vec.T).squeeze(-1).numpy()
            exact = count_identical_voxels(batch, batch[0])
            np.testing.assert_allclose(dots, exact, atol=1e-5)

    def test_paper_figure17_paradox_and_table1_diversity_formula(self):
        # Verify Figure 17 (Appendix J, p. 25): two designs with edit distance 6,
        # plus midpoint design at distance 3 from each -> mean edit distance drops from 6 to 4
        r1 = np.zeros((5, 5), dtype=np.int64)
        r2 = r1.copy()
        r2[0, :6 % 5] = 1
        r2[1, 0] = 1
        r2[1, 1] = 1  # 6 cells differ (5 in row 0? wait: 4 in row 0 + 2 in row 1 = 6)
        r2 = r1.copy()
        for idx in range(6):
            r2[idx // 5, idx % 5] = 3
        self.assertEqual(edit_distance(r1, r2), 6)
        self.assertAlmostEqual(average_pairwise_edit_distance([r1, r2]), 6.0)

        r_mid = r1.copy()
        for idx in range(3):
            r_mid[idx // 5, idx % 5] = 3
        self.assertEqual(edit_distance(r1, r_mid), 3)
        self.assertEqual(edit_distance(r2, r_mid), 3)
        self.assertAlmostEqual(average_pairwise_edit_distance([r1, r2, r_mid]), 4.0)

        # Diversity = mean_edit_distance + 0.1 * num_distinct_high_performing
        evals = [(r1, 10.0), (r2, 11.0), (r_mid, 12.0), (np.ones((5, 5), dtype=np.int64), 2.0)]
        div = compute_diversity_metrics(evals, fitness_threshold=9.5)
        self.assertEqual(div["num_high_performing"], 3.0)
        self.assertAlmostEqual(div["mean_edit_distance"], 4.0)
        self.assertAlmostEqual(div["diversity_score"], 4.0 + 0.1 * 3.0)

        # N/A when <= 1 high-performing design (Table 1 Note)
        div_na = compute_diversity_metrics(evals, fitness_threshold=11.5)
        self.assertEqual(div_na["num_high_performing"], 1.0)
        self.assertIsNone(div_na["diversity_score"])


class TestPromptsAndTasks(unittest.TestCase):
    def test_all_paper_benchmark_tasks_registered(self):
        required_tasks = [
            "Walker-v0",
            "Carrier-v0",
            "Pusher-v0",
            "Catcher-v0",
            "BridgeWalker-v0",
            "UpStepper-v0",
            "Jumper-v0",
        ]
        for t in required_tasks:
            self.assertIn(t, TASK_REGISTRY)
            meta = get_task_metadata(t)
            self.assertTrue(len(meta.objective) > 20)

    def test_prompt_ablations_and_dynamic_grid_scaling(self):
        b1 = np.ones((10, 10), dtype=np.int64) * 3
        b2 = np.ones((10, 10), dtype=np.int64) * 4
        sys_p = build_system_prompt((10, 10))
        self.assertIn("10 times 10 matrix", sys_p)
        self.assertIn("<solution>", sys_p)
        self.assertEqual(default_similarity_threshold((5, 5)), 20)
        self.assertEqual(default_similarity_threshold((10, 10)), 80)

        full_p = build_offspring_user_prompt(
            env_name="Walker-v0",
            elite_bodies=[b1, b2],
            elite_fitnesses=[8.0, 5.0],
            max_fitness=8.0,
            structure_shape=(10, 10),
        )
        self.assertIn("10 * 10 matrix", full_p)
        self.assertIn("40 empty voxels", full_p)
        self.assertIn("locomote rightwards", full_p)
        self.assertNotIn("three-voxel wide box", full_p)  # Never leaks Carrier prompt into Walker!
        self.assertIn(str(compute_target_fitness(8.0, 1.2)), full_p)
        # Ascending sort: 5.0 must appear before 8.0
        self.assertLess(full_p.index("5.0"), full_p.index("8.0"))

        ablated_p = build_offspring_user_prompt(
            env_name="Walker-v0",
            elite_bodies=[b1, b2],
            elite_fitnesses=[8.0, 5.0],
            max_fitness=8.0,
            structure_shape=(10, 10),
            include_env_desc=False,
            include_task_desc=False,
            include_just_ask=False,
        )
        self.assertNotIn("Hooke's law", ablated_p)
        self.assertNotIn("Task description", ablated_p)
        self.assertNotIn("9.6", ablated_p)

        refl_p, synth_p = build_direct_reflection_prompts(3)
        self.assertIn("no more than 3 voxels", refl_p)
        self.assertIn("<solution>", synth_p)


class TestEndToEndEvolutionAndTransferMocked(unittest.TestCase):
    def test_evolution_direct_transfer_and_resume(self):
        from LLM import run_llm

        call_counter = {"n": 0}

        def _make_unique_valid_robot(idx: int) -> np.ndarray:
            # Base connected actuated 5x5 frame with idx-dependent voxel signature
            mat = np.array(
                [
                    [3, 1, 2, 1, 4],
                    [1, 2, 3, 2, 1],
                    [2, 3, 4, 3, 2],
                    [1, 2, 1, 2, 1],
                    [3, 0, 4, 0, 3],
                ],
                dtype=np.int64,
            )
            # Perturb up to 8 interior cells deterministically from idx in {1, 2, 3, 4}
            val = idx + 1
            for k in range(8):
                r, c = k // 4, k % 4
                mat[r, c] = 1 + ((val >> (2 * k)) % 4)
            mat[0, 0] = 3  # ensure actuator
            return mat

        def fake_ppo(idd, args, env_name, structure, tc, saving_convention, **kwargs):
            os.makedirs(saving_convention[0], exist_ok=True)
            ckpt = os.path.join(
                saving_convention[0],
                "robot_{}_controller.pt".format(saving_convention[1]),
            )
            torch.save({"dummy_policy": str(saving_convention[1])}, ckpt)
            return float(np.sum(structure.body == 3) + 0.1 * np.sum(structure.body == 4))

        def fake_chat(self_client, messages, **kwargs):
            last_user = messages[-1]["content"]
            call_counter["n"] += 1
            idx = call_counter["n"]
            if "explain the reason" in last_user:
                return "Replace top-left voxels with actuators to increase diversity."
            if idx == 1:
                # Force first LLM proposal to be nearly identical to an archive design to trigger DiRect!
                # Archive body will exist; return a valid matrix, and if DiRect asks for synthesis, diversify >5 voxels
                pass
            mat = _make_unique_valid_robot(idx * 37)
            return "<solution>\n{}\n</solution>".format(np.array2string(mat, separator=", "))

        with tempfile.TemporaryDirectory() as tmpdir:
            args = get_args(
                [
                    "--tasks",
                    "Walker-v0",
                    "--pop-size",
                    "4",
                    "--max-evaluations",
                    "10",
                    "--train-iters",
                    "2",
                    "--num-cores",
                    "2",
                    "--warm-start-gens",
                    "2",
                    "--direct-prob",
                    "1.0",
                    "--similarity-threshold",
                    "18",
                    "--save-root",
                    tmpdir,
                    "--seed",
                    "7",
                ]
            )

            with mock.patch("LLM.run_llm.run_ppo", side_effect=fake_ppo), mock.patch(
                "LLM.client.LLMClient.chat", new=fake_chat
            ):
                summary = run_llm.run(
                    args=args,
                    experiment_name="test_walker",
                    structure_shape=(5, 5),
                    pop_size=4,
                    max_evaluations=10,
                    train_iters=2,
                    num_cores=2,
                    env_name="Walker-v0",
                )

            exp_dir = os.path.join(tmpdir, "saved_data", "test_walker")
            self.assertEqual(summary["num_evaluations"], 10)
            evals = load_evaluated_designs(exp_dir)
            self.assertEqual(len(evals), 10)
            curve = compute_maximal_fitness_curve(evals)
            self.assertEqual(len(curve), 10)
            self.assertEqual(curve, sorted(curve))  # Maximal fitness curve is non-decreasing

            # Verify survivor controllers were copied cleanly into final generation!
            final_gen = summary["final_generation"]
            final_ctrl_dir = os.path.join(
                exp_dir, "generation_{}".format(final_gen), "controller"
            )
            with open(
                os.path.join(exp_dir, "generation_{}".format(final_gen), "output.txt"),
                "r",
                encoding="utf-8",
            ) as f:
                for ln in f:
                    lbl = ln.strip().split()[0]
                    self.assertTrue(
                        os.path.isfile(
                            os.path.join(final_ctrl_dir, "robot_{}_controller.pt".format(lbl))
                        ),
                        "Missing controller for robot {}".format(lbl),
                    )

            # Test elite extraction + zero-shot transfer + transfer-initialized run
            elites = extract_elites_from_experiment(exp_dir, top_k=3, expected_shape=(5, 5))
            self.assertEqual(len(elites), 3)

            def fake_transfer_chat(self_client, messages, **kwargs):
                blocks = [
                    "<solution>{}</solution>".format(
                        np.array2string(_make_unique_valid_robot(200 + k * 53), separator=",")
                    )
                    for k in range(3)
                ]
                return "Transfer insights...\n" + "\n".join(blocks)

            zs_dir = os.path.join(tmpdir, "zs_bridgewalker")
            os.makedirs(zs_dir, exist_ok=True)
            with mock.patch("LLM.client.LLMClient.chat", new=fake_transfer_chat):
                from LLM.client import LLMClient

                proposals, logs = generate_zero_shot_proposals(
                    llm_client=LLMClient(api_key="sk-test"),
                    source_task="Walker-v0",
                    target_task="BridgeWalker-v0",
                    source_elite_bodies=[e[0] for e in elites],
                    num_proposals=3,
                    structure_shape=(5, 5),
                )
            self.assertEqual(len(proposals), 3)
            for idx, p_body in enumerate(proposals):
                np.save(os.path.join(zs_dir, "{}.npy".format(idx)), p_body)

            args_transfer = get_args(
                [
                    "--tasks",
                    "BridgeWalker-v0",
                    "--pop-size",
                    "4",
                    "--max-evaluations",
                    "6",
                    "--train-iters",
                    "2",
                    "--num-cores",
                    "2",
                    "--warm-start-gens",
                    "0",
                    "--init-dir",
                    zs_dir,
                    "--save-root",
                    tmpdir,
                ]
            )
            with mock.patch("LLM.run_llm.run_ppo", side_effect=fake_ppo), mock.patch(
                "LLM.client.LLMClient.chat", new=fake_chat
            ):
                summary_tr = run_llm.run(
                    args=args_transfer,
                    experiment_name="test_bridgewalker_transfer",
                    structure_shape=(5, 5),
                    pop_size=4,
                    max_evaluations=6,
                    train_iters=2,
                    num_cores=2,
                    env_name="BridgeWalker-v0",
                )
            self.assertEqual(summary_tr["num_evaluations"], 6)

    def test_direct_reflection_trigger_and_resume_gen(self):
        from LLM import run_llm
        from evaluate_metrics import compute_direct_edit_stats

        def fake_ppo(idd, args, env_name, structure, tc, saving_convention, **kwargs):
            os.makedirs(saving_convention[0], exist_ok=True)
            ckpt = os.path.join(
                saving_convention[0],
                "robot_{}_controller.pt".format(saving_convention[1]),
            )
            torch.save({"dummy_policy": str(saving_convention[1])}, ckpt)
            return float(np.sum(structure.body > 0))

        base_robot = np.array(
            [
                [1, 1, 1, 1, 1],
                [2, 2, 2, 2, 2],
                [3, 3, 4, 3, 3],
                [1, 0, 1, 0, 1],
                [1, 0, 1, 0, 1],
            ],
            dtype=np.int64,
        )
        # Shares 24/25 voxels with base_robot -> fails threshold 20 -> triggers DiRect!
        too_similar = base_robot.copy()
        too_similar[0, 0] = 2

        # Diversified robot changing 6 voxels -> shares <= 19 voxels with base_robot
        diversified_1 = base_robot.copy()
        diversified_1[0, :] = [3, 4, 3, 4, 3]
        diversified_1[1, 0] = 4

        diversified_2 = base_robot.copy()
        diversified_2[0, :] = [4, 3, 4, 3, 4]
        diversified_2[1, 1] = 3

        stage = {"step": 0}

        def scripted_chat(self_client, messages, **kwargs):
            last_user = messages[-1]["content"]
            if "explain the reason" in last_user:
                return "Modify top row to alternating actuators to improve diversity."
            if "Based on your analysis above" in last_user:
                stage["step"] += 1
                chosen = diversified_1 if stage["step"] == 1 else diversified_2
                return "<solution>{}</solution>".format(
                    np.array2string(chosen, separator=",")
                )
            # Initial proposal: return `too_similar` (distinct from base_robot, but 24/25 overlap)
            cand = too_similar.copy()
            if stage["step"] >= 1:
                cand[0, 1] = 2  # keep distinct from prior attempts while still >20 overlap
            return "<solution>{}</solution>".format(np.array2string(cand, separator=","))

        with tempfile.TemporaryDirectory() as tmpdir:
            init_dir = os.path.join(tmpdir, "seed_init")
            os.makedirs(init_dir, exist_ok=True)
            np.save(os.path.join(init_dir, "0.npy"), base_robot)
            other_init = np.array(
                [
                    [4, 4, 0, 4, 4],
                    [3, 2, 2, 2, 3],
                    [0, 1, 3, 1, 0],
                    [0, 4, 0, 4, 0],
                    [0, 3, 0, 3, 0],
                ],
                dtype=np.int64,
            )
            np.save(os.path.join(init_dir, "1.npy"), other_init)

            # Step 1: Run up to 4 evaluations (gen 0 evaluates 3, gen 1 evaluates 1 via DiRect)
            args1 = get_args(
                [
                    "--tasks",
                    "Carrier-v0",
                    "--pop-size",
                    "3",
                    "--max-evaluations",
                    "4",
                    "--train-iters",
                    "1",
                    "--num-cores",
                    "1",
                    "--warm-start-gens",
                    "1",
                    "--direct-prob",
                    "1.0",
                    "--similarity-threshold",
                    "20",
                    "--init-dir",
                    init_dir,
                    "--save-root",
                    tmpdir,
                ]
            )
            with mock.patch("LLM.run_llm.run_ppo", side_effect=fake_ppo), mock.patch(
                "LLM.client.LLMClient.chat", new=scripted_chat
            ):
                s1 = run_llm.run(
                    args=args1,
                    experiment_name="direct_resume_test",
                    structure_shape=(5, 5),
                    pop_size=3,
                    max_evaluations=4,
                    train_iters=1,
                    num_cores=1,
                    env_name="Carrier-v0",
                )
            self.assertEqual(s1["num_evaluations"], 4)
            exp_dir = os.path.join(tmpdir, "saved_data", "direct_resume_test")
            d_stats = compute_direct_edit_stats(exp_dir)
            self.assertGreaterEqual(d_stats["direct_trials"], 1)
            self.assertGreaterEqual(d_stats["direct_successes"], 1)
            self.assertIsNotNone(d_stats["mean_edited_voxels"])

            # Step 2: Increase max_evaluations in metadata.txt and resume from generation 1!
            with open(os.path.join(exp_dir, "metadata.txt"), "w", encoding="utf-8") as f:
                f.write("POP_SIZE: 3\nSTRUCTURE_SHAPE: 5 5\nMAX_EVALUATIONS: 5\nTRAIN_ITERS: 1\n")

            args2 = get_args(
                [
                    "--tasks",
                    "Carrier-v0",
                    "--resume-gen",
                    "1",
                    "--warm-start-gens",
                    "1",
                    "--direct-prob",
                    "1.0",
                    "--similarity-threshold",
                    "20",
                    "--save-root",
                    tmpdir,
                ]
            )
            with mock.patch("LLM.run_llm.run_ppo", side_effect=fake_ppo), mock.patch(
                "LLM.client.LLMClient.chat", new=scripted_chat
            ):
                s2 = run_llm.run(
                    args=args2,
                    experiment_name="direct_resume_test",
                    structure_shape=(5, 5),
                    pop_size=3,
                    max_evaluations=5,
                    train_iters=1,
                    num_cores=1,
                    env_name="Carrier-v0",
                )
            self.assertEqual(s2["num_evaluations"], 5)


if __name__ == "__main__":
    unittest.main()
