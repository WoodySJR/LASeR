"""
Evaluation Metrics & Post-Experiment Analytics for LASeR
(Section 4.1, Footnote 1, Table 1, Table 2, Appendix E, and Appendix J of Song et al., ICLR 2025).

Computes:
  1. Maximal Fitness Curve over robot evaluations `1 .. M` (Figure 2, 3c, 4, 5).
  2. Morphological Diversity of high-performing robot designs:
       - `num_high_performing` (`K`): distinct designs exceeding the fitness threshold
         (by default, the 90% quantile across all evaluated designs in the benchmark pool).
       - `mean_edit_distance` (`d_bar`): average pairwise voxel edit (Hamming) distance
         among the `K` high-performing designs.
       - `diversity_score`: `d_bar + 0.1 * K` (or `"N/A"` when `K <= 1`, matching Table 1).
  3. DiRect Reflection Statistics:
       - Trigger count, post-reflection pass rate, and average number of voxels edited
         per DiRect modification (Appendix E).

Example usage:
  # Single experiment or multiple seeds of LASeR
  python evaluate_metrics.py --exp-dirs saved_data/Carrier-v0_LASeR_seed0

  # Cross-method comparison with shared 90% global fitness quantile (Section 4.1 Footnote 1)
  python evaluate_metrics.py \
      --method LASeR=saved_data/laser_s0,saved_data/laser_s1 \
      --method Baseline=saved_data/base_s0,saved_data/base_s1 \
      --quantile 0.9 --out-json results_summary.json
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from evogym import hashable

from LLM.vec2morph import average_pairwise_edit_distance, edit_distance


def load_evaluated_designs(exp_dir: str) -> List[Tuple[np.ndarray, float]]:
    """
    Load the chronological sequence of unique evaluated `(body, fitness)` pairs
    from an experiment directory.

    Supports both refactored runs (`history.jsonl`) and legacy EvoGym/LASeR runs
    (`generation_*/output.txt` + `generation_*/structure/*.npz`).
    """
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError("Experiment directory not found: {}".format(exp_dir))

    history_path = os.path.join(exp_dir, "history.jsonl")
    records: List[Tuple[np.ndarray, float]] = []
    seen_hashes = set()

    if os.path.isfile(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                body = np.asarray(obj["body"], dtype=np.int64)
                fit = float(obj["fitness"])
                hk = hashable(body)
                if hk not in seen_hashes:
                    seen_hashes.add(hk)
                    records.append((body, fit))
        if records:
            return records

    # Legacy directory reader
    gen_entries: List[Tuple[int, str]] = []
    for name in os.listdir(exp_dir):
        if name.startswith("generation_"):
            idx_str = name.split("_", 1)[1]
            if idx_str.isdigit():
                gen_entries.append((int(idx_str), os.path.join(exp_dir, name)))
    gen_entries.sort(key=lambda item: item[0])

    for _, gdir in gen_entries:
        out_txt = os.path.join(gdir, "output.txt")
        struct_dir = os.path.join(gdir, "structure")
        if not (os.path.isfile(out_txt) and os.path.isdir(struct_dir)):
            continue
        with open(out_txt, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        # Preserve evaluation order within generation (numeric/offspring IDs)
        for ln in lines:
            parts = ln.split()
            if len(parts) < 2:
                continue
            label_str, fit = parts[0], float(parts[1])
            npz_path = os.path.join(struct_dir, "{}.npz".format(label_str))
            if not os.path.isfile(npz_path):
                continue
            np_data = np.load(npz_path)
            body = np.asarray(np_data[np_data.files[0]], dtype=np.int64)
            hk = hashable(body)
            if hk not in seen_hashes:
                seen_hashes.add(hk)
                records.append((body, fit))

    return records


def compute_maximal_fitness_curve(
    evaluations: Sequence[Tuple[np.ndarray, float]]
) -> List[float]:
    """Running maximum fitness over evaluations `1 .. len(evaluations)`."""
    curve: List[float] = []
    best = float("-inf")
    for _, fit in evaluations:
        if fit > best:
            best = float(fit)
        curve.append(best)
    return curve


def compute_diversity_metrics(
    evaluations: Sequence[Tuple[np.ndarray, float]],
    fitness_threshold: float,
    count_weight: float = 0.1,
) -> Dict[str, Optional[float]]:
    """
    Compute LASeR diversity metrics on distinct designs strictly exceeding
    `fitness_threshold` (Section 4.1 Footnote 1, Table 1, and Appendix J).
    """
    distinct_high_performers: List[np.ndarray] = []
    seen = set()
    for body, fit in evaluations:
        if fit > fitness_threshold:
            hk = hashable(body)
            if hk not in seen:
                seen.add(hk)
                distinct_high_performers.append(np.asarray(body, dtype=np.int64))

    num_hp = len(distinct_high_performers)
    if num_hp <= 1:
        return {
            "num_high_performing": float(num_hp),
            "mean_edit_distance": None,
            "diversity_score": None,
        }

    mean_ed = average_pairwise_edit_distance(distinct_high_performers)
    assert mean_ed is not None
    agg_diversity = float(mean_ed) + float(count_weight) * float(num_hp)
    return {
        "num_high_performing": float(num_hp),
        "mean_edit_distance": float(mean_ed),
        "diversity_score": float(agg_diversity),
    }


def compute_direct_edit_stats(exp_dir: str) -> Dict[str, Any]:
    """
    Aggregate DiRect trigger count, acceptance rate, and mean edited voxels
    across all generations of `exp_dir` (Appendix E).
    """
    total_trials = 0
    total_successes = 0
    edit_counts: List[int] = []

    for name in sorted(os.listdir(exp_dir)):
        if not name.startswith("generation_"):
            continue
        gdir = os.path.join(exp_dir, name)
        attempts_txt = os.path.join(gdir, "attempts.txt")
        if os.path.isfile(attempts_txt):
            with open(attempts_txt, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                if len(parts) >= 2:
                    total_trials += int(parts[0])
                    total_successes += int(parts[1])

        before_dir = os.path.join(gdir, "before_modify")
        after_dir = os.path.join(gdir, "after_modify")
        if os.path.isdir(before_dir) and os.path.isdir(after_dir):
            for fname in sorted(os.listdir(before_dir)):
                if not fname.endswith(".npy"):
                    continue
                b_path = os.path.join(before_dir, fname)
                a_path = os.path.join(after_dir, fname)
                if os.path.isfile(a_path):
                    b_arr = np.asarray(np.load(b_path), dtype=np.int64)
                    a_arr = np.asarray(np.load(a_path), dtype=np.int64)
                    if b_arr.shape == a_arr.shape:
                        edit_counts.append(edit_distance(b_arr, a_arr))

    return {
        "direct_trials": total_trials,
        "direct_successes": total_successes,
        "direct_pass_rate": (
            float(total_successes) / float(total_trials) if total_trials > 0 else None
        ),
        "num_compared_modifications": len(edit_counts),
        "mean_edited_voxels": (
            float(np.mean(edit_counts)) if edit_counts else None
        ),
    }


def _format_mean_std(values: List[Optional[float]]) -> str:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return "N/A"
    if len(valid) == 1:
        return "{:.2f} (N/A)".format(valid[0])
    return "{:.2f} ({:.2f})".format(float(np.mean(valid)), float(np.std(valid)))


def build_metrics_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute LASeR Maximal Fitness, Diversity, and DiRect metrics"
    )
    parser.add_argument(
        "--exp-dirs",
        nargs="+",
        default=None,
        help="one or more experiment directories for a single method",
    )
    parser.add_argument(
        "--method",
        action="append",
        default=None,
        metavar="NAME=DIR1,DIR2,...",
        help="named method with comma-separated run directories (repeatable for cross-method 90%% quantile)",
    )
    parser.add_argument(
        "--fitness-threshold",
        type=float,
        default=None,
        help="explicit fitness threshold for high-performing robots (overrides --quantile)",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.90,
        help="global fitness quantile defining high-performing designs (default: 0.90; Section 4.1 Footnote 1)",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="optional file path to write JSON metrics report",
    )
    return parser


def main() -> None:
    args = build_metrics_parser().parse_args()

    method_runs: Dict[str, List[str]] = {}
    if args.method:
        for spec in args.method:
            if "=" not in spec:
                raise ValueError("--method must follow NAME=DIR1,DIR2,..., got {}".format(spec))
            name, dirs_csv = spec.split("=", 1)
            method_runs[name.strip()] = [d.strip() for d in dirs_csv.split(",") if d.strip()]
    if args.exp_dirs:
        method_runs.setdefault("LASeR", []).extend(args.exp_dirs)

    if not method_runs:
        raise ValueError("Provide either --exp-dirs or at least one --method NAME=DIR1,...")

    loaded_runs: Dict[str, List[Tuple[str, List[Tuple[np.ndarray, float]]]]] = {}
    all_pooled_fitnesses: List[float] = []

    for m_name, dirs in method_runs.items():
        loaded_runs[m_name] = []
        for d in dirs:
            evals = load_evaluated_designs(d)
            loaded_runs[m_name].append((d, evals))
            all_pooled_fitnesses.extend(fit for _, fit in evals)

    if not all_pooled_fitnesses:
        raise ValueError("No evaluated robot designs found across specified directories.")

    if args.fitness_threshold is not None:
        threshold = float(args.fitness_threshold)
    else:
        threshold = float(np.quantile(np.asarray(all_pooled_fitnesses, dtype=np.float64), args.quantile))

    report: Dict[str, Any] = {
        "fitness_threshold": threshold,
        "quantile": args.quantile if args.fitness_threshold is None else None,
        "total_pooled_evaluations": len(all_pooled_fitnesses),
        "methods": {},
    }

    print("High-performing fitness threshold: {:.4f}".format(threshold))
    print("-" * 78)

    for m_name, runs in loaded_runs.items():
        max_fits: List[Optional[float]] = []
        div_scores: List[Optional[float]] = []
        edit_dists: List[Optional[float]] = []
        hp_counts: List[Optional[float]] = []
        per_run_details: List[Dict[str, Any]] = []

        for run_dir, evals in runs:
            curve = compute_maximal_fitness_curve(evals)
            final_max = curve[-1] if curve else None
            div = compute_diversity_metrics(evals, fitness_threshold=threshold)
            direct_stats = compute_direct_edit_stats(run_dir)

            max_fits.append(final_max)
            div_scores.append(div["diversity_score"])
            edit_dists.append(div["mean_edit_distance"])
            hp_counts.append(div["num_high_performing"])

            per_run_details.append(
                {
                    "dir": run_dir,
                    "num_evaluations": len(evals),
                    "final_maximal_fitness": final_max,
                    "maximal_fitness_curve": curve,
                    "diversity": div,
                    "direct_stats": direct_stats,
                }
            )

        summary_entry = {
            "num_runs": len(runs),
            "maximal_fitness_summary": _format_mean_std(max_fits),
            "diversity_summary": _format_mean_std(div_scores),
            "edit_distance_summary": _format_mean_std(edit_dists),
            "num_high_performing_summary": _format_mean_std(hp_counts),
            "runs": per_run_details,
        }
        report["methods"][m_name] = summary_entry

        print(
            "[{name}] Runs={n} | Max Fitness={mf} | Diversity={dv} "
            "(EditDist={ed}, #HighPerf={hp})".format(
                name=m_name,
                n=len(runs),
                mf=summary_entry["maximal_fitness_summary"],
                dv=summary_entry["diversity_summary"],
                ed=summary_entry["edit_distance_summary"],
                hp=summary_entry["num_high_performing_summary"],
            )
        )

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("\nSaved JSON metrics report to {}".format(args.out_json))


if __name__ == "__main__":
    main()
