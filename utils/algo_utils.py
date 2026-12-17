"""
Evolutionary data structures, GA mutation operator, and survival schedules.

Adapted from Evolution Gym v1.0.0 (Bhatia et al., NeurIPS 2021) for LASeR
(Song et al., ICLR 2025).
"""

import math
from typing import List, Optional, Tuple, Union

import numpy as np
from evogym import (
    draw,
    get_full_connectivity,
    get_uniform,
    has_actuator,
    is_connected,
)


class Structure(object):
    """Container representing a VSR morphology, its connectivity, and its evaluated fitness."""

    def __init__(
        self,
        body: np.ndarray,
        connections: np.ndarray,
        label: Union[int, str],
        task_id: int = 0,
    ) -> None:
        self.body = body
        self.connections = connections

        self.reward: float = 0.0
        self.fitness: float = self.compute_fitness()

        self.is_survivor: bool = False
        self.prev_gen_label: Union[int, str] = 999

        self.label: Union[int, str] = label
        self.task_id: int = task_id

    def compute_fitness(self) -> float:
        self.fitness = float(self.reward)
        return self.fitness

    def set_reward(self, reward: float) -> None:
        self.reward = float(reward)
        self.compute_fitness()

    def __str__(self) -> str:
        return "\n\nStructure:\n{}\nF: {}\tR: {}\tID: {}".format(
            self.body, self.fitness, self.reward, self.label
        )

    def __repr__(self) -> str:
        return self.__str__()


class TerminationCondition(object):
    """Iteration-count termination predicate for inner-loop PPO controller training."""

    def __init__(self, max_iters: int) -> None:
        self.max_iters = int(max_iters)

    def __call__(self, iters: int) -> bool:
        return iters >= self.max_iters

    def change_target(self, max_iters: int) -> None:
        self.max_iters = int(max_iters)


def mutate(
    child: np.ndarray,
    mutation_rate: float = 0.1,
    num_attempts: int = 10,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], int]:
    """
    Stochastic voxel mutation operator used during EA warm start, EA fallback,
    and the Random Voxel Editing ablation (Appendix E).

    Empty voxels are sampled with 3x probability (`pd[0] = 0.6`, remaining 4 types `0.1`
    after `draw` normalization in EvoGym), matching standard EvoGym GA mutation.
    Each attempt starts from a fresh copy of the parent morphology `child` so failed
    attempts do not compound mutations across retries.
    """
    parent = np.asarray(child).copy()
    pd = get_uniform(5)
    pd[0] = 0.6  # 3X more likely for a mutated cell to become empty

    for n in range(num_attempts):
        candidate = parent.copy()
        mutated_any = False
        for i in range(candidate.shape[0]):
            for j in range(candidate.shape[1]):
                mutation = [mutation_rate, 1.0 - mutation_rate]
                if draw(mutation) == 0:
                    candidate[i][j] = draw(pd)
                    mutated_any = True

        if mutated_any and is_connected(candidate) and has_actuator(candidate):
            return ((candidate, get_full_connectivity(candidate)), n + 1)

    return (None, num_attempts)


def get_percent_survival(gen: int, max_gen: int) -> float:
    low = 0.0
    high = 0.8
    return ((max_gen - gen - 1) / (max_gen - 1)) ** 1.5 * (high - low) + low


def total_robots_explored(pop_size: int, max_gen: int) -> int:
    total = pop_size
    for i in range(1, max_gen):
        total += pop_size - max(2, math.ceil(pop_size * get_percent_survival(i - 1, max_gen)))
    return total


def total_robots_explored_breakpoints(
    pop_size: int, max_gen: int, max_evaluations: int
) -> List[int]:
    total = pop_size
    out = [total]
    for i in range(1, max_gen):
        total += pop_size - max(2, math.ceil(pop_size * get_percent_survival(i - 1, max_gen)))
        if total > max_evaluations:
            total = max_evaluations
        out.append(total)
    return out


def search_max_gen_target(pop_size: int, evaluations: int) -> int:
    target = 0
    while total_robots_explored(pop_size, target) < evaluations:
        target += 1
    return target


def parse_range(str_inp: str, rbt_max: int) -> List[int]:
    inp_with_spaces = ""
    out: List[int] = []

    for token in str_inp:
        if token == "-":
            inp_with_spaces += " " + token + " "
        else:
            inp_with_spaces += token

    tokens = inp_with_spaces.split()

    count = 0
    while count < len(tokens):
        if (
            (count + 1) < len(tokens)
            and tokens[count].isnumeric()
            and tokens[count + 1] == "-"
        ):
            curr = tokens[count]
            last: Union[int, str] = rbt_max
            if (count + 2) < len(tokens) and tokens[count + 2].isnumeric():
                last = tokens[count + 2]
            for i in range(int(curr), int(last) + 1):
                out.append(i)
            count += 3
        else:
            if tokens[count].isnumeric():
                out.append(int(tokens[count]))
            count += 1
    return out


def pretty_print(list_org: List[object], max_name_length: int = 30) -> None:
    list_formatted: List[List[object]] = []
    num_rows = len(list_org) // 4 + 1
    for _ in range(num_rows):
        list_formatted.append([])

    for i, item in enumerate(list_org):
        row = i % num_rows
        list_formatted[row].append(item)

    print()
    for row_items in list_formatted:
        out = ""
        for el in row_items:
            text = str(el)
            out += text + " " * max(1, max_name_length - len(text))
        print(out)


def get_percent_survival_evals(curr_eval: int, max_evals: int) -> float:
    """
    Linear survival rate schedule indexed by cumulative evaluations (Table 3).

    With `pop_size = 25` and `num_survivors = max(2, ceil(pop_size * rate))`,
    the survivor fraction decreases linearly from 60% (15 / 25) at initialization
    down to the 8% floor (2 / 25) as `curr_eval -> max_evals`.
    """
    if max_evals <= 1:
        return 0.0
    low = 0.0
    high = 0.6
    ratio = max(0.0, float(max_evals - curr_eval - 1) / float(max_evals - 1))
    return ratio * (high - low) + low


def total_robots_explored_breakpoints_evals(pop_size: int, max_evals: int) -> List[int]:
    num_evals = pop_size
    out = [num_evals]
    while num_evals < max_evals:
        num_survivors = max(
            2, math.ceil(pop_size * get_percent_survival_evals(num_evals, max_evals))
        )
        new_robots = pop_size - num_survivors
        num_evals += new_robots
        if num_evals > max_evals:
            num_evals = max_evals
        out.append(num_evals)
    return out
