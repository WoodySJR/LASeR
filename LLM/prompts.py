"""
Prompt builders for LASeR (Song et al., ICLR 2025).

Implements:
  - Offspring generation system & user prompts (Section 3.2, Appendix A.1 & A.2)
  - Diversity Reflection Mechanism (DiRect) prompts (Section 3.3, Appendix A.3)
  - Inter-task knowledge transfer / zero-shot proposal prompts (Section 3.4, Appendix A.4)
  - Prompt component ablations (Section 4.3.2 & Appendix K) and interpretable design
    explanations (Appendix H)
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from LLM.tasks import TaskMetadata, get_task_metadata


def format_matrix_for_prompt(matrix: np.ndarray) -> str:
    """Format a 2D integer voxel grid in clean NumPy array style."""
    arr = np.asarray(matrix, dtype=np.int64)
    return np.array2string(arr, separator=" ")


def compute_target_fitness(max_fitness: float, factor: float = 1.2) -> float:
    """
    Compute the target fitness for the 'just-ask' query (Section 3.2 & Algorithm 1).

    For positive `max_fitness`, returns `round(max_fitness * factor, 3)` (120% of current
    maximum when `factor == 1.2`, matching Algorithm 1 and Appendix A.2).
    If `max_fitness <= 0` (e.g. an task with strictly negative early rewards), increases
    by `0.2 * abs(max_fitness)` (or `+0.2` when zero) so the target is always an improvement.
    """
    gain = max(factor - 1.0, 0.0)
    if max_fitness > 0.0:
        target = max_fitness * factor
    elif max_fitness < 0.0:
        target = max_fitness + gain * abs(max_fitness)
    else:
        target = gain if gain > 0.0 else 0.2
    return float(np.round(target, 3))


def build_system_prompt(
    structure_shape: Tuple[int, int] = (5, 5),
    explain: bool = False,
) -> str:
    """
    Build the system prompt for evolutionary offspring generation (Appendix A.1).
    """
    h, w = int(structure_shape[0]), int(structure_shape[1])
    base = (
        "Now you will serve as an intelligent search operator in an Evolutionary Algorithm. "
        "In each generation you are given a number of evaluated solutions in the format of "
        "numpy array, together with their fitness scores. "
        "Each solution and its fitness score are separated by a comma. "
        "Different solutions are separated by semicolons. "
        "The solutions are sorted according to their fitness scores in ascending order. "
        "Higher fitness scores are better. "
        "Your job is to output a new solution that meets a desired fitness. "
        "Please try your best to logically analyze the relationship between the evaluated "
        "solutions and their fitness scores, and adhere to this information while proposing "
        "the new solution. "
        "A solution is a {} times {} matrix, where each entry is an integer between zero and four. ".format(
            h, w
        )
    )
    if explain:
        return (
            base
            + "First briefly explain the key design principles observed from the evaluated "
            "solutions and justify your proposed design choices, and then enclose the final "
            "new solution between <solution> and </solution> in numpy array fashion. "
            "The new solution must be distinct from the evaluated solutions."
        )
    return (
        base
        + "Please begin the new solution with <solution> and end it with </solution>. "
        "The new solution should be formatted in numpy array fashion. "
        "The new solution must be distinct from the evaluated solutions. "
        "Only generate the new solution. No explanation."
    )


def build_vsr_description(structure_shape: Tuple[int, int] = (5, 5)) -> str:
    """Description of 2D voxel-based soft robots (Appendix A.2)."""
    h, w = int(structure_shape[0]), int(structure_shape[1])
    return (
        "## Description of VSRs\n"
        "We are going to design the structure of a two-dimensional voxel-based soft robot (VSR) "
        "in a simulation environment. VSRs are composed of square-shaped voxels of different "
        "types, aligned into a {} * {} matrix. Adjacent voxels (that is, in either the same row "
        "or the same column) are connected together; Voxels located in diagonal positions are "
        "not connected together. The robot is subject to gravity, and the bottom row touches "
        "the ground. There are 5 types of voxels available, including soft voxels (for which "
        "elastic deformation is possible), rigid voxels (which can not deform), horizontal and "
        "vertical actuators (which can change their sizes horizontally or vertically), and "
        "empty voxels (which basically mean that the corresponding position is empty). "
        "Empty voxels, rigid voxels, soft voxels, horizontal actuators and vertical actuators "
        "are represented as 0, 1, 2, 3 and 4, respectively.\n\n".format(h, w)
    )


def build_env_description() -> str:
    """Description of the EvoGym 2D mass-spring physics engine (Appendix A.2)."""
    return (
        "## Description of simulation environment\n"
        "The simulation represents objects and their environment as a 2D mass-spring system "
        "in a grid-like layout, where objects are initialized as a set of non-overlapping, "
        "connected voxels. The simulation converts all objects into a set of point masses and "
        "springs by turning each voxel into a cross-braced square, which may undergo deformation "
        "as the simulation progresses. The springs obey Hooke's law. Note that adjacent voxels "
        "share point masses and springs on their common edge. All point masses in the simulation "
        "have the same mass and the equilibrium lengths of axis-aligned and diagonal springs are "
        "constants for simplicity. However, the spring constants assigned vary based on voxel "
        "material-type, with ties broken in favor of the more-rigid spring. The actuators "
        "undergo gradual expansion/contraction either horizontally or vertically according to "
        "action signals, by changing the lengths of the corresponding springs.\n\n"
    )


def build_constraints_description() -> str:
    """
    Structural feasibility constraints on VSR morphologies (Appendix A.2).

    Uses the exact corrected 5x5 illustrative example from Appendix A.2 where only
    the voxel '1' at row 4, column 5 is disconnected from the main body.
    """
    return (
        "## Constraints\n"
        "There are two constraints to VSR designs: "
        "(1) all voxels must form an entirety and should not fall apart; "
        "that is, all non-empty voxels must be connected horizontally or vertically as a single "
        "connected component, and the four voxels, if any, above, below, to the left and to the "
        "right of a non-empty voxel mustn't be empty at the same time. "
        "An example of a 5 * 5 grid that violates such a constraint is "
        "[[2,2,2,2,2],[1,0,1,0,1],[0,4,3,4,0],[1,3,1,0,1],[0,4,2,4,0]], "
        "in which the voxel '1' in the fourth row and fifth column would fall off because it is "
        "not connected to any non-empty voxel; "
        "(2) there must be at least one actuator (that is, either 3 or 4), so that the robot "
        "could interact with the environment.\n\n"
    )


def build_offspring_user_prompt(
    env_name: str,
    elite_bodies: Sequence[np.ndarray],
    elite_fitnesses: Sequence[float],
    max_fitness: float,
    structure_shape: Tuple[int, int] = (5, 5),
    target_factor: float = 1.2,
    max_empty_ratio: float = 0.4,
    include_env_desc: bool = True,
    include_task_desc: bool = True,
    include_just_ask: bool = True,
    sort_ascending: bool = True,
    explain: bool = False,
    custom_task_desc: Optional[str] = None,
    rng: Optional[np.random.RandomState] = None,
) -> str:
    """
    Assemble the complete user prompt for proposing a new offspring design
    (Section 3.2, Appendix A.2, and ablation settings in Section 4.3.2 & Appendix K).
    """
    if len(elite_bodies) != len(elite_fitnesses) or len(elite_bodies) == 0:
        raise ValueError("`elite_bodies` and `elite_fitnesses` must be non-empty and aligned.")

    task_meta: TaskMetadata = get_task_metadata(env_name, custom_objective=custom_task_desc)
    h, w = int(structure_shape[0]), int(structure_shape[1])
    max_empty_voxels = int(round(max_empty_ratio * h * w))

    parts: List[str] = [build_vsr_description(structure_shape)]

    if include_env_desc:
        parts.append(build_env_description())

    if include_task_desc:
        parts.append("## Task description\n{}\n\n".format(task_meta.objective))

    parts.append(build_constraints_description())

    # Order elite design-fitness pairs (ascending by default; shuffled when testing w/o ordering)
    indices = list(range(len(elite_fitnesses)))
    if sort_ascending:
        indices = [int(i) for i in np.argsort(np.asarray(elite_fitnesses, dtype=np.float64))]
    else:
        if rng is not None:
            perm = rng.permutation(len(indices))
            indices = [int(i) for i in perm]
        else:
            np.random.shuffle(indices)

    order_sentence = (
        "These solutions are sorted according to their fitness scores in ascending order. "
        if sort_ascending
        else ""
    )
    pair_strings = [
        "{}, {}".format(
            format_matrix_for_prompt(elite_bodies[idx]),
            round(float(elite_fitnesses[idx]), 3),
        )
        for idx in indices
    ]
    examples_block = (
        "## Evaluated elite designs\n"
        "The following are a number of evaluated solutions, each followed by its fitness score. "
        "Each solution and its fitness score are separated with a comma. "
        "Different solutions are separated with semicolons. "
        "{}Higher fitness scores are better.\n"
        "{}.\n\n".format(order_sentence, "; ".join(pair_strings))
    )
    parts.append(examples_block)

    empty_clause = (
        " But do NOT use more than {} empty voxels.".format(max_empty_voxels)
        if max_empty_voxels > 0
        else ""
    )
    additional_block = (
        "## Additional requirements\n"
        "Please carefully analyze the relationship between evaluated solutions and their "
        "fitness scores, and make use of this information to propose the new solution. "
        "Please make use of empty voxels cleverly so that {}.{}"
        " Meanwhile, note that a high-performing robot design is not necessarily symmetric.\n\n".format(
            task_meta.functional_hint, empty_clause
        )
    )
    parts.append(additional_block)

    if include_just_ask:
        target_score = compute_target_fitness(max_fitness, factor=target_factor)
        query_line = "Now please generate a new solution that has a fitness of {}. ".format(
            target_score
        )
    else:
        # Appendix K (c): w/o just-ask query
        query_line = (
            "Now please generate a new solution with higher fitness than the evaluated "
            "solutions above. "
        )

    if explain:
        closing = (
            "The new solution must be distinct from the above solutions. "
            "First explain your design reasoning, then enclose the final matrix between "
            "<solution> and </solution>."
        )
    else:
        closing = (
            "The new solution must be distinct from the above solutions. "
            "Begin it with <solution> and end it with </solution>. No explanation."
        )

    parts.append("## Target query\n" + query_line + closing)
    return "".join(parts)


def build_direct_reflection_prompts(
    max_voxel_edits: int = 3,
) -> Tuple[str, str]:
    """
    Build the two-step Diversity Reflection (DiRect) user prompts (Section 3.3 & Appendix A.3):
      1. `reflection_prompt`: asks the LLM to analyze which voxels can be modified (<= 3 voxels)
         to improve morphological diversity without compromising task fitness or constraints.
      2. `synthesis_prompt`: asks the LLM to output the resulting modified morphology enclosed
         in `<solution>` and `</solution>`.
    """
    reflection_prompt = (
        "The solution that you just generated is too similar with an existing one. "
        "It needs further modification to improve diversity. "
        "Please decide which voxels in the solution can be replaced by other types of materials, "
        "without harming its fitness score. "
        "Change no more than {} voxels. "
        "Please base your analysis on the characteristics of the evaluated solutions given to you. "
        "Meanwhile, make sure that the modification does not violate the constraints of VSRs. "
        "Now please tell me which voxels exactly do you think can be altered, and explain the reason.".format(
            max_voxel_edits
        )
    )
    synthesis_prompt = (
        "Based on your analysis above, please generate the resulting solution. "
        "The number of voxels changed should not exceed {}. "
        "Do not provide further textual explanation. "
        "Begin the solution with <solution> and end it with </solution>. "
        "The solution should be formatted in numpy array fashion.".format(max_voxel_edits)
    )
    return reflection_prompt, synthesis_prompt


def build_inter_task_transfer_prompt(
    source_env_name: str,
    target_env_name: str,
    source_elite_bodies: Sequence[np.ndarray],
    num_proposals: int = 10,
    structure_shape: Tuple[int, int] = (5, 5),
    include_metadata: bool = True,
    custom_source_desc: Optional[str] = None,
    custom_target_desc: Optional[str] = None,
) -> str:
    """
    Build the inter-task knowledge transfer prompt for zero-shot robot proposals
    (Section 3.4, Section 4.2.2, Appendix A.4, and Appendix M).
    """
    if len(source_elite_bodies) == 0:
        raise ValueError("`source_elite_bodies` must contain at least one elite design.")

    src_meta = get_task_metadata(source_env_name, custom_objective=custom_source_desc)
    tgt_meta = get_task_metadata(target_env_name, custom_objective=custom_target_desc)

    parts: List[str] = [build_vsr_description(structure_shape)]
    if include_metadata:
        parts.append(build_env_description())
    parts.append(build_constraints_description())

    formatted_elites = ",\n".join(format_matrix_for_prompt(b) for b in source_elite_bodies)

    if include_metadata:
        source_clause = ", where {}".format(src_meta.transfer_summary)
        target_clause = ", where {}".format(tgt_meta.transfer_summary)
    else:
        source_clause = ""
        target_clause = ""

    transfer_instruction = (
        "## Prior designs from source task\n"
        "We already have some high-performing robot designs from a task named '{}'{}. "
        "The robot designs are as follows:\n{}\n\n"
        "## Zero-shot transfer objective\n"
        "Now your job is to propose {} distinct high-performing robot designs for another "
        "task named '{}'{}."
        " Please analyze the potential correlation between the two tasks, identify the "
        "knowledge and functional substructures that can be transferred from '{}' to '{}', "
        "and give {} diversified robot designs that are suitable for '{}'. "
        "Make sure every design satisfies all VSR constraints (connected non-empty voxels "
        "and at least one actuator 3 or 4). "
        "Give your answer in numpy array fashion. "
        "Enclose each design separately between <solution> and </solution>.".format(
            src_meta.short_name,
            source_clause,
            formatted_elites,
            num_proposals,
            tgt_meta.short_name,
            target_clause,
            src_meta.short_name,
            tgt_meta.short_name,
            num_proposals,
            tgt_meta.short_name,
        )
    )
    parts.append(transfer_instruction)
    return "".join(parts)
