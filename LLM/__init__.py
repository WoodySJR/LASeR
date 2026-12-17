"""
LASeR: Large Language Model-Aided Evolutionary Search for Robot Design Automation.
"""

from typing import Any

from LLM.client import LLMClient
from LLM.parser_llm import (
    MorphologyParseError,
    is_valid_morphology,
    parse_morphology,
    parse_multiple_morphologies,
    parser,
)
from LLM.prompts import (
    build_direct_reflection_prompts,
    build_inter_task_transfer_prompt,
    build_offspring_user_prompt,
    build_system_prompt,
    compute_target_fitness,
)
from LLM.tasks import TASK_REGISTRY, TaskMetadata, get_task_metadata, list_supported_tasks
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


def __getattr__(name: str) -> Any:
    if name == "run":
        from LLM.run_llm import run

        return run
    raise AttributeError("module 'LLM' has no attribute {!r}".format(name))


__all__ = [
    "LLMClient",
    "MorphologyParseError",
    "TASK_REGISTRY",
    "TaskMetadata",
    "average_pairwise_edit_distance",
    "build_direct_reflection_prompts",
    "build_inter_task_transfer_prompt",
    "build_offspring_user_prompt",
    "build_system_prompt",
    "compute_target_fitness",
    "count_identical_voxels",
    "default_similarity_threshold",
    "edit_distance",
    "get_task_metadata",
    "is_valid_morphology",
    "list_supported_tasks",
    "max_identical_voxels",
    "morph_to_vec",
    "operator",
    "parse_morphology",
    "parse_multiple_morphologies",
    "parser",
    "run",
    "vec_to_morph",
]
