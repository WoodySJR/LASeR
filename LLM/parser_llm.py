"""
Robust LLM morphology parser and structural validator.

Supports both the paper's canonical `<solution>...</solution>` tags
(Section 3.2, Appendix A.1, Appendix A.4) and legacy `<begin>...<end>` tags,
as well as single-line, multi-line, NumPy `array([[...]])`, JSON, and
markdown-fenced matrix representations.
"""

import json
import re
from typing import List, Optional, Tuple

import numpy as np

try:
    from evogym.utils import has_actuator, is_connected
except ImportError:
    from evogym import has_actuator, is_connected  # type: ignore


MIN_VOXEL_TYPE = 0
MAX_VOXEL_TYPE = 4

_TAG_PATTERNS = (
    re.compile(r"<\s*solution\s*>(.*?)<\s*/\s*solution\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\s*begin\s*>(.*?)<\s*(?:/\s*begin|end)\s*>", re.IGNORECASE | re.DOTALL),
)


class MorphologyParseError(ValueError):
    """Raised when an LLM response cannot be parsed into a valid voxel matrix."""


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", "", cleaned)
    cleaned = cleaned.replace("```", "")
    return cleaned.strip()


def _parse_single_block(
    block: str,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Parse a single matrix snippet into a 2D integer numpy array."""
    cleaned = _strip_code_fences(block)

    # Strip `np.array(...)` or `array(...)` wrappers if present
    cleaned_expr = re.sub(r"^(?:np\.)?array\s*\((.*)\)\s*$", r"\1", cleaned, flags=re.DOTALL)

    # 1. Try JSON / bracketed 2D row parsing first
    row_matches = re.findall(r"\[([^\[\]]+)\]", cleaned_expr)
    if row_matches:
        rows: List[List[int]] = []
        for row_text in row_matches:
            nums = [int(tok) for tok in re.findall(r"-?\d+", row_text)]
            if nums:
                rows.append(nums)
        if rows:
            col_len = len(rows[0])
            if all(len(r) == col_len for r in rows):
                mat = np.array(rows, dtype=np.int64)
                _validate_matrix_values_and_shape(mat, expected_shape)
                return mat

    # 2. Try JSON direct decode if formatted as nested lists
    try:
        obj = json.loads(cleaned_expr)
        if isinstance(obj, list) and obj and all(isinstance(r, list) for r in obj):
            mat = np.array(obj, dtype=np.int64)
            _validate_matrix_values_and_shape(mat, expected_shape)
            return mat
    except Exception:
        pass

    # 3. Line-by-line row parsing
    lines = [ln.strip() for ln in cleaned_expr.splitlines() if ln.strip()]
    line_rows: List[List[int]] = []
    for ln in lines:
        nums = [int(tok) for tok in re.findall(r"-?\d+", ln)]
        if nums:
            line_rows.append(nums)
    if line_rows:
        col_len = len(line_rows[0])
        if len(line_rows) > 1 and all(len(r) == col_len for r in line_rows):
            mat = np.array(line_rows, dtype=np.int64)
            _validate_matrix_values_and_shape(mat, expected_shape)
            return mat

    # 4. Flat token fallback when expected_shape is known (e.g. single-line 25 ints)
    if expected_shape is not None:
        h, w = expected_shape
        all_nums = [int(tok) for tok in re.findall(r"-?\d+", cleaned_expr)]
        if len(all_nums) == h * w:
            mat = np.array(all_nums, dtype=np.int64).reshape(h, w)
            _validate_matrix_values_and_shape(mat, expected_shape)
            return mat

    raise MorphologyParseError(
        "Could not parse a valid 2D voxel matrix from block: {!r}".format(block[:200])
    )


def _validate_matrix_values_and_shape(
    mat: np.ndarray,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> None:
    if mat.ndim != 2 or mat.size == 0:
        raise MorphologyParseError(
            "Expected non-empty 2D matrix, got shape {}".format(mat.shape)
        )
    if expected_shape is not None and tuple(mat.shape) != tuple(expected_shape):
        raise MorphologyParseError(
            "Expected morphology shape {}, got {}".format(expected_shape, mat.shape)
        )
    if int(mat.min()) < MIN_VOXEL_TYPE or int(mat.max()) > MAX_VOXEL_TYPE:
        raise MorphologyParseError(
            "Voxel values must be integers in [{}, {}], got range [{}, {}]".format(
                MIN_VOXEL_TYPE, MAX_VOXEL_TYPE, int(mat.min()), int(mat.max())
            )
        )


def parse_morphology(
    output: str,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Extract and validate a single VSR morphology matrix from an LLM response.

    Prefers the last `<solution>...</solution>` (or `<begin>...<end>`) block so
    chain-of-thought reasoning preceding the final tag (e.g. Appendix H `--explain`)
    never interferes with extraction.
    """
    if not output or not isinstance(output, str):
        raise MorphologyParseError("Empty or non-string LLM output.")

    for pattern in _TAG_PATTERNS:
        matches = pattern.findall(output)
        if matches:
            for candidate_block in reversed(matches):
                try:
                    return _parse_single_block(candidate_block, expected_shape=expected_shape)
                except MorphologyParseError:
                    continue

    # Fallback: search for an explicit 2D bracketed array `[[...]]` in untagged output
    bracket_blocks = re.findall(r"\[\s*\[.*?\]\s*\]", output, flags=re.DOTALL)
    for candidate_block in reversed(bracket_blocks):
        try:
            return _parse_single_block(candidate_block, expected_shape=expected_shape)
        except MorphologyParseError:
            continue

    raise MorphologyParseError(
        "No valid morphology found in LLM output: {!r}".format(output[:240])
    )


def parse_multiple_morphologies(
    output: str,
    expected_shape: Tuple[int, int] = (5, 5),
) -> List[np.ndarray]:
    """
    Extract multiple VSR morphology matrices from an LLM response
    (used for inter-task zero-shot proposals in Section 3.4 / Appendix A.4).
    """
    if not output or not isinstance(output, str):
        return []

    results: List[np.ndarray] = []

    # 1. Extract tagged `<solution>...</solution>` or `<begin>...<end>` blocks
    for pattern in _TAG_PATTERNS:
        matches = pattern.findall(output)
        if matches:
            for block in matches:
                try:
                    results.append(_parse_single_block(block, expected_shape=expected_shape))
                except MorphologyParseError:
                    continue
            if results:
                return results

    # 2. Fallback: extract all 2D bracketed matrices `[[...]]`
    for block in re.findall(r"\[\s*\[.*?\]\s*\]", output, flags=re.DOTALL):
        try:
            results.append(_parse_single_block(block, expected_shape=expected_shape))
        except MorphologyParseError:
            continue

    return results


def is_valid_morphology(
    robot: np.ndarray,
    expected_shape: Tuple[int, int] = (5, 5),
) -> bool:
    """
    Check all VSR feasibility constraints (Section 3.2 & Appendix A.2):
      1. Exact 2D grid shape `expected_shape` with integer voxel types in `{0, 1, 2, 3, 4}`.
      2. Non-empty voxels form a single connected component (`is_connected`).
      3. At least one actuator voxel (`3` or `4`) is present (`has_actuator`).
    """
    if not isinstance(robot, np.ndarray) or robot.ndim != 2:
        return False
    if tuple(robot.shape) != tuple(expected_shape):
        return False
    if not np.issubdtype(robot.dtype, np.integer):
        return False
    if robot.size == 0 or int(robot.min()) < MIN_VOXEL_TYPE or int(robot.max()) > MAX_VOXEL_TYPE:
        return False
    if int(np.sum(robot > 0)) == 0:
        return False
    return bool(is_connected(robot) and has_actuator(robot))


def parser(
    output: str,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Backward-compatible alias for `parse_morphology`."""
    return parse_morphology(output, expected_shape=expected_shape)
