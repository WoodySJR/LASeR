"""
Task metadata registry for Evolution Gym (EvoGym v1.0.0) environments.

Grounds LLM-aided morphological evolution and inter-task knowledge transfer
in task-specific objectives and functional guidance (Section 3.2, Section 3.4,
Appendix A, and Appendix B of Song et al., ICLR 2025).
"""

from typing import Dict, List, Optional


class TaskMetadata(object):
    """Structured natural-language metadata for an EvoGym task instance."""

    def __init__(
        self,
        env_name: str,
        short_name: str,
        category: str,
        objective: str,
        transfer_summary: str,
        functional_hint: str,
    ) -> None:
        self.env_name = env_name
        self.short_name = short_name
        self.category = category
        self.objective = objective
        self.transfer_summary = transfer_summary
        self.functional_hint = functional_hint


# Canonical task descriptions aligned with Appendix A, Appendix B, Section 4.1,
# Section 4.2.2, and Appendix M of the ICLR 2025 paper, plus additional EvoGym v1.0.0 tasks.
TASK_REGISTRY: Dict[str, TaskMetadata] = {
    # --- Single-task benchmark suite (Section 4.1 & Appendix B.1-B.4) ---
    "Walker-v0": TaskMetadata(
        env_name="Walker-v0",
        short_name="Walker",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs that can "
            "locomote rightwards as quickly as possible on flat, rigid terrain."
        ),
        transfer_summary=(
            "the robot is required to locomote rightwards as quickly as possible "
            "on rigid flat terrain"
        ),
        functional_hint=(
            "complex functional substructures (such as legs) could be produced "
            "to fulfill fast locomotion"
        ),
    ),
    "Carrier-v0": TaskMetadata(
        env_name="Carrier-v0",
        short_name="Carrier",
        category="manipulation",
        objective=(
            "Your job is to propose robot designs suitable for completing the following task. "
            "A three-voxel wide box is initialized right above the robot, and the robot is "
            "required to keep the box on top of its head stably without letting it slip off, "
            "while locomoting rightwards as quickly as possible."
        ),
        transfer_summary=(
            "the robot is required to catch a three-voxel wide box initialized above it "
            "and carry it rightwards as far and stably as possible without dropping it"
        ),
        functional_hint=(
            "complex functional substructures could be produced to fulfill the purposes "
            "of both carrying and locomoting"
        ),
    ),
    "Pusher-v0": TaskMetadata(
        env_name="Pusher-v0",
        short_name="Pusher",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for completing "
            "the following task. A three-voxel wide box is initialized on the right of the "
            "robot, and the robot is required to push the box rightwards as quickly as "
            "possible, while keeping close to it."
        ),
        transfer_summary=(
            "the robot is required to push a three-voxel wide box initialized in front of it "
            "rightwards as quickly as possible while staying close to the box"
        ),
        functional_hint=(
            "complex functional substructures (such as legs and pushing fronts) could be "
            "produced to fulfill both pushing and locomoting"
        ),
    ),
    "Catcher-v0": TaskMetadata(
        env_name="Catcher-v0",
        short_name="Catcher",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for catching "
            "a fast-moving, rotating box dropped from high above and holding it stably "
            "above the ground without letting it fall."
        ),
        transfer_summary=(
            "the robot is required to approach, catch, and hold a fast-moving and rotating "
            "box dropped from above without letting it fall below a threshold height"
        ),
        functional_hint=(
            "complex functional substructures (such as wide, cushioned upper receptacles "
            "and agile lower supports) could be produced to catch and hold the falling box"
        ),
    ),
    # --- Inter-task knowledge transfer benchmark suite (Section 4.2.2, Appendix B.5-B.6, Appendix M) ---
    "BridgeWalker-v0": TaskMetadata(
        env_name="BridgeWalker-v0",
        short_name="BridgeWalker",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for walking "
            "rightwards as far and quickly as possible on a soft, deformable rope-bridge."
        ),
        transfer_summary=(
            "the robot is required to locomote rightwards as quickly as possible "
            "on a soft rope-bridge rather than rigid flat terrain"
        ),
        functional_hint=(
            "complex functional substructures could be produced to maintain balance "
            "and effective locomotion on a compliant, deforming surface"
        ),
    ),
    "UpStepper-v0": TaskMetadata(
        env_name="UpStepper-v0",
        short_name="UpStepper",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for climbing "
            "up stairs of varying lengths rightwards as quickly as possible without "
            "tipping over."
        ),
        transfer_summary=(
            "the robot is required to mount and climb stairs of varying lengths rightwards "
            "as quickly as possible without rotating excessively or tipping over"
        ),
        functional_hint=(
            "complex functional substructures (such as climbing limbs and balanced bases) "
            "could be produced to ascend steps while preventing excessive rotation"
        ),
    ),
    "Jumper-v0": TaskMetadata(
        env_name="Jumper-v0",
        short_name="Jumper",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for jumping "
            "vertically as high as possible on flat terrain."
        ),
        transfer_summary=(
            "the robot is required to jump vertically as high as possible on flat terrain"
        ),
        functional_hint=(
            "complex functional substructures (such as spring-like vertical actuators "
            "and stable launch bases) could be produced to maximize vertical jumping height"
        ),
    ),
    # --- Extended EvoGym v1.0.0 task support ---
    "Carrier-v1": TaskMetadata(
        env_name="Carrier-v1",
        short_name="Carrier-v1",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for carrying "
            "a box initialized above the robot rightwards to a table and placing the box "
            "onto the table."
        ),
        transfer_summary=(
            "the robot is required to carry a box rightwards to a table and place the box "
            "on top of the table"
        ),
        functional_hint=(
            "complex functional substructures could be produced to carry, elevate, "
            "and place the box onto the target platform"
        ),
    ),
    "Pusher-v1": TaskMetadata(
        env_name="Pusher-v1",
        short_name="Pusher-v1",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for pushing "
            "or pulling a box initialized behind the robot rightwards as far as possible."
        ),
        transfer_summary=(
            "the robot is required to move a box initialized behind it rightwards as far as possible"
        ),
        functional_hint=(
            "complex functional substructures could be produced to hook, manipulate, and propel the box"
        ),
    ),
    "Thrower-v0": TaskMetadata(
        env_name="Thrower-v0",
        short_name="Thrower",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for throwing "
            "a box initialized on top of the robot rightwards as far as possible."
        ),
        transfer_summary=(
            "the robot is required to throw a box initialized on top of it rightwards as far as possible"
        ),
        functional_hint=(
            "complex functional substructures (such as catapult-like arms) could be produced "
            "to launch the box rightwards"
        ),
    ),
    "Lifter-v0": TaskMetadata(
        env_name="Lifter-v0",
        short_name="Lifter",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for lifting "
            "a box from a shaft below up onto the surface."
        ),
        transfer_summary=(
            "the robot is required to lift a box out of a pit onto the upper surface"
        ),
        functional_hint=(
            "complex functional substructures (such as grasping and lifting limbs) could be produced"
        ),
    ),
    "Climber-v0": TaskMetadata(
        env_name="Climber-v0",
        short_name="Climber",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for climbing "
            "upwards as high as possible through a flat, vertical channel."
        ),
        transfer_summary=(
            "the robot is required to climb vertically upwards as high as possible inside a narrow channel"
        ),
        functional_hint=(
            "complex functional substructures could be produced to brace against walls and climb upwards"
        ),
    ),
    "Climber-v1": TaskMetadata(
        env_name="Climber-v1",
        short_name="Climber-v1",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for climbing "
            "upwards as high as possible through a vertical channel with mixed rigid and soft walls."
        ),
        transfer_summary=(
            "the robot is required to climb upwards through a vertical channel with compliant walls"
        ),
        functional_hint=(
            "complex functional substructures could be produced to brace against mixed-rigidity walls"
        ),
    ),
    "DownStepper-v0": TaskMetadata(
        env_name="DownStepper-v0",
        short_name="DownStepper",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for descending "
            "stairs of varying lengths rightwards as quickly as possible without tipping over."
        ),
        transfer_summary=(
            "the robot is required to descend stairs of varying lengths rightwards without tipping over"
        ),
        functional_hint=(
            "complex functional substructures could be produced to absorb landings and maintain balance"
        ),
    ),
    "PlatformJumper-v0": TaskMetadata(
        env_name="PlatformJumper-v0",
        short_name="PlatformJumper",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for traversing "
            "a series of floating platforms at different heights without falling."
        ),
        transfer_summary=(
            "the robot is required to jump across floating platforms of varying heights rightwards"
        ),
        functional_hint=(
            "complex functional substructures could be produced for both forward locomotion and jumping"
        ),
    ),
    "ObstacleTraverser-v0": TaskMetadata(
        env_name="ObstacleTraverser-v0",
        short_name="ObstacleTraverser",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for walking "
            "rightwards as far as possible across uneven, bumpy terrain."
        ),
        transfer_summary=(
            "the robot is required to traverse uneven, bumpy terrain rightwards without flipping"
        ),
        functional_hint=(
            "complex functional substructures could be produced to step over obstacles stably"
        ),
    ),
    "ObstacleTraverser-v1": TaskMetadata(
        env_name="ObstacleTraverser-v1",
        short_name="ObstacleTraverser-v1",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for traversing "
            "steeply uneven obstacle terrain rightwards without flipping."
        ),
        transfer_summary=(
            "the robot is required to traverse severely uneven terrain rightwards"
        ),
        functional_hint=(
            "complex functional substructures could be produced to climb over steep obstacles"
        ),
    ),
    "BidirectionalWalker-v0": TaskMetadata(
        env_name="BidirectionalWalker-v0",
        short_name="BidirectionalWalker",
        category="locomotion",
        objective=(
            "Your job is to propose high-performing robot designs suitable for walking "
            "rapidly towards changing goal positions in both leftward and rightward directions."
        ),
        transfer_summary=(
            "the robot is required to locomote agilely in both leftward and rightward directions"
        ),
        functional_hint=(
            "complex functional substructures could be produced for agile bidirectional locomotion"
        ),
    ),
    "BeamToppler-v0": TaskMetadata(
        env_name="BeamToppler-v0",
        short_name="BeamToppler",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for knocking "
            "over a vertical beam standing on pedestals overhead."
        ),
        transfer_summary=(
            "the robot is required to pass underneath and topple a beam resting on pedestals"
        ),
        functional_hint=(
            "complex functional substructures could be produced to reach upwards and topple the beam"
        ),
    ),
    "BeamSlider-v0": TaskMetadata(
        env_name="BeamSlider-v0",
        short_name="BeamSlider",
        category="manipulation",
        objective=(
            "Your job is to propose high-performing robot designs suitable for sliding "
            "a horizontal beam overhead along rollers from beneath."
        ),
        transfer_summary=(
            "the robot is required to push and slide a horizontal overhead beam across rollers"
        ),
        functional_hint=(
            "complex functional substructures could be produced to contact and propel the overhead beam"
        ),
    ),
}


def get_task_metadata(
    env_name: str,
    custom_objective: Optional[str] = None,
) -> TaskMetadata:
    """
    Retrieve task metadata for `env_name`.

    If `custom_objective` is provided, overrides the task objective string.
    For unlisted custom EvoGym environments, returns a sensible generic fallback
    rather than silently reusing another task's description.
    """
    if env_name in TASK_REGISTRY:
        base = TASK_REGISTRY[env_name]
        if custom_objective is None:
            return base
        return TaskMetadata(
            env_name=base.env_name,
            short_name=base.short_name,
            category=base.category,
            objective=custom_objective,
            transfer_summary=custom_objective,
            functional_hint=base.functional_hint,
        )

    short_name = env_name.split("-")[0]
    objective = custom_objective or (
        "Your job is to propose high-performing robot designs suitable for "
        "maximizing cumulative episode reward in the '{}' task.".format(env_name)
    )
    return TaskMetadata(
        env_name=env_name,
        short_name=short_name,
        category="custom",
        objective=objective,
        transfer_summary="the robot is required to maximize task reward in '{}'".format(
            env_name
        ),
        functional_hint="complex functional substructures (such as legs or actuators) could be produced",
    )


def list_supported_tasks() -> List[str]:
    """Return sorted list of built-in EvoGym task names."""
    return sorted(TASK_REGISTRY.keys())
