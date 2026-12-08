from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


ALL_OPTIMIZERS = "all"

SPACS = "spacs"
GREEDY = "greedy"
FIPSPO_SA = "fipspo_sa"
FIPSPO_SEQ_SA = "fipspo_seq_sa"
FIPSPO_SEQ_TI = "fipspo_seq_ti"
FIPSPO_TI = "fipspo_ti"
FIPSPO_ST = "fipspo_st"
FIPSPO_SEQ_ST = "fipspo_seq_st"
JOPSPO_C = "jopspo_c"
JOPSPO_D = "jopspo_d"
JOPSPO_SEQ_C = "jopspo_seq_c"
JOPSPO_SEQ_D = "jopspo_seq_d"

BASELINE_IDS = (SPACS, GREEDY)
SELECTABLE_OPTIMIZER_IDS = (
    FIPSPO_SA,
    FIPSPO_SEQ_SA,
    FIPSPO_TI,
    FIPSPO_SEQ_TI,
    FIPSPO_ST,
    FIPSPO_SEQ_ST,
    JOPSPO_C,
    JOPSPO_D,
    JOPSPO_SEQ_C,
    JOPSPO_SEQ_D,
)


@dataclass(frozen=True)
class OptimizerName:
    id: str
    display_label: str
    formal_name: str
    class_name: str | None = None
    aliases: tuple[str, ...] = ()


OPTIMIZER_NAMES = {
    SPACS: OptimizerName(
        id=SPACS,
        display_label="SPaCS",
        formal_name="Shortest-Path Constant-Speed Baseline Controller",
        class_name="ShortestPathConstantSpeedController",
        aliases=(
            "SPaCS baseline",
            "shortest-path constant-speed",
        ),
    ),
    GREEDY: OptimizerName(
        id=GREEDY,
        display_label="Greedy",
        formal_name="Greedy Energy-Dispatch Controller",
        class_name="GreedyEnergyDispatchController",
    ),
    FIPSPO_SA: OptimizerName(
        id=FIPSPO_SA,
        display_label="FiPSPo-SA",
        formal_name=(
            "Fixed-Path Speed-Power Optimization with Spatially Averaged "
            "Environmental Conditions"
        ),
        class_name="FixedPathSpatiallyAveragedSpeedPowerOptimizer",
        aliases=(
            "FiPSPo SA",
            "FiPSe-SA",
            "FiPSe SA",
            "fipse_sa",
            "FiPSe-PA",
            "FiPSe PA",
            "fipse_pa",
        ),
    ),
    FIPSPO_SEQ_SA: OptimizerName(
        id=FIPSPO_SEQ_SA,
        display_label="FiPSPo-Seq-SA",
        formal_name=(
            "Fixed-Path Sequential Speed and Power Optimization with Spatially Averaged "
            "Environmental Conditions"
        ),
        class_name="FixedPathSequentialSpatiallyAveragedSpeedPowerOptimizer",
    ),
    FIPSPO_TI: OptimizerName(
        id=FIPSPO_TI,
        display_label="FiPSPo-TI",
        formal_name="Fixed-Path Speed-Power Optimization, Trajectory-Indexed Environment",
        class_name="FixedPathTrajectoryIndexedSpeedPowerOptimizer",
        aliases=("FiPSPo TI", "FiPSe-TI", "FiPSe TI", "fipse_ti"),
    ),
    FIPSPO_SEQ_TI: OptimizerName(
        id=FIPSPO_SEQ_TI,
        display_label="FiPSPo-Seq-TI",
        formal_name="Fixed-Path Sequential Speed and Power Optimization, Trajectory-Indexed Environment",
        class_name="FixedPathSequentialTrajectoryIndexedSpeedPowerOptimizer",
    ),
    FIPSPO_ST: OptimizerName(
        id=FIPSPO_ST,
        display_label="FiPSPo-ST",
        formal_name="Fixed-Path Speed-Power Optimization, Space-Time Environment",
        class_name="FixedPathSpaceTimeSpeedPowerOptimizer",
        aliases=("FiPSPo ST", "FiPSe-ST", "FiPSe ST", "fipse_st"),
    ),
    FIPSPO_SEQ_ST: OptimizerName(
        id=FIPSPO_SEQ_ST,
        display_label="FiPSPo-Seq-ST",
        formal_name="Fixed-Path Sequential Speed and Power Optimization, Space-Time Environment",
        class_name="FixedPathSequentialSpaceTimeSpeedPowerOptimizer",
    ),
    JOPSPO_C: OptimizerName(
        id=JOPSPO_C,
        display_label="JoPSPo-C",
        formal_name="Joint Path-Speed-Power Optimization, Continuous-Speed",
        class_name="JointPathContinuousSpeedPowerOptimizer",
        aliases=("JoPSPo C", "JoPSe-C", "JoPSe C", "jopse_c"),
    ),
    JOPSPO_D: OptimizerName(
        id=JOPSPO_D,
        display_label="JoPSPo-D",
        formal_name="Joint Path-Speed-Power Optimization, Discrete-Speed",
        class_name="JointPathDiscreteSpeedPowerOptimizer",
        aliases=("JoPSPo D", "JoPSe-D", "JoPSe D", "jopse_d"),
    ),
    JOPSPO_SEQ_C: OptimizerName(
        id=JOPSPO_SEQ_C,
        display_label="JoPSPo-Seq-C",
        formal_name="Joint Path-Speed Optimization with Sequential Power Dispatch, Continuous-Speed",
        class_name="JointPathSequentialContinuousSpeedPowerOptimizer",
    ),
    JOPSPO_SEQ_D: OptimizerName(
        id=JOPSPO_SEQ_D,
        display_label="JoPSPo-Seq-D",
        formal_name="Joint Path-Speed Optimization with Sequential Power Dispatch, Discrete-Speed",
        class_name="JointPathSequentialDiscreteSpeedPowerOptimizer",
    ),
}


def optimizer_lookup_key(value: object) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _build_alias_index() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for optimizer_id, spec in OPTIMIZER_NAMES.items():
        for value in (optimizer_id, spec.display_label, spec.formal_name, spec.class_name):
            if value:
                aliases[optimizer_lookup_key(value)] = optimizer_id
        for alias in spec.aliases:
            aliases[optimizer_lookup_key(alias)] = optimizer_id
    return aliases


_ALIAS_TO_ID = _build_alias_index()


def normalize_optimizer_id(
    value: object,
    *,
    allowed_ids: Iterable[str] | None = None,
    allow_all: bool = False,
) -> str:
    key = optimizer_lookup_key(value)
    if allow_all and key == optimizer_lookup_key(ALL_OPTIMIZERS):
        return ALL_OPTIMIZERS

    try:
        optimizer_id = _ALIAS_TO_ID[key]
    except KeyError as exc:
        raise ValueError(f"unknown optimizer name: {value}") from exc

    if allowed_ids is not None:
        allowed = set(allowed_ids)
        if optimizer_id not in allowed:
            raise ValueError(f"optimizer {value!r} is not selectable here")

    return optimizer_id


def optimizer_display_label(optimizer_id: str) -> str:
    return OPTIMIZER_NAMES[optimizer_id].display_label


def optimizer_formal_name(optimizer_id: str) -> str:
    return OPTIMIZER_NAMES[optimizer_id].formal_name


def optimizer_choice_text(
    *,
    allowed_ids: Iterable[str] = SELECTABLE_OPTIMIZER_IDS,
    include_all: bool = True,
) -> str:
    choices = [*allowed_ids]
    if include_all:
        choices.append(ALL_OPTIMIZERS)
    return ", ".join(choices)


def canonicalize_optimizer_label(value: object) -> str:
    try:
        return optimizer_display_label(normalize_optimizer_id(value))
    except ValueError:
        return str(value)
