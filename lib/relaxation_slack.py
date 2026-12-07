from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from cvxpy.constraints import Inequality

from lib.optimizer_names import JOPSPO_D


_UNITS = {
    "ground_leg_distance": "km",
    "water_leg_distance": "km",
    "ground_speed": "m/s",
    "through_water_speed": "m/s",
    "mean_through_water_speed": "m/s",
    "wind_resistance": "MN",
    "calm_water_resistance": "MN",
    "total_resistance": "MN",
    "propulsion_power": "MW",
    "generator_cost": "$/h",
}
_TIMESTEP_DISTANCE_CONSTRAINTS = {"ground_leg_distance", "water_leg_distance"}
_SOLVE_FIELDS = ("optimizer", "iteration", "stage", "solver_status")
_LOCATION_FIELDS = ("timestep", "leg", "generator", "slot", "branch")
_WORST_LOCATION_FIELDS = ("run", *_SOLVE_FIELDS, *_LOCATION_FIELDS, "sample_file")
_SAMPLE_FIELDS = (
    "constraint", "unit", *_SOLVE_FIELDS, *_LOCATION_FIELDS, "value", "bound", "slack",
    "relative_slack", "relative_slack_numerator", "relative_bound", "relative_scope",
)
_SUMMARY_FIELDS = (
    "constraint", "unit", "samples", "min_slack", "max_slack", "max_abs_slack", "worst_slack",
    *(f"worst_{field}" for field in _WORST_LOCATION_FIELDS),
    "relative_scope", "relative_samples", "min_relative_slack", "max_relative_slack", "max_abs_relative_slack",
    "worst_relative_slack", "slack_at_worst_relative", "bound_at_worst_relative",
    *(f"worst_relative_{field}" for field in _WORST_LOCATION_FIELDS),
)


def _with_relative_slack(samples):
    distance_steps = defaultdict(dict)
    for sample in samples:
        if sample["constraint"] in _TIMESTEP_DISTANCE_CONSTRAINTS:
            key = (sample["constraint"], sample["timestep"])
            distance_steps[key][int(sample["leg"])] = sample
    distance_totals = {
        key: (sum(float(leg["slack"]) for leg in legs.values()), sum(float(leg["bound"]) for leg in legs.values()))
        for key, legs in distance_steps.items()
        if legs.keys() == {0, 1}
    }

    for sample in samples:
        if sample["constraint"] in _TIMESTEP_DISTANCE_CONSTRAINTS:
            slack, bound = distance_totals.get((sample["constraint"], sample["timestep"]), (None, None))
            scope = "timestep"
        else:
            slack, bound = float(sample["slack"]), float(sample["bound"])
            scope = "constraint"
        yield {
            **sample,
            "relative_slack": slack / abs(bound) if bound else None,
            "relative_slack_numerator": slack,
            "relative_bound": bound,
            "relative_scope": scope,
        }


@dataclass
class _Relaxation:
    name: str
    constraint: Inequality
    location: dict[str, int | str]
    axes: tuple[str, ...]
    inactive: object | None
    slot_timestep_index: np.ndarray | None


class RelaxationConstraints(list):
    """Keep the original inequality objects used to formulate the problem."""

    def __init__(self):
        super().__init__()
        self._relaxations = []

    def add_relaxation(self, name, constraint, *, axes=(), inactive=None, slot_timestep_index=None, **location):
        self.append(constraint)
        self._relaxations.append(_Relaxation(name, constraint, location, axes, inactive, slot_timestep_index))

    def slack_samples(self, interval_sail_fraction):
        sailing = np.asarray(interval_sail_fraction, dtype=float) > 0.0
        samples = []
        for relaxation in self._relaxations:
            # A selected branch has a zero deactivation expression. Solver
            # integrality tolerances can make that value slightly nonzero.
            if relaxation.inactive is not None and float(relaxation.inactive.value) >= 0.5:
                continue
            lower, upper = relaxation.constraint.args  # CVXPY stores lower <= upper.
            bound, value = np.broadcast_arrays(lower.value, upper.value)
            for index in np.ndindex(value.shape):
                location = {**relaxation.location, **dict(zip(relaxation.axes, index))}
                if relaxation.slot_timestep_index is not None:
                    location["timestep"] = int(relaxation.slot_timestep_index[location["slot"]])
                if not sailing[location["timestep"]]:
                    continue
                solved_value = float(value[index])
                bound_value = float(bound[index])
                slack = solved_value - bound_value
                samples.append({
                    "constraint": relaxation.name,
                    "unit": _UNITS[relaxation.name],
                    **location,
                    "value": solved_value,
                    "bound": bound_value,
                    "slack": slack,
                })
        return _with_relative_slack(samples)

    def report(self, runner, stage, solver_status, *, interval_sail_fraction):
        recorder = getattr(runner, "relaxation_slack_recorder", None)
        if recorder is not None:
            recorder(stage, solver_status, self.slack_samples(interval_sail_fraction))


def _write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


class RelaxationSlackReport:
    def __init__(self, directory: Path):
        self.directory = directory

    def attach(self, runner, optimizer, *, iteration=1):
        runner.relaxation_slack_recorder = partial(self._record, optimizer, iteration)

    def _record(self, optimizer, iteration, stage, solver_status, samples):
        solve = dict(optimizer=optimizer, iteration=iteration, stage=stage, solver_status=solver_status)
        path = self.directory / "samples" / optimizer / f"{iteration:03d}_{stage}.csv"
        _write_csv(path, _SAMPLE_FIELDS, ({**solve, **sample} for sample in samples))
        self.write_summary()

    def write_summary(self, *, sample_directories=None):
        directories = (self.directory,) if sample_directories is None else sample_directories
        samples_by_constraint = defaultdict(list)
        for directory in dict.fromkeys(directories):
            for path in sorted((directory / "samples").glob("*/*.csv")):
                source = path.relative_to(directory).as_posix()
                samples = []
                with path.open(encoding="utf-8", newline="") as stream:
                    for sample in csv.DictReader(stream):
                        # Older runs recorded the JoPSPo-D distance auxiliary.
                        if sample["constraint"] == "ground_leg_distance" and sample["optimizer"] == JOPSPO_D:
                            continue
                        sample["slack"] = float(sample["slack"])
                        sample["bound"] = float(sample["bound"])
                        samples.append(sample)
                for sample in _with_relative_slack(samples):
                    samples_by_constraint[sample["constraint"]].append((sample, directory.parent.name, source))

        summary = []
        for constraint, unit in _UNITS.items():
            samples = samples_by_constraint[constraint]
            if not samples:
                continue
            worst, run, source = max(samples, key=lambda item: abs(item[0]["slack"]))
            timestep_relative = constraint in _TIMESTEP_DISTANCE_CONSTRAINTS
            relative_samples = [
                item for item in samples
                if item[0]["relative_slack"] is not None and (not timestep_relative or item[0]["leg"] == "0")
            ]
            row = {
                "constraint": constraint,
                "unit": unit,
                "samples": len(samples),
                "min_slack": min(sample["slack"] for sample, _, _ in samples),
                "max_slack": max(sample["slack"] for sample, _, _ in samples),
                "max_abs_slack": abs(worst["slack"]),
                "worst_slack": worst["slack"],
                "worst_run": run,
                **{f"worst_{field}": worst[field] for field in (*_SOLVE_FIELDS, *_LOCATION_FIELDS)},
                "worst_sample_file": source,
                "relative_scope": "timestep" if timestep_relative else "constraint",
                "relative_samples": len(relative_samples),
            }
            if relative_samples:
                worst_relative, run, source = max(relative_samples, key=lambda item: abs(item[0]["relative_slack"]))
                ratios = [sample["relative_slack"] for sample, _, _ in relative_samples]
                row.update({
                    "min_relative_slack": min(ratios),
                    "max_relative_slack": max(ratios),
                    "max_abs_relative_slack": abs(worst_relative["relative_slack"]),
                    "worst_relative_slack": worst_relative["relative_slack"],
                    "slack_at_worst_relative": worst_relative["relative_slack_numerator"],
                    "bound_at_worst_relative": worst_relative["relative_bound"],
                    "worst_relative_run": run,
                    **{f"worst_relative_{field}": worst_relative[field] for field in (*_SOLVE_FIELDS, *_LOCATION_FIELDS)},
                    "worst_relative_leg": "" if timestep_relative else worst_relative["leg"],
                    "worst_relative_sample_file": source,
                })
            summary.append(row)
        _write_csv(self.directory / "summary.csv", _SUMMARY_FIELDS, summary)
        return summary
