import csv
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from lib.relaxation_slack import RelaxationConstraints, RelaxationSlackReport
from optimize import _write_batch_slack_summary


def test_slack_reads_the_selected_inequality_at_solved_values():
    constraints = RelaxationConstraints()
    resistance = cp.Variable()
    speed = cp.Variable()
    active = cp.Parameter(value=0)
    inactive = cp.Parameter(value=1)
    constraints.extend([resistance == 7, speed == 2])
    constraints.add_relaxation(
        "wind_resistance", resistance >= cp.square(speed) - 100 * active,
        inactive=active, branch="selected", timestep=2,
    )
    constraints.add_relaxation(
        "wind_resistance", resistance >= 1 - 100 * inactive,
        inactive=inactive, branch="disabled", timestep=2,
    )
    constraints.add_relaxation("ground_speed", speed >= 0, timestep=0)
    cp.Problem(cp.Minimize(resistance), constraints).solve(solver=cp.CLARABEL)

    sample, = constraints.slack_samples([0, 1, 1])
    assert sample["branch"] == "selected"
    assert sample["value"] == pytest.approx(7)
    assert sample["bound"] == pytest.approx(4)
    assert sample["slack"] == pytest.approx(3)
    assert sample["relative_slack"] == pytest.approx(0.75)


def test_report_keeps_signed_residuals_and_all_solved_stages(tmp_path):
    report = RelaxationSlackReport(tmp_path)
    runner = SimpleNamespace()
    report.attach(runner, "sequential", iteration=2)
    sailing = [0.0, 1.0, 0.25, 0.0]

    speed = cp.Variable(4)
    speed.value = np.array([20.0, 2.0, 1.0, 20.0])
    speed_constraints = RelaxationConstraints()
    speed_constraints.add_relaxation("through_water_speed", speed >= [1.0, 1.0, 3.0, 1.0], axes=("timestep",))
    speed_constraints.report(runner, "speed", cp.OPTIMAL_INACCURATE, interval_sail_fraction=sailing)

    gen_cost = cp.Variable((1, 8))
    gen_cost.value = np.array([[50.0, 60.0, 5.0, 3.0, 2.0, 2.0, 70.0, 80.0]])
    dispatch_constraints = RelaxationConstraints()
    dispatch_constraints.add_relaxation(
        "generator_cost", gen_cost >= 1, axes=("generator", "slot"),
        slot_timestep_index=np.repeat(np.arange(4), 2),
    )
    dispatch_constraints.report(runner, "dispatch", cp.OPTIMAL, interval_sail_fraction=sailing)

    # Reopening the same run and replacing a solve should preserve the other stage.
    resumed = RelaxationSlackReport(tmp_path)
    resumed.attach(runner, "sequential", iteration=2)
    gen_cost.value = np.array([[50.0, 60.0, 4.0, 3.0, 2.0, 2.0, 70.0, 80.0]])
    dispatch_constraints.report(runner, "dispatch", cp.OPTIMAL, interval_sail_fraction=sailing)

    with (tmp_path / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["constraint"]: row for row in csv.DictReader(stream)}
    speed_summary = rows["through_water_speed"]
    assert speed_summary["worst_slack"] == "-2.0"
    assert speed_summary["max_slack"] == "1.0"
    assert speed_summary["worst_timestep"] == "2"
    assert speed_summary["samples"] == "2"
    assert speed_summary["worst_stage"] == "speed"
    assert speed_summary["min_relative_slack"] == str(-2.0 / 3.0)
    assert speed_summary["worst_relative_timestep"] == "1"
    cost_summary = rows["generator_cost"]
    assert cost_summary["max_abs_slack"] == "3.0"
    assert cost_summary["samples"] == "4"
    assert cost_summary["worst_timestep"] == "1"
    assert cost_summary["worst_slot"] == "2"
    assert cost_summary["worst_iteration"] == "2"
    assert cost_summary["worst_stage"] == "dispatch"


def test_relative_and_absolute_worst_samples_use_separate_locations(tmp_path):
    constraints = RelaxationConstraints()
    wind = cp.Variable(3)
    wind.value = np.array([200.0, 2.0, 1e-8])
    constraints.add_relaxation("wind_resistance", wind >= [100.0, -1.0, 0.0], axes=("timestep",))
    constraints.add_relaxation("total_resistance", wind[2] >= 0.0, timestep=2)
    runner = SimpleNamespace()
    RelaxationSlackReport(tmp_path).attach(runner, "jopspo_d")
    constraints.report(runner, "joint", cp.OPTIMAL, interval_sail_fraction=[1, 1, 1])

    with (tmp_path / "samples/jopspo_d/001_joint.csv").open(newline="", encoding="utf-8") as stream:
        wind_samples = [row for row in csv.DictReader(stream) if row["constraint"] == "wind_resistance"]
    assert [row["relative_slack"] for row in wind_samples] == ["1.0", "3.0", ""]
    assert wind_samples[2]["slack"] == "1e-08"

    with (tmp_path / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["constraint"]: row for row in csv.DictReader(stream)}
    wind_summary = rows["wind_resistance"]
    assert wind_summary["max_abs_slack"] == "100.0"
    assert wind_summary["worst_timestep"] == "0"
    assert wind_summary["relative_samples"] == "2"
    assert wind_summary["max_abs_relative_slack"] == "3.0"
    assert wind_summary["worst_relative_timestep"] == "1"
    assert wind_summary["bound_at_worst_relative"] == "-1.0"
    assert wind_summary["slack_at_worst_relative"] == "3.0"
    assert rows["total_resistance"]["worst_slack"] == "1e-08"
    assert rows["total_resistance"]["relative_samples"] == "0"
    assert rows["total_resistance"]["worst_relative_slack"] == ""


@pytest.mark.parametrize("metric", ["ground_leg_distance", "water_leg_distance"])
def test_distance_relative_slack_uses_both_legs_of_the_timestep(tmp_path, metric):
    distance = cp.Variable((3, 2))
    distance.value = np.array([[102.0, 0.3], [26.0, 26.0], [10.0, 0.0]])
    constraints = RelaxationConstraints()
    for timestep, bounds in enumerate([[100.0, 0.1], [25.0, 25.0], [10.0]]):
        for leg, bound in enumerate(bounds):
            constraints.add_relaxation(metric, distance[timestep, leg] >= bound, timestep=timestep, leg=leg)
    runner = SimpleNamespace()
    RelaxationSlackReport(tmp_path).attach(runner, "jopspo_c")
    constraints.report(runner, "joint", cp.OPTIMAL, interval_sail_fraction=[1, 1, 1])

    with (tmp_path / "samples/jopspo_c/001_joint.csv").open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    assert [float(row["relative_slack"]) for row in samples[:4]] == pytest.approx([2.2 / 100.1] * 2 + [0.04] * 2)
    assert [row["relative_scope"] for row in samples] == ["timestep"] * 5
    assert samples[1]["relative_bound"] == "100.1"
    assert samples[4]["relative_slack"] == ""

    with (tmp_path / "summary.csv").open(newline="", encoding="utf-8") as stream:
        row, = csv.DictReader(stream)
    assert row["samples"] == "5"
    assert row["max_abs_slack"] == "2.0"
    assert row["worst_timestep"] == "0"
    assert row["worst_leg"] == "0"
    assert row["relative_samples"] == "2"
    assert row["worst_relative_slack"] == "0.04"
    assert row["worst_relative_timestep"] == "1"
    assert row["worst_relative_leg"] == ""
    assert row["bound_at_worst_relative"] == "50.0"
    assert row["slack_at_worst_relative"] == "2.0"


def test_batch_summary_highlights_the_worst_run_for_each_constraint(tmp_path):
    value = cp.Variable()
    constraints = RelaxationConstraints()
    constraints.add_relaxation("ground_leg_distance", value >= 10, timestep=2, leg=0)
    constraints.add_relaxation("ground_leg_distance", value >= 10, timestep=2, leg=1)
    scenarios = {}
    for scenario, solved_value in (("january", 11.0), ("july", 14.0)):
        run = tmp_path / scenario
        scenarios[scenario] = {"run_dir": str(run)}
        runner = SimpleNamespace()
        RelaxationSlackReport(run / "relaxation_slack").attach(runner, "jopspo_c")
        value.value = solved_value
        constraints.report(runner, "joint", cp.OPTIMAL, interval_sail_fraction=[0, 0, 1])

    # Simulate an older JoPSPo-D sample with a larger auxiliary distance slack.
    legacy = RelaxationSlackReport(tmp_path / "january" / "relaxation_slack")
    legacy.attach(runner, "jopspo_d")
    value.value = 20.0
    constraints.report(runner, "joint", cp.OPTIMAL, interval_sail_fraction=[0, 0, 1])

    legacy_samples = tmp_path / "july/relaxation_slack/samples/jopspo_c/001_joint.csv"
    with legacy_samples.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        legacy_fields = [field for field in reader.fieldnames if not field.startswith("relative_")]
    with legacy_samples.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=legacy_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    batch = tmp_path / "batch"
    _write_batch_slack_summary(batch, scenarios)
    with (batch / "relaxation_slack" / "summary.csv").open(newline="", encoding="utf-8") as stream:
        row, = csv.DictReader(stream)
    assert row["samples"] == "4"
    assert row["worst_slack"] == "4.0"
    assert row["worst_run"] == "july"
    assert row["worst_leg"] == "0"
    assert row["relative_samples"] == "2"
    assert row["worst_relative_slack"] == "0.4"
    assert row["worst_relative_run"] == "july"
