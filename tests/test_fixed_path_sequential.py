from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from lib import optimizers


@pytest.fixture
def fixed_path_options(monkeypatch):
    def set_weather(runner, reference_path_distance=None):
        runner.sampled_course_angle = np.zeros(2)
        runner.sampled_current_x = np.zeros(2)
        runner.sampled_current_y = np.zeros(2)
        runner.sampled_irradiance = np.array([0.0, 4.0])
        runner.wind_model_ts = SimpleNamespace(big_m_resistance=10, thrust_coeffs=np.zeros((1, 2, 5)))

    monkeypatch.setattr(optimizers.FixedPathTrajectoryIndexedSpeedPowerOptimizer, "_precompute_timesampled_weather_models", set_weather)
    monkeypatch.setattr(optimizers, "classify_timesteps", lambda itinerary: (
        np.array([0, 1, 0]), np.array([0, -1, 1]), np.ones(2),
    ))
    monkeypatch.setattr(optimizers, "solve_with_logging", lambda problem, **kwargs: problem.solve(solver=cp.CLARABEL))
    monkeypatch.setattr(optimizers, "record_optimizer_debug", lambda *args: None)

    return dict(
        wind_model=None,
        propulsion_model=SimpleNamespace(
            power_coeffs=[0, 0, 0, 0, 0, 4, 0],
            constraint_params=[0, -10],
            min_ua=0, max_ua=10, min_thrust=0, max_thrust=10,
        ),
        calm_model=SimpleNamespace(res_coeffs=np.zeros(5)),
        generator_models=[SimpleNamespace()],
        map=SimpleNamespace(nb_sets=1),
        itinerary=SimpleNamespace(nb_timesteps=2, timestep_dt_h=[0.5, 1.5], soc_f=0, fuel_price=1),
        states=SimpleNamespace(timesteps_completed=0, soc=0),
        weather=SimpleNamespace(),
        ship=SimpleNamespace(
            info=SimpleNamespace(max_speed=10),
            propulsion=SimpleNamespace(nb_propellers=1, max_pow=4, wake_fraction=0),
            solarPanels=SimpleNamespace(area=1, efficiency=1),
            battery=SimpleNamespace(capacity=0, max_charge_pow=0, max_discharge_pow=0, leak=1, charge_eff=1, discharge_eff=1),
            generators=[SimpleNamespace(max_power=4, min_power=0, fuel_intercept=0, fuel_linear=1, fuel_quadratic=0)],
        ),
        ref_speed=5,
        waypoints=np.array([[0.0, 0.0], [36.0, 0.0]]),
        path_set_ids=[0],
    )


def test_sequential_dispatch_keeps_the_energy_minimizing_speed(fixed_path_options):
    sequential = optimizers.FixedPathSequentialSpatiallyAveragedSpeedPowerOptimizer(**fixed_path_options)
    joint = optimizers.FixedPathSpatiallyAveragedSpeedPowerOptimizer(**fixed_path_options)

    assert sequential.optimize()
    assert joint.optimize()
    np.testing.assert_allclose(sequential.sol.speed_mag, [5.0, 5.0], atol=1e-3)
    np.testing.assert_allclose(sequential.sol.prop_power, [1.0, 1.0], atol=1e-3)
    np.testing.assert_allclose(sequential.sol.path_distance, [0.0, 9.0, 36.0], atol=1e-3)
    assert sequential.sol.propulsion_energy_mwh == pytest.approx(2.0, abs=1e-5)
    assert sequential.sol.estimated_cost == pytest.approx(0.5, abs=1e-4)
    assert joint.sol.speed_mag[0] < 1.0
    assert joint.sol.propulsion_energy_mwh > sequential.sol.propulsion_energy_mwh
    assert joint.sol.estimated_cost < sequential.sol.estimated_cost


def test_sequential_reports_dispatch_failure_at_fixed_speed(fixed_path_options):
    fixed_path_options["ship"].generators[0].max_power = 0.5
    sequential = optimizers.FixedPathSequentialSpatiallyAveragedSpeedPowerOptimizer(**fixed_path_options)
    joint = optimizers.FixedPathSpatiallyAveragedSpeedPowerOptimizer(**fixed_path_options)

    assert joint.optimize()
    assert not sequential.optimize()
    assert sequential.sol is None
    assert sequential.failure_reason == "dispatch_stage:solver_status:infeasible"
    assert sequential.optimizer_propulsion_energy_mwh == pytest.approx(2.0, abs=1e-5)


@pytest.mark.parametrize("last_iteration_fails", [False, True])
def test_trajectory_indexed_sequential_dispatches_once_on_the_best_speed(
    monkeypatch, fixed_path_options, last_iteration_fails,
):
    references = []
    stages = []
    report_iterations = []
    current_x = [[0, 0], [2, 0], [-25, -25] if last_iteration_fails else [-2, 0]]
    irradiance = [[0, 0], [0.2, 0.3], [0.5, 0.6]]

    def set_weather(runner, reference_path_distance=None):
        index = len(references)
        references.append(reference_path_distance)
        runner.sampled_course_angle = np.zeros(2)
        runner.sampled_current_x = np.array(current_x[index])
        runner.sampled_current_y = np.zeros(2)
        runner.sampled_irradiance = np.array(irradiance[index])
        runner.wind_model_ts = SimpleNamespace(big_m_resistance=10, thrust_coeffs=np.zeros((1, 2, 5)))

    solve = optimizers._solve_speed_power_problem

    def record_solve(*args, stage=None, **kwargs):
        stages.append(stage)
        return solve(*args, stage=stage, **kwargs)

    monkeypatch.setattr(
        optimizers.FixedPathTrajectoryIndexedSpeedPowerOptimizer,
        "_precompute_timesampled_weather_models", set_weather,
    )
    monkeypatch.setattr(optimizers, "_solve_speed_power_problem", record_solve)
    runner = optimizers.FixedPathSequentialTrajectoryIndexedSpeedPowerOptimizer(**fixed_path_options)

    assert runner.optimize(speed_iterations=3, set_report_iteration=report_iterations.append)
    assert stages == ["speed", "speed", "speed", "dispatch"]
    assert report_iterations == [1, 2, 3, 2]
    assert references[0] is None
    np.testing.assert_allclose(references[1], [0, 9, 36], atol=1e-3)
    np.testing.assert_allclose(references[2], [0, 11.7, 36], atol=1e-3)
    np.testing.assert_allclose(runner.sol.path_distance, references[2], atol=1e-6)
    np.testing.assert_allclose(runner.sol.solar_power, [0.2, 0.3], atol=1e-7)
    assert runner.sol.propulsion_energy_mwh == pytest.approx(1.62, abs=1e-5)
    assert runner.sol.estimated_cost == pytest.approx(1.07, abs=1e-5)
    records = runner.speed_iteration_records
    assert [record["selected_best"] for record in records] == [False, True, False]
    assert records[-1]["failure_reason"] == ("speed_stage:solver_status:infeasible" if last_iteration_fails else "")
    assert runner.solve_time >= records[-1]["cumulative_solve_time"]


@pytest.fixture
def space_time_runner(monkeypatch, fixed_path_options):
    def set_weather(runner, **kwargs):
        runner.sampled_current_x_path = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        runner.sampled_current_y_path = np.zeros((2, 3))
        runner.sampled_irradiance_path = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 1.0]])
        runner.wind_model_path = SimpleNamespace(
            big_m_resistance=10, thrust_coeffs=np.zeros((2, 3, 5))
        )

    def solve(problem, **kwargs):
        mixed_integer = problem.is_mixed_integer()
        stage_kinds.append(mixed_integer)
        problem.solve(solver=cp.MOSEK if mixed_integer else cp.CLARABEL)

    stage_kinds = []
    monkeypatch.setattr(
        optimizers.FixedPathSpaceTimeSpeedPowerOptimizer,
        "_precompute_path_segment_weather_models",
        set_weather,
    )
    monkeypatch.setattr(optimizers, "classify_timesteps", lambda itinerary: (
        np.array([0, 1, 1, 0]), np.array([0, -1, -1, 1]), np.ones(3),
    ))
    monkeypatch.setattr(optimizers, "solve_with_logging", solve)

    fixed_path_options["ship"].info.max_speed = 5
    fixed_path_options["map"].nb_sets = 2
    fixed_path_options["itinerary"].nb_timesteps = 3
    fixed_path_options["itinerary"].timestep_dt_h = [0.5, 0.5, 1.0]
    fixed_path_options["waypoints"] = np.array([[0.0, 0.0], [18.0, 0.0], [36.0, 0.0]])
    fixed_path_options["path_set_ids"] = [0, 1]
    runner = optimizers.FixedPathSequentialSpaceTimeSpeedPowerOptimizer(**fixed_path_options)
    return runner, stage_kinds


def test_space_time_dispatch_retains_speed_stage_segment_at_waypoint(space_time_runner):
    sequential, stage_kinds = space_time_runner

    assert sequential.optimize()
    assert stage_kinds == [True, False]
    np.testing.assert_allclose(sequential.sol.path_distance, [0.0, 9.0, 18.0, 36.0], atol=1e-6)
    # The favorable current keeps node 2 in the first segment, even at the waypoint.
    np.testing.assert_array_equal(np.argmax(sequential.sol.set_selection, axis=1), [0, 0, 0, 1])
    np.testing.assert_allclose(sequential.sol.prop_power, [1.0, 0.64, 1.0], atol=1e-5)
    np.testing.assert_allclose(sequential.sol.solar_power, [0.0, 0.0, 0.5], atol=1e-6)
    assert sequential.sol.estimated_cost == pytest.approx(1.32, abs=1e-5)


def test_space_time_sequential_records_dispatch_infeasibility(space_time_runner):
    sequential, stage_kinds = space_time_runner
    sequential.ship.generators[0].max_power = 0.7

    assert not sequential.optimize()
    assert stage_kinds == [True, False]
    assert sequential.sol is None
    assert sequential.failure_reason == "dispatch_stage:solver_status:infeasible"
    assert sequential.optimizer_propulsion_energy_mwh == pytest.approx(1.82, abs=1e-5)
