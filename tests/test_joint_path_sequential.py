from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from lib import optimizers


@pytest.fixture(params=["D", "C"])
def sequential_runner(monkeypatch, request):
    solve_kinds = []

    def solve(problem, **kwargs):
        mixed_integer = problem.is_mixed_integer()
        solve_kinds.append(mixed_integer)
        problem.solve(solver=cp.MOSEK if mixed_integer else cp.CLARABEL)

    monkeypatch.setattr(optimizers, "solve_with_logging", solve)
    monkeypatch.setattr(optimizers, "record_optimizer_debug", lambda *args: None)
    monkeypatch.setattr(optimizers, "dx_dy_km", lambda map_obj, lat, lon: (lon, lat, 0.0))
    monkeypatch.setattr(optimizers, "compute_port_set_indices", lambda *args: [0, 1])
    monkeypatch.setattr(optimizers, "classify_timesteps", lambda itinerary: (
        np.array([0, 1, 0]), np.array([0, -1, 1]), np.ones(2),
    ))

    # Two adjacent rectangles with a shared boundary at x = 23.5 km.
    set_ineq = np.array([
        [[0, 1, 0], [0, -1, 23.5], [1, 0, 0], [-1, 0, 2]],
        [[0, 1, -23.5], [0, -1, 38], [1, 0, 0], [-1, 0, 2]],
    ]).transpose(2, 1, 0)
    options = dict(
        wind_model=SimpleNamespace(big_m_resistance=10, thrust_coeffs=np.zeros((2, 2, 11))),
        propulsion_model=SimpleNamespace(
            power_coeffs=[0, 0, 0, 0, 0, 4, 0], constraint_params=[0, -10],
            min_ua=0, max_ua=10, min_thrust=0, max_thrust=10,
        ),
        calm_model=SimpleNamespace(res_coeffs=np.zeros(5)),
        generator_models=[SimpleNamespace()],
        map=SimpleNamespace(
            nb_sets=2, set_ineq=set_ineq, set_adj=np.ones((2, 2)),
            info=SimpleNamespace(span_km_east=38, span_km_north=2),
        ),
        itinerary=SimpleNamespace(
            nb_timesteps=2, timestep_dt_h=[0.5, 1.5], soc_f=0, fuel_price=1,
            transits=[SimpleNamespace(lat=1, lon=1), SimpleNamespace(lat=1, lon=37)],
        ),
        states=SimpleNamespace(timesteps_completed=0, soc=0, current_x_pos=1, current_y_pos=1),
        weather=SimpleNamespace(
            current_x=np.zeros((2, 2)), current_y=np.zeros((2, 2)),
            irradiance=np.array([[0.0, 0.0], [0.0, 0.4]]),
        ),
        ship=SimpleNamespace(
            info=SimpleNamespace(max_speed=10),
            propulsion=SimpleNamespace(nb_propellers=1, max_pow=4, wake_fraction=0),
            solarPanels=SimpleNamespace(area=1, efficiency=1),
            battery=SimpleNamespace(
                capacity=0, max_charge_pow=0, max_discharge_pow=0,
                leak=1, charge_eff=1, discharge_eff=1,
            ),
            generators=[SimpleNamespace(
                max_power=4, min_power=0, fuel_intercept=0, fuel_linear=1, fuel_quadratic=0,
            )],
        ),
        ref_speed=5,
        path_set_ids=[0, 1],
    )
    if request.param == "D":
        runner = optimizers.JointPathSequentialDiscreteSpeedPowerOptimizer(**options)
    else:
        runner = optimizers.JointPathSequentialContinuousSpeedPowerOptimizer(
            **options, wind_model_nd=None, use_transition_wind_model=False,
        )
    return runner, solve_kinds, request.param


def test_joint_path_dispatch_retains_energy_minimizing_route_and_speed(sequential_runner):
    runner, solve_kinds, variant = sequential_runner

    assert runner.optimize(ordered_sets=True)
    assert solve_kinds == [True, False]
    np.testing.assert_allclose(runner.sol.ship_pos, [[1, 1], [10, 1], [37, 1]], atol=1e-3)
    np.testing.assert_allclose(runner.sol.crossing_point[1], [23.5, 1], atol=1e-3)
    np.testing.assert_array_equal(runner.sol.set_selection, [[1, 0], [1, 0], [0, 1]])
    np.testing.assert_allclose(runner.sol.speed_mag, 5.0, atol=1e-3)
    np.testing.assert_allclose(runner.sol.prop_power, 1.0, atol=1e-3)
    solar = [[0, 0], [0, 0.4]] if variant == "D" else [0, 0.2]
    np.testing.assert_allclose(runner.sol.solar_power, solar, atol=1e-6)
    assert runner.sol.propulsion_energy_mwh == pytest.approx(2.0, abs=1e-5)
    assert runner.optimizer_propulsion_energy_mwh == pytest.approx(2.0, abs=1e-5)
    assert runner.sol.estimated_cost == pytest.approx(1.7, abs=1e-5)


@pytest.mark.parametrize("stage", ["speed", "dispatch"])
def test_joint_path_sequential_reports_the_infeasible_stage(sequential_runner, stage):
    runner, solve_kinds, _ = sequential_runner
    if stage == "speed":
        runner.ship.info.max_speed = 4.5
    else:
        runner.ship.generators[0].max_power = 0.8

    assert not runner.optimize(ordered_sets=True)
    assert runner.sol is None
    assert runner.failure_reason == f"{stage}_stage:solver_status:infeasible"
    if stage == "speed":
        assert solve_kinds == [True]
        assert runner.optimizer_propulsion_energy_mwh is None
    else:
        assert solve_kinds == [True, False]
        assert runner.optimizer_propulsion_energy_mwh == pytest.approx(2.0, abs=1e-5)
