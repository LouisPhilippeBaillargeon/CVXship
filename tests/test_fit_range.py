from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from lib import models
from lib.load_params import load_ship
from lib.models import FitRange, PropulsionModel, WindModelPathAligned2D


def _ship(max_speed=10.0, min_pow=0.0, max_pow=20.0, nb_propellers=1):
    return SimpleNamespace(
        info=SimpleNamespace(max_speed=max_speed),
        propulsion=SimpleNamespace(
            min_pow=min_pow,
            max_pow=max_pow,
            nb_propellers=nb_propellers,
        ),
    )


@pytest.mark.parametrize(("options", "floor"), [({}, 1e-3), ({"min_linear_speed_coefficient_mn": 2e-3}, 2e-3)])
def test_path_aligned_wind_fit_enforces_linear_speed_coefficient_floor(monkeypatch, options, floor):
    wind = WindModelPathAligned2D(_ship(), FitRange(1.0, 10.0, 0.0, 1.0, 0.0, 2.0), **options)
    monkeypatch.setattr(wind, "compute_resistance", lambda *args: 0.0)
    monkeypatch.setattr(models, "solve_with_logging", lambda problem, **kwargs: problem.solve(solver=cp.CLARABEL))

    _, _, coefficients, *_ = wind.fit_convex_model(0.0, 0.0, 0.0, nb_speed_steps=12, nb_angle_steps=9)

    assert coefficients[1] == pytest.approx(floor, abs=1e-5)


@pytest.mark.parametrize("max_pow, expected_resistance", [(2.67, 0.953545), (10.0, 1.872454)])
def test_full_fit_range_respects_shaft_power_and_rotation_limits(max_pow, expected_resistance):
    case_dir = Path(__file__).resolve().parents[1] / "cases" / "sept-ile-grosse-ile"
    ship = load_ship(case_dir)
    ship = replace(ship, propulsion=replace(ship.propulsion, min_pow=0.1, max_pow=max_pow))

    fit_range = FitRange.full_operating_range(ship)

    assert fit_range.fit_all_operating_range is True
    assert fit_range.min_speed == 1.0
    assert fit_range.max_speed == ship.info.max_speed
    assert fit_range.min_resistance == 0.0
    assert fit_range.max_resistance == pytest.approx(expected_resistance, abs=1e-6)
    assert fit_range.min_prop_power == pytest.approx(0.2)
    assert fit_range.max_prop_power == pytest.approx(max_pow * 2)

    propulsion = PropulsionModel(ship, grid_granularity=40, pitch_granularity=1, fit_range=fit_range)
    assert propulsion.max_thrust == pytest.approx(expected_resistance / 2, abs=1e-6)


def test_fit_range_uses_non_port_positive_sailing_minima():
    sol = SimpleNamespace(
        segment_dt_h=np.array([[1.0, 1.0], [1.0, 1.0]]),
        interval_sail_fraction=np.array([0.0, 1.0]),
        speed_rel_water_mag=np.array([[0.0, 0.0], [2.0, 6.0]]),
        speed_mag=np.array([[0.0, 0.0], [1.5, 5.0]]),
        total_resistance=np.array([[0.0, 0.0], [10.0, 100.0]]),
        prop_power=np.array([[0.0, 0.0], [1.0, 9.0]]),
    )

    fit_range = FitRange.from_solution(sol, _ship())

    assert fit_range.min_speed == pytest.approx(0.8 * 1.5)
    assert fit_range.max_speed == pytest.approx(1.2 * 6.0)
    assert fit_range.min_resistance == pytest.approx(0.8 * 10.0)
    assert fit_range.max_resistance == pytest.approx(1.2 * 100.0)
    assert fit_range.min_prop_power == pytest.approx(0.8 * 1.0)
    assert fit_range.max_prop_power == pytest.approx(1.2 * 9.0)


def test_fit_range_broadcasts_timestep_arrays_to_segment_durations():
    sol = SimpleNamespace(
        segment_dt_h=np.array([[1.0], [1.0]]),
        interval_sail_fraction=np.array([0.0, 1.0]),
        speed_rel_water_mag=np.array([0.0, 4.0]),
        speed_mag=np.array([0.0, 3.0]),
        total_resistance=np.array([0.0, 20.0]),
        prop_power=np.array([0.0, 2.0]),
    )

    fit_range = FitRange.from_solution(sol, _ship())

    assert fit_range.min_speed == pytest.approx(0.8 * 3.0)
    assert fit_range.max_speed == pytest.approx(1.2 * 4.0)
    assert fit_range.min_resistance == pytest.approx(0.8 * 20.0)
    assert fit_range.max_resistance == pytest.approx(1.2 * 20.0)
    assert fit_range.min_prop_power == pytest.approx(0.8 * 2.0)
    assert fit_range.max_prop_power == pytest.approx(1.2 * 2.0)


def test_fit_range_falls_back_to_timestep_durations_when_segments_absent():
    sol = SimpleNamespace(
        timestep_dt_h=np.array([0.0, 1.0]),
        interval_sail_fraction=np.array([1.0, 1.0]),
        speed_rel_water_mag=np.array([0.0, 5.0]),
        speed_mag=np.array([0.0, 4.0]),
        total_resistance=np.array([0.0, 30.0]),
        prop_power=np.array([0.0, 3.0]),
    )

    fit_range = FitRange.from_solution(sol, _ship())

    assert fit_range.min_speed == pytest.approx(0.8 * 4.0)
    assert fit_range.max_speed == pytest.approx(1.2 * 5.0)
    assert fit_range.min_resistance == pytest.approx(0.8 * 30.0)
    assert fit_range.min_prop_power == pytest.approx(0.8 * 3.0)
