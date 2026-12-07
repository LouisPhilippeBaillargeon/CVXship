from types import SimpleNamespace

import numpy as np

from lib.models import FitRange
from lib.optimizers import annotate_fit_range_warnings


def _ship():
    return SimpleNamespace(
        propulsion=SimpleNamespace(
            wake_fraction=0.25,
            nb_propellers=2,
        ),
        info=SimpleNamespace(max_speed=10.0),
    )


def test_fit_warnings_use_optimizer_internal_values_without_invalidating():
    sol = SimpleNamespace(
        interval_sail_fraction=np.array([0.0, 1.0, 1.0]),
        speed_mag=np.array([0.0, 5.0, 7.5]),
        speed_rel_water_mag=np.array([0.0, 4.0, 8.0]),
        total_resistance=np.array([0.0, 4.0, 10.0]),
        is_valid=True,
    )
    propulsion_model = SimpleNamespace(
        min_ua=2.0,
        max_ua=5.0,
        min_thrust=1.0,
        max_thrust=4.0,
    )
    wind_model = SimpleNamespace(
        fit_range=SimpleNamespace(min_speed=3.0, max_speed=6.0),
    )

    annotate_fit_range_warnings(
        sol,
        propulsion_model=propulsion_model,
        wind_model=wind_model,
        ship=_ship(),
    )

    assert sol.is_valid is True
    assert set(sol.fit_range_warnings) == {
        "propulsion_advance_speed_outside_fit_range",
        "propulsion_resistance_outside_fit_range",
        "wind_speed_outside_fit_range",
    }
    assert (
        sol.fit_range_warnings["propulsion_advance_speed_outside_fit_range"][
            "bound_side"
        ]
        == "upper"
    )
    assert (
        sol.fit_range_warnings["propulsion_advance_speed_outside_fit_range"][
            "recommendation"
        ]
        == "increase [fit_range].upper_speed_factor"
    )
    assert (
        sol.fit_range_warnings["propulsion_resistance_outside_fit_range"][
            "recommendation"
        ]
        == "increase [fit_range].upper_res_factor"
    )
    assert (
        sol.fit_range_warnings["wind_speed_outside_fit_range"]["recommendation"]
        == "increase [fit_range].upper_speed_factor"
    )


def test_fit_warnings_record_lower_and_upper_side_and_recommendations():
    sol = SimpleNamespace(
        interval_sail_fraction=np.array([1.0, 1.0]),
        speed_mag=np.array([2.5, 6.5]),
        speed_rel_water_mag=np.array([2.0, 8.0]),
        total_resistance=np.array([1.0, 10.0]),
        is_valid=True,
    )
    propulsion_model = SimpleNamespace(
        min_ua=2.0,
        max_ua=5.0,
        min_thrust=1.0,
        max_thrust=4.0,
    )
    wind_model = SimpleNamespace(
        fit_range=SimpleNamespace(min_speed=3.0, max_speed=6.0),
    )

    annotate_fit_range_warnings(
        sol,
        propulsion_model=propulsion_model,
        wind_model=wind_model,
        ship=_ship(),
    )

    advance_rec = sol.fit_range_warnings[
        "propulsion_advance_speed_outside_fit_range"
    ]
    assert advance_rec["bound_side"] == "lower_and_upper"
    assert advance_rec["lower_count"] == 1
    assert advance_rec["upper_count"] == 1
    assert advance_rec["recommendation"] == (
        "decrease [fit_range].lower_speed_factor and "
        "increase [fit_range].upper_speed_factor"
    )

    resistance_rec = sol.fit_range_warnings[
        "propulsion_resistance_outside_fit_range"
    ]
    assert resistance_rec["bound_side"] == "lower_and_upper"
    assert resistance_rec["recommendation"] == (
        "decrease [fit_range].lower_res_factor and "
        "increase [fit_range].upper_res_factor"
    )


def test_no_fit_warning_for_out_of_range_values_not_in_optimizer_arrays():
    sol = SimpleNamespace(
        interval_sail_fraction=np.array([1.0]),
        speed_mag=np.array([5.0]),
        speed_rel_water_mag=np.array([4.0]),
        total_resistance=np.array([4.0]),
        evaluated_speed_rel_water_mag=np.array([20.0]),
        evaluated_total_resistance=np.array([20.0]),
        is_valid=True,
    )
    propulsion_model = SimpleNamespace(
        min_ua=2.0,
        max_ua=5.0,
        min_thrust=1.0,
        max_thrust=4.0,
    )
    wind_model = SimpleNamespace(
        fit_range=SimpleNamespace(min_speed=3.0, max_speed=6.0),
    )

    annotate_fit_range_warnings(
        sol,
        propulsion_model=propulsion_model,
        wind_model=wind_model,
        ship=_ship(),
    )

    assert sol.fit_range_warnings == {}
    assert sol.is_valid is True


def test_fit_range_comparisons_include_in_range_values_and_skip_padding():
    fit_range = FitRange(3.0, 6.0, 2.0, 8.0, 0.5, 3.0)
    sol = SimpleNamespace(
        interval_sail_fraction=[0.0, 0.5, 1.0],
        segment_dt_h=[[1.0, 0.0], [0.5, 0.0], [0.6, 0.4]],
        speed_mag=[[0.0, 0.0], [4.0, 0.0], [6.0 + 0.5e-6, np.nan]],
        speed_rel_water_mag=[[0.0, 0.0], [4.0, 0.0], [5.0, 6.0]],
        total_resistance=[[0.0, 0.0], [4.0, 0.0], [5.0, 6.0]],
        prop_power=[[0.0, 0.0], [0.4, 0.0], [1.0, 4.0]],
    )
    propulsion_model = SimpleNamespace(
        min_ua=2.25, max_ua=4.5, min_thrust=1.0, max_thrust=4.0, fit_range=fit_range,
    )
    wind_model = SimpleNamespace(fit_range=fit_range)

    annotate_fit_range_warnings(sol, propulsion_model, wind_model, _ship())

    assert sol.fit_range_warnings == {}
    assert sol.fit_range_comparisons["wind_speed"] == {
        "unit": "m/s",
        "non_port_min": 4.0,
        "non_port_max": 6.0 + 0.5e-6,
        "fit_min": 3.0,
        "fit_max": 6.0,
        "sample_count": 2,
        "below_count": 0,
        "above_count": 0,
        "status": "within_range",
    }
    assert sol.fit_range_comparisons["calm_water_speed"]["sample_count"] == 3
    assert sol.fit_range_comparisons["propulsion_resistance"]["non_port_min"] == 2.0
    assert sol.fit_range_comparisons["propulsion_advance_speed"]["non_port_max"] == 4.5
    power = sol.fit_range_comparisons["propulsion_power"]
    assert (power["non_port_min"], power["non_port_max"]) == (0.4, 4.0)
    assert power["status"] == "below_and_above_range"

    sol.interval_sail_fraction = [0.0, 0.0, 0.0]
    annotate_fit_range_warnings(sol, propulsion_model, wind_model, _ship())
    assert sol.fit_range_warnings == {}
    assert sol.fit_range_comparisons["wind_speed"]["status"] == "no_sailing_samples"
    assert sol.fit_range_comparisons["wind_speed"]["non_port_min"] is None
