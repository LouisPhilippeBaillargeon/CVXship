import numpy as np

from lib.evaluation import (
    _crossing_point_transition_fractions,
    _fixed_path_transition_fractions,
)


def test_fixed_path_transition_fraction_reports_endpoint_crossings():
    waypoints = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [20.0, 0.0],
        ]
    )
    path_distance = np.array([8.0, 10.0, 15.0])
    set_selection = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )

    assert _fixed_path_transition_fractions(
        path_distance,
        waypoints,
        set_selection=set_selection,
    ) == [(0, 1.0)]


def test_crossing_point_transition_fraction_uses_leg_distance_ratio():
    ship_pos = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
        ]
    )
    crossing_point = np.array([[2.0, 0.0]])
    set_selection = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    assert _crossing_point_transition_fractions(
        ship_pos,
        crossing_point,
        set_selection,
    ) == [(0, 0.2)]
