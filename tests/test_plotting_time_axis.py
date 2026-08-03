from datetime import datetime
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest

import lib.plotting as plotting_module
from lib.plotting import (
    JOPSPO_C_HELPER_POINT_COLOR,
    JOPSPO_C_HELPER_POINT_LABEL,
    MAP_X0_LABEL_KM,
    MAP_X1_LABEL_KM,
    _overlap_group_positions,
    _overlap_line_kwargs,
    _plot_interval_series_xy,
    _plot_generator_xy,
    _plot_series_xy,
    _plot_set_index_xy,
    _plot_soc_xy,
)


def test_segment_series_uses_elapsed_time_and_skips_zero_padding():
    sol = SimpleNamespace(
        timestep_dt_h=np.array([2.0, 1.0]),
        segment_dt_h=np.array(
            [
                [2.0, 0.0, 0.0],
                [0.25, 0.75, 0.0],
            ]
        ),
    )

    x, y = _plot_series_xy(
        sol,
        np.array(
            [
                [10.0, 11.0, 12.0],
                [20.0, 21.0, 22.0],
            ]
        ),
    )

    np.testing.assert_allclose(x, [1.0, 2.125, 2.625])
    np.testing.assert_allclose(y, [10.0, 20.0, 21.0])


def test_interval_series_uses_step_boundaries_and_skips_zero_padding():
    sol = SimpleNamespace(
        timestep_dt_h=np.array([2.0, 1.0]),
        segment_dt_h=np.array(
            [
                [2.0, 0.0],
                [0.25, 0.75],
            ]
        ),
    )

    x, y = _plot_interval_series_xy(
        sol,
        np.array(
            [
                [10.0, 11.0],
                [20.0, 21.0],
            ]
        ),
    )

    np.testing.assert_allclose(x, [0.0, 2.0, 2.25, 3.0])
    np.testing.assert_allclose(y, [10.0, 20.0, 21.0, 21.0])


def test_plot_style_uses_12_point_default_and_keeps_big_target_size():
    plotting_module.set_ieee_plot_style()

    assert plt.rcParams["font.size"] == pytest.approx(12.0)
    assert plt.rcParams["axes.labelsize"] == pytest.approx(12.0)
    assert (
        float(plt.rcParams["axes.labelsize"]) * plotting_module.plot_font_scale("small")
        == pytest.approx(7.0)
    )
    assert (
        float(plt.rcParams["axes.labelsize"]) * plotting_module.plot_font_scale("big")
        == pytest.approx(16.0)
    )


def test_plot_style_uses_installed_monospace_font_for_method_labels():
    plotting_module.set_ieee_plot_style()

    monospace_families = list(plt.rcParams["font.monospace"])

    assert monospace_families
    assert set(monospace_families).issubset(plotting_module._installed_font_family_names())


def test_axis_label_capitalization_preserves_math_labels():
    assert plotting_module._capitalize_axis_label("speed [m/s]") == "Speed [m/s]"
    assert plotting_module._capitalize_axis_label(MAP_X0_LABEL_KM) == MAP_X0_LABEL_KM


def test_timestep_series_uses_timestep_midpoints():
    sol = SimpleNamespace(timestep_dt_h=np.array([2.0, 1.0]))

    x, y = _plot_series_xy(sol, np.array([10.0, 20.0]))

    np.testing.assert_allclose(x, [1.0, 2.5])
    np.testing.assert_allclose(y, [10.0, 20.0])


def test_generator_series_uses_same_elapsed_segment_axis():
    sol = SimpleNamespace(
        timestep_dt_h=np.array([2.0, 1.0]),
        segment_dt_h=np.array(
            [
                [2.0, 0.0],
                [0.25, 0.75],
            ]
        ),
    )
    generation_power = np.array(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )

    x, y = _plot_generator_xy(sol, generation_power)

    np.testing.assert_allclose(x, [1.0, 2.125, 2.625])
    np.testing.assert_allclose(
        y,
        [
            [1.0, 3.0, 4.0],
            [5.0, 7.0, 8.0],
        ],
    )


def test_soc_and_set_index_use_timestep_boundaries():
    sol = SimpleNamespace(timestep_dt_h=np.array([2.0, 1.0]))

    x_soc, soc = _plot_soc_xy(sol, np.array([100.0, 95.0, 90.0]))
    x_set, set_idx = _plot_set_index_xy(sol, np.array([0, 1, 2]))

    np.testing.assert_allclose(x_soc, [0.0, 2.0, 3.0])
    np.testing.assert_allclose(soc, [100.0, 95.0, 90.0])
    np.testing.assert_allclose(x_set, [0.0, 2.0, 3.0])
    np.testing.assert_allclose(set_idx, [0.0, 1.0, 2.0])


def test_plot_time_axis_values_convert_elapsed_hours_to_clock_time():
    sol = SimpleNamespace(time_origin_datetime="2025-01-01T06:00")

    x = plotting_module._plot_time_axis_values(sol, np.array([0.0, 1.5]), True)

    expected = mdates.date2num(
        [
            datetime(2025, 1, 1, 6, 0),
            datetime(2025, 1, 1, 7, 30),
        ]
    )
    np.testing.assert_allclose(x, expected)


def test_clock_time_axis_requires_every_plotted_solution_to_have_origin():
    assert plotting_module._solutions_have_clock_time(
        [
            SimpleNamespace(time_origin_datetime="2025-01-01T06:00"),
            SimpleNamespace(time_origin_datetime="2025-01-01T06:00"),
        ]
    )
    assert not plotting_module._solutions_have_clock_time(
        [
            SimpleNamespace(time_origin_datetime="2025-01-01T06:00"),
            SimpleNamespace(),
        ]
    )


def test_identical_plot_curves_get_distinct_dot_phases():
    curve = (
        np.array([0.0, 1.0, np.nan, 2.0]),
        np.array([10.0, 11.0, np.nan, 12.0]),
    )
    positions = _overlap_group_positions(
        [
            curve,
            (curve[0].copy(), curve[1].copy()),
            (np.array([0.0, 1.0, 2.0]), np.array([10.0, 11.0, 13.0])),
            None,
        ]
    )

    assert positions == [(2, 0), (2, 1), (1, 0), (1, 0)]
    assert (
        _overlap_line_kwargs(*positions[0])["linestyle"]
        != _overlap_line_kwargs(*positions[1])["linestyle"]
    )


def test_solution_map_overlay_uses_paper_coordinate_labels(tmp_path, monkeypatch):
    captured_axis_labels = []

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        ax = fig.axes[0]
        captured_axis_labels.append((ax.get_xlabel(), ax.get_ylabel()))
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = SimpleNamespace(
        ship_pos=np.array([
            [0.0, 0.0],
            [1.0, 2.0],
        ]),
    )
    map_obj = SimpleNamespace(
        info=SimpleNamespace(
            span_km_east=1.0,
            span_km_north=2.0,
        ),
    )

    plotting_module._plot_solution_map_overlay(
        solutions=[solution],
        labels=["solution"],
        map_obj=map_obj,
        T=1,
        directory=tmp_path,
        draw_feasibility=False,
        draw_sets=False,
    )

    assert captured_axis_labels == [(MAP_X0_LABEL_KM, MAP_X1_LABEL_KM)]


def test_tall_map_overlay_places_legend_outside_axes():
    fig, ax = plt.subplots()
    tall_map = SimpleNamespace(
        info=SimpleNamespace(
            span_km_east=500.0,
            span_km_north=1100.0,
        ),
    )
    compact_map = SimpleNamespace(
        info=SimpleNamespace(
            span_km_east=500.0,
            span_km_north=500.0,
        ),
    )

    assert plotting_module._map_legend_kwargs(ax, tall_map) == {
        "loc": "upper left",
        "bbox_to_anchor": (1.02, 1.0),
        "borderaxespad": 0.0,
    }
    assert plotting_module._map_legend_kwargs(ax, compact_map) == {"loc": "best"}
    plt.close(fig)


def _minimal_time_plot_solution(**overrides):
    data = {
        "estimated_cost": 1.0,
        "T_future": 2,
        "timestep_dt_h": np.array([1.0, 1.0]),
        "ship_pos": np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]]),
        "SOC": np.array([10.0, 9.0, 8.0]),
        "speed_mag": np.array([1.0, 2.0]),
        "speed_rel_water_mag": np.zeros(2),
        "prop_power": np.zeros(2),
        "wind_resistance": np.zeros(2),
        "calm_water_resistance": np.zeros(2),
        "total_resistance": np.zeros(2),
        "solar_power": np.zeros(2),
        "shore_power": np.zeros(2),
        "battery_charge": np.zeros(2),
        "battery_discharge": np.zeros(2),
        "shore_power_cost": np.zeros(2),
        "generation_power": np.zeros((1, 2)),
        "gen_costs": np.zeros((1, 2)),
        "set_selection": np.ones((3, 1)),
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def _patch_x_bounds(patch):
    if hasattr(patch, "get_width"):
        x0 = float(patch.get_x())
        return [x0, x0 + float(patch.get_width())]

    span_x = np.asarray(patch.get_xy(), dtype=float)[:, 0]
    return [float(np.min(span_x)), float(np.max(span_x))]


def test_speed_magnitude_legend_is_lower_inside_axes_right_of_center():
    kwargs = plotting_module._solution_time_series_legend_kwargs("cmp_speed_mag")

    assert kwargs["loc"] == "lower center"
    assert kwargs["bbox_to_anchor"] == (0.75, 0.03)
    assert kwargs["ncol"] == 1
    assert plotting_module._solution_time_series_legend_kwargs("cmp_prop_power") == {}


def test_plot_solutions_shades_weather_override_window_on_clock_time_axis(tmp_path, monkeypatch):
    captured = {}

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        if name == "cmp_speed_mag":
            ax = fig.axes[0]
            spans = [
                patch
                for patch in ax.patches
                if patch.get_label() == plotting_module.WEATHER_DISTURBANCE_LABEL
            ]
            assert len(spans) == 1
            captured["span_bounds"] = _patch_x_bounds(spans[0])
            captured["xlabel"] = ax.get_xlabel()
            captured["legend_labels"] = [
                text.get_text() for text in ax.get_legend().get_texts()
            ]
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = _minimal_time_plot_solution(
        time_origin_datetime="2025-01-01T06:00",
        weather_override={
            "enabled": True,
            "start": "2025-01-01T07:00",
            "end": "2025-01-01T08:00",
        },
    )

    plotting_module.plot_solutions(
        [solution],
        ["solution"],
        output_root=tmp_path,
    )

    expected = mdates.date2num(
        [
            datetime(2025, 1, 1, 7, 0),
            datetime(2025, 1, 1, 8, 0),
        ]
    )
    np.testing.assert_allclose(captured["span_bounds"], expected)
    assert captured["xlabel"] == "Time of day"
    assert plotting_module.WEATHER_DISTURBANCE_LABEL in captured["legend_labels"]


def test_plot_solutions_shades_weather_override_window_on_elapsed_axis(tmp_path, monkeypatch):
    captured = {}

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        if name == "cmp_speed_mag":
            ax = fig.axes[0]
            spans = [
                patch
                for patch in ax.patches
                if patch.get_label() == plotting_module.WEATHER_DISTURBANCE_LABEL
            ]
            assert len(spans) == 1
            captured["span_bounds"] = _patch_x_bounds(spans[0])
            captured["xlabel"] = ax.get_xlabel()
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    storm_solution = _minimal_time_plot_solution(
        time_origin_datetime="2025-01-01T06:00",
        weather_override={
            "enabled": True,
            "start": "2025-01-01T07:00",
            "end": "2025-01-01T08:00",
        },
    )
    legacy_solution = _minimal_time_plot_solution()

    plotting_module.plot_solutions(
        [storm_solution, legacy_solution],
        ["storm", "legacy"],
        output_root=tmp_path,
    )

    np.testing.assert_allclose(captured["span_bounds"], [1.0, 2.0])
    assert captured["xlabel"] == "Elapsed time [h]"


def test_plot_solutions_labels_time_series_by_time_of_day(tmp_path, monkeypatch):
    captured_xlabels = {}

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        captured_xlabels[name] = fig.axes[0].get_xlabel()
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = SimpleNamespace(
        estimated_cost=1.0,
        T_future=2,
        time_origin_datetime="2025-01-01T06:00",
        timestep_dt_h=np.array([1.0, 1.0]),
        ship_pos=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]]),
        SOC=np.array([10.0, 9.0, 8.0]),
        speed_mag=np.zeros(2),
        speed_rel_water_mag=np.zeros(2),
        prop_power=np.zeros(2),
        wind_resistance=np.zeros(2),
        calm_water_resistance=np.zeros(2),
        total_resistance=np.zeros(2),
        solar_power=np.zeros(2),
        shore_power=np.zeros(2),
        battery_charge=np.zeros(2),
        battery_discharge=np.zeros(2),
        shore_power_cost=np.zeros(2),
        generation_power=np.zeros((1, 2)),
        gen_costs=np.zeros((1, 2)),
        set_selection=np.ones((3, 1)),
    )

    plotting_module.plot_solutions(
        [solution],
        ["solution"],
        output_root=tmp_path,
    )

    assert captured_xlabels["cmp_speed_mag"] == "Time of day"
    assert captured_xlabels["cmp_SOC"] == "Time of day"
    assert captured_xlabels["cmp_set_index"] == "Time of day"


def test_plot_solutions_constant_series_are_marked_boxed_step_curves(tmp_path, monkeypatch):
    captured = {}

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        if name == "cmp_speed_mag":
            ax = fig.axes[0]
            line = ax.lines[0]
            legend = ax.get_legend()
            legend_fontfamilies = legend.get_texts()[0].get_fontfamily()
            captured.update(
                {
                    "x": line.get_xdata(),
                    "y": line.get_ydata(),
                    "drawstyle": line.get_drawstyle(),
                    "linewidth": line.get_linewidth(),
                    "marker": line.get_marker(),
                    "legend_frame": legend.get_frame().get_visible(),
                    "legend_fontfamilies": legend_fontfamilies,
                    "xlabel": ax.get_xlabel(),
                    "ylabel": ax.get_ylabel(),
                }
            )
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = SimpleNamespace(
        estimated_cost=1.0,
        T_future=2,
        timestep_dt_h=np.array([1.0, 1.0]),
        ship_pos=np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]]),
        SOC=np.array([10.0, 9.0, 8.0]),
        speed_mag=np.array([1.5, 2.5]),
        speed_rel_water_mag=np.zeros(2),
        prop_power=np.zeros(2),
        wind_resistance=np.zeros(2),
        calm_water_resistance=np.zeros(2),
        total_resistance=np.zeros(2),
        solar_power=np.zeros(2),
        shore_power=np.zeros(2),
        battery_charge=np.zeros(2),
        battery_discharge=np.zeros(2),
        shore_power_cost=np.zeros(2),
        generation_power=np.zeros((1, 2)),
        gen_costs=np.zeros((1, 2)),
        set_selection=np.ones((3, 1)),
    )

    plotting_module.plot_solutions(
        [solution],
        ["SPaCS"],
        output_root=tmp_path,
    )

    np.testing.assert_allclose(captured["x"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(captured["y"], [1.5, 2.5, 2.5])
    assert captured["drawstyle"] == "steps-post"
    assert captured["linewidth"] == pytest.approx(plotting_module.PLOT_LINEWIDTH)
    assert captured["marker"] != "None"
    assert captured["legend_frame"] is True
    assert any(
        "mono" in family.lower() or "typewriter" in family.lower()
        for family in captured["legend_fontfamilies"]
    )
    assert captured["xlabel"] == "Elapsed time [h]"
    assert captured["ylabel"] == "Speed [m/s]"


def test_plot_solutions_writes_plain_and_point_map_overlays(tmp_path, monkeypatch):
    overlay_names = []

    def fake_map_overlay(**kwargs):
        overlay_names.append(kwargs["name"])

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_plot_solution_map_overlay", fake_map_overlay)
    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = SimpleNamespace(
        estimated_cost=1.0,
        T_future=1,
        ship_pos=np.array([[0.0, 0.0], [1.0, 1.0]]),
        SOC=np.array([10.0, 9.0]),
        speed_mag=np.zeros(1),
        speed_rel_water_mag=np.zeros(1),
        prop_power=np.zeros(1),
        wind_resistance=np.zeros(1),
        calm_water_resistance=np.zeros(1),
        total_resistance=np.zeros(1),
        solar_power=np.zeros(1),
        shore_power=np.zeros(1),
        battery_charge=np.zeros(1),
        battery_discharge=np.zeros(1),
        shore_power_cost=np.zeros(1),
        generation_power=np.zeros((1, 1)),
        gen_costs=np.zeros((1, 1)),
        set_selection=np.ones((2, 1)),
    )

    plotting_module.plot_solutions(
        [solution],
        ["solution"],
        map=SimpleNamespace(),
        output_root=tmp_path,
    )

    assert overlay_names == ["cmp_ship_pos_xy_map", "cmp_ship_pos_xy_map_points"]


def test_solution_map_overlay_colors_jopspo_c_helper_points(tmp_path, monkeypatch):
    captured_helper_colors = []

    def fake_save(fig, name, show=False, directory=None, **kwargs):
        ax = fig.axes[0]
        helpers = [
            collection
            for collection in ax.collections
            if collection.get_label() == JOPSPO_C_HELPER_POINT_LABEL
        ]
        assert len(helpers) == 1
        captured_helper_colors.append(helpers[0].get_facecolors()[0])
        plt.close(fig)

    monkeypatch.setattr(plotting_module, "_save_and_maybe_show", fake_save)

    solution = SimpleNamespace(
        ship_pos=np.array([[0.0, 0.0], [2.0, 0.0]]),
        crossing_point=np.array([[1.0, 0.0]]),
        first_stage_optimizer="JoPSPo-C",
    )
    map_obj = SimpleNamespace(
        info=SimpleNamespace(
            span_km_east=2.0,
            span_km_north=1.0,
        ),
    )

    plotting_module._plot_solution_map_overlay(
        solutions=[solution],
        labels=["candidate"],
        map_obj=map_obj,
        T=1,
        directory=tmp_path,
        draw_feasibility=False,
        draw_sets=False,
        show_positions=True,
        show_crossing_points=True,
    )

    expected = matplotlib.colors.to_rgba(JOPSPO_C_HELPER_POINT_COLOR)
    np.testing.assert_allclose(captured_helper_colors[0], expected)
