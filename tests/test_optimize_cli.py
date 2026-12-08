from pathlib import Path
from types import SimpleNamespace

import pytest

from lib import logging_utils as log
from lib.experiment import load_case_fit_range_options
from lib.load_params import load_itinerary
from lib.optimizer_names import (
    FIPSPO_SA,
    FIPSPO_SEQ_SA,
    FIPSPO_SEQ_ST,
    FIPSPO_SEQ_TI,
    FIPSPO_ST,
    FIPSPO_TI,
    JOPSPO_C,
    JOPSPO_D,
    JOPSPO_SEQ_C,
    JOPSPO_SEQ_D,
    canonicalize_optimizer_label,
)
from optimize import (
    FIT_ERROR_REPORT_COLUMNS,
    FIPSPO_TI_ITERATIONS_DEFAULT,
    _best_feasible_iteration_record,
    _expected_optimizer_keys,
    _fipspo_ti_iteration_count,
    _fit_range_factor_options,
    _fit_range_options,
    _format_result_table,
    _parse_args,
    _print_result_table,
    _resolve_path_options,
)


def test_optimize_requires_case_flag():
    with pytest.raises(SystemExit):
        _parse_args([])


def test_optimize_accepts_case_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe"])

    assert args.case == Path("cases/sept-iles-gaspe")


def test_optimize_accepts_variant_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--variant", "jan01"])

    assert args.variant == "jan01"


def test_optimize_accepts_resume_batch_without_case():
    args = _parse_args(["--resume-batch", "results/batches/demo"])

    assert args.resume_batch == Path("results/batches/demo")


def test_optimize_accepts_big_plot_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--BIG"])

    assert args.plot_text_size == "big"


def test_optimize_accepts_shortest_path_generator_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--path-generator", "shortest"])

    assert args.path_generator == "shortest"


def test_optimize_accepts_saved_path_generator_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--path-generator", "saved"])

    assert args.path_generator == "saved"


def test_fipspo_ti_iterations_default_and_case_toml_override():
    assert _fipspo_ti_iteration_count({}) == FIPSPO_TI_ITERATIONS_DEFAULT
    assert _fipspo_ti_iteration_count({"fipspo_ti_iterations": 3}) == 3


@pytest.mark.parametrize("value", [0, -1, True, "many"])
def test_fipspo_ti_iterations_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="fipspo_ti_iterations"):
        _fipspo_ti_iteration_count({"fipspo_ti_iterations": value})


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--name", "demo"],
        ["--dimensions", "1D"],
        ["--new-ship"],
        ["--reuse-ship"],
        ["--new-weather"],
        ["--reuse-weather"],
        ["--unit-commitment"],
        ["--no-unit-commitment"],
        ["--path-solution-json", "results/runs/demo/routes/path_solution.json"],
        ["--cache-scope", "run"],
        ["--no-save-plots"],
        ["--save-plots"],
        ["--no-show-plots"],
        ["--show-plots"],
        ["--no-save-solutions"],
        ["--save-solutions"],
        ["--no-console-log"],
        ["--console-log"],
    ],
)
def test_optimize_rejects_toml_backed_cli_flags(extra_args):
    with pytest.raises(SystemExit):
        _parse_args(["--case", "cases/sept-iles-gaspe", *extra_args])


def test_path_options_are_resolved_from_case_toml(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    args = _parse_args(["--case", str(case_dir)])

    options = _resolve_path_options(
        args,
        {
            "path_solution_json": "routes/path_solution.json",
        },
        case_dir,
    )

    assert options.path_generator == "saved"
    assert options.path_solution_json == (case_dir / "routes/path_solution.json").resolve()


def test_path_options_accept_shortest_from_case_toml(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    args = _parse_args(["--case", str(case_dir)])

    options = _resolve_path_options(args, {"path_generator": "shortest"}, case_dir)

    assert options.path_generator == "shortest"


def test_optimize_accepts_short_optimizer_flag():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--o", "fipspo_st"])

    assert args.optimizer == FIPSPO_ST


def test_optimize_accepts_spatial_average_optimizer_alias():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--o", "FiPSPo-SA"])

    assert args.optimizer == FIPSPO_SA


@pytest.mark.parametrize("optimizer_name", ["smooth_interpolation", "FiPSPo-TI-SI", "jopspo_c_transition"])
def test_optimize_rejects_removed_optimizer_names(optimizer_name):
    with pytest.raises(SystemExit):
        _parse_args(["--case", "cases/sept-iles-gaspe", "--o", optimizer_name])


def test_default_expected_optimizers_include_sequential_benchmarks():
    args = _parse_args(["--case", "cases/sept-iles-gaspe"])

    keys = _expected_optimizer_keys(args, {})

    start = keys.index(FIPSPO_TI)
    assert keys[start : start + 6] == [FIPSPO_TI, FIPSPO_SEQ_TI, FIPSPO_SA, FIPSPO_SEQ_SA, FIPSPO_ST, FIPSPO_SEQ_ST]


def test_selected_sequential_ti_runs_without_joint_ti():
    args = _parse_args(["--case", "cases/test", "--optimizer", "FiPSPo-Seq-TI"])

    assert args.optimizer == FIPSPO_SEQ_TI
    assert _expected_optimizer_keys(args, {"dimensions": "2D"}) == ["spacs", "greedy", FIPSPO_SEQ_TI]


@pytest.mark.parametrize("dimensions, expected", [
    ("1D", []),
    ("2D", [JOPSPO_D, JOPSPO_SEQ_D]),
    ("both", [JOPSPO_D, JOPSPO_SEQ_D, JOPSPO_C, JOPSPO_SEQ_C]),
])
def test_default_joint_path_optimizer_suites_include_matching_sequential_variants(dimensions, expected):
    args = _parse_args(["--case", "cases/test"])
    keys = _expected_optimizer_keys(args, {"dimensions": dimensions})

    assert [key for key in keys if key.startswith("jopspo_")] == expected


@pytest.mark.parametrize("label, optimizer_id", [
    ("FiPSPo-Seq-SA", FIPSPO_SEQ_SA),
    ("FiPSPo-Seq-ST", FIPSPO_SEQ_ST),
    ("JoPSPo-Seq-D", JOPSPO_SEQ_D),
    ("JoPSPo-Seq-C", JOPSPO_SEQ_C),
])
def test_sequential_optimizer_can_be_selected_for_a_2d_case(label, optimizer_id):
    args = _parse_args(["--case", "cases/test", "--optimizer", label])

    assert args.optimizer == optimizer_id
    assert _expected_optimizer_keys(args, {"dimensions": "2D"}) == [
        "spacs", "greedy", FIPSPO_TI, optimizer_id
    ]


def test_optimize_normalizes_optimizer_alias():
    args = _parse_args(["--case", "cases/sept-iles-gaspe", "--optimizer", "jopspo_c"])

    assert args.optimizer == JOPSPO_C


@pytest.mark.parametrize(
    "article_label",
    ["FiPSPo-SA", "FiPSPo-TI", "FiPSPo-ST", "JoPSPo-C", "JoPSPo-D", "SPaCS"],
)
def test_article_method_labels_canonicalize(article_label):
    assert canonicalize_optimizer_label(article_label) == article_label


@pytest.mark.parametrize("removed_label", ["FiPSPo-PA", "FiPSPo-TI-SI", "JoPSPo-C transition"])
def test_removed_method_labels_are_not_canonicalized(removed_label):
    assert canonicalize_optimizer_label(removed_label) == removed_label


def test_fit_range_factors_can_be_overridden_from_case_options():
    factors = _fit_range_factor_options(
        {
            "lower_speed_factor": 0.75,
            "upper_speed_factor": 1.05,
            "lower_res_factor": 0.65,
            "upper_res_factor": 1.3,
            "lower_prop_factor": 0.6,
            "upper_prop_factor": 1.4,
        }
    )

    assert factors == {
        "lower_speed_factor": 0.75,
        "upper_speed_factor": 1.05,
        "lower_res_factor": 0.65,
        "upper_res_factor": 1.3,
        "lower_prop_factor": 0.6,
        "upper_prop_factor": 1.4,
    }


def test_fit_range_factors_keep_defaults_for_missing_case_options():
    factors = _fit_range_factor_options({"lower_speed_scaler": 0.9})

    assert factors["lower_speed_factor"] == 0.9
    assert factors["upper_speed_factor"] == 1.1
    assert factors["lower_res_factor"] == 0.7
    assert factors["upper_res_factor"] == 1.2
    assert factors["lower_prop_factor"] == 0.7
    assert factors["upper_prop_factor"] == 1.2


def test_fit_range_factors_reject_unknown_case_options():
    with pytest.raises(ValueError, match="Unknown \\[fit_range\\] option"):
        _fit_range_factor_options({"speed_factor": 1.0})


def test_full_operating_range_ignores_factors_in_case_toml(tmp_path):
    (tmp_path / "case.toml").write_text(
        '[fit_range]\n'
        'fit_all_operating_range = true\n'
        'lower_speed_factor = "unused"\n'
        'lower_speed_scaler = 0.7\n'
        'upper_prop_factor = 0\n',
        encoding="utf-8",
    )

    assert _fit_range_options(load_case_fit_range_options(tmp_path)) == (True, {})


def test_disabling_full_operating_range_uses_configured_factors():
    use_full_range, factors = _fit_range_options(
        {"fit_all_operating_range": False, "lower_speed_factor": 0.75}
    )

    assert use_full_range is False
    assert factors == _fit_range_factor_options({"lower_speed_factor": 0.75})


def test_fit_error_report_columns_include_fit_range_and_fitted_values():
    for column in (
        "min_fit_resistance_mn",
        "max_fit_resistance_mn",
        "min_fit_prop_power_mw",
        "max_fit_prop_power_mw",
        "min_fitted_value",
        "max_fitted_value",
    ):
        assert column in FIT_ERROR_REPORT_COLUMNS


def test_format_result_table_includes_solution_statuses():
    lines = _format_result_table(
        [
            {
                "label": "FiPSPo-TI",
                "estimated_cost": 123.456789,
                "solve_time": 4.2,
                "zone_membership_binary_count": 42,
                "is_valid": True,
                "solver_status": "optimal",
                "validation_warning_count": 0,
                "fit_range_warning_count": 1,
                "validation_error_count": 0,
            },
            {
                "label": "JoPSPo-D",
                "estimated_cost": None,
                "solve_time": None,
                "zone_membership_binary_count": 0,
                "is_valid": False,
                "solver_status": "infeasible",
                "validation_warning_count": 2,
                "fit_range_warning_count": 0,
                "validation_error_count": 1,
            },
        ]
    )

    table = "\n".join(lines)
    assert "[RESULTS] Run result table" in table
    assert "zone_bins" in table
    assert "42" in table
    assert "FiPSPo-TI" in table
    assert "123.456789" in table
    assert "0+1f" in table
    assert "JoPSPo-D" in table
    assert "invalid" in table
    assert "infeasible" in table
    assert "energy_status" not in table


def test_best_fipspo_ti_iteration_ignores_infeasible_but_allows_warnings():
    records = [
        {
            "iteration": 1,
            "evaluated_cost": 10.0,
            "evaluated_solution": SimpleNamespace(
                estimated_cost=10.0,
                is_valid=False,
                validation_errors={"speed_limit_violation": {}},
            ),
        },
        {
            "iteration": 2,
            "evaluated_cost": 12.0,
            "evaluated_solution": SimpleNamespace(
                estimated_cost=12.0,
                is_valid=True,
                fit_range_warnings={"wind_speed_outside_fit_range": {}},
            ),
        },
        {
            "iteration": 3,
            "evaluated_cost": 13.0,
            "evaluated_solution": SimpleNamespace(
                estimated_cost=13.0,
                is_valid=True,
            ),
        },
    ]

    best = _best_feasible_iteration_record(records)

    assert best["iteration"] == 2


def test_print_result_table_is_visible_when_verbose_disabled(tmp_path, capsys):
    log.configure_run_logging(
        debug_log_path=tmp_path / "debug.log",
        warnings_errors_log_path=tmp_path / "warnings_errors.log",
        console_verbose=False,
    )
    try:
        _print_result_table(
            [
                {
                    "label": "SPaCS",
                    "estimated_cost": 1.0,
                    "solve_time": 2.0,
                    "is_valid": True,
                }
            ]
        )
    finally:
        log.shutdown_run_logging()

    captured = capsys.readouterr()
    assert "[RESULTS] Run result table" in captured.out
    assert "SPaCS" in captured.out


def test_itinerary_schedule_template_uses_scenario_departure_date(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "itinerary.toml").write_text(
        "[params]\n"
        "soc_i = 0.75\n"
        "soc_f = 3.0\n"
        "timestep = 6.0\n"
        "fuel_price = 1.0\n"
        "init_speed = 0.0\n"
        "\n"
        "[schedule]\n"
        'departure_time = "06:00"\n'
        "sail_time_h = 30\n"
        "origin_port_time_h = 3\n"
        "destination_port_time_h = 3\n"
        "\n"
        "[[transit]]\n"
        'city = "Origin"\n'
        "lat = 0.0\n"
        "lon = 0.0\n"
        "power_cost = 10.0\n"
        "max_charge_power = 1.0\n"
        "\n"
        "[[transit]]\n"
        'city = "Destination"\n'
        "lat = 0.1\n"
        "lon = 0.1\n"
        "power_cost = 20.0\n"
        "max_charge_power = 1.0\n",
        encoding="utf-8",
    )
    map_obj = SimpleNamespace(info=SimpleNamespace(sw_lat=0.0, sw_lon=0.0))

    itinerary = load_itinerary(
        map_obj,
        case_dir=case_dir,
        scenario={"name": "jan01", "departure_date": "2025-01-01"},
    )

    assert itinerary.transits[0].arrival_datetime == "2025-01-01T03:00"
    assert itinerary.transits[0].departure_datetime == "2025-01-01T06:00"
    assert itinerary.transits[1].arrival_datetime == "2025-01-02T12:00"
    assert itinerary.transits[1].departure_datetime == "2025-01-02T15:00"
