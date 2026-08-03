import sys
from types import SimpleNamespace

import cvxpy as cp
import pytest

from lib import logging_utils as log
from lib.experiment import _log_solution_quality, summarize_solution


def test_run_logging_routes_messages(tmp_path, capsys):
    debug_log = tmp_path / "debug.log"
    warnings_errors_log = tmp_path / "warnings_errors.log"
    console_log = tmp_path / "console.log"

    log.configure_run_logging(
        debug_log_path=debug_log,
        warnings_errors_log_path=warnings_errors_log,
        console_log_path=console_log,
        console_verbose=False,
    )
    try:
        log.debug("hidden debug")
        log.verbose("hidden verbose")
        log.progress("visible progress")
        log.warning("visible warning")
        log.error("visible error")
        print("captured print debug")
        print("[WARN] captured print warning")
        sys.stderr.write("captured stderr error\n")
    finally:
        log.shutdown_run_logging()

    captured = capsys.readouterr()
    assert "visible progress" in captured.out
    assert "visible warning" in captured.out
    assert "visible error" in captured.out
    assert "captured print warning" in captured.out
    assert "captured stderr error" in captured.out
    assert "hidden debug" not in captured.out
    assert "hidden verbose" not in captured.out
    assert "captured print debug" not in captured.out

    debug_text = debug_log.read_text(encoding="utf-8")
    assert "hidden debug" in debug_text
    assert "hidden verbose" in debug_text
    assert "visible progress" in debug_text
    assert "captured print debug" in debug_text

    warnings_errors_text = warnings_errors_log.read_text(encoding="utf-8")
    assert "visible warning" in warnings_errors_text
    assert "visible error" in warnings_errors_text
    assert "captured print warning" in warnings_errors_text
    assert "captured stderr error" in warnings_errors_text
    assert "hidden verbose" not in warnings_errors_text

    console_text = console_log.read_text(encoding="utf-8")
    assert "visible progress" in console_text
    assert "visible warning" in console_text
    assert "visible error" in console_text
    assert "hidden verbose" not in console_text


def test_solver_verbose_enables_verbose_console(tmp_path, capsys):
    log.configure_run_logging(
        debug_log_path=tmp_path / "debug.log",
        warnings_errors_log_path=tmp_path / "warnings_errors.log",
        console_verbose=True,
    )
    try:
        log.verbose("mirrored verbose")
    finally:
        log.shutdown_run_logging()

    assert "mirrored verbose" in capsys.readouterr().out


def test_solver_output_stays_off_console_when_solver_verbose_false(tmp_path, capsys):
    debug_log = tmp_path / "debug.log"
    console_log = tmp_path / "console.log"

    log.configure_run_logging(
        debug_log_path=debug_log,
        warnings_errors_log_path=tmp_path / "warnings_errors.log",
        console_log_path=console_log,
        console_verbose=False,
    )
    try:
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize((x - 1) ** 2), [])
        log.solve_with_logging(problem, echo_verbose=False, solver=cp.CLARABEL)
    finally:
        log.shutdown_run_logging()

    captured = capsys.readouterr()
    assert "CVXPY" not in captured.out
    assert "CVXPY" not in captured.err
    assert "CVXPY" in debug_log.read_text(encoding="utf-8")
    assert "CVXPY" not in console_log.read_text(encoding="utf-8")


def test_solver_output_mirrors_to_console_when_solver_verbose_true(tmp_path, capsys):
    log.configure_run_logging(
        debug_log_path=tmp_path / "debug.log",
        warnings_errors_log_path=tmp_path / "warnings_errors.log",
        console_verbose=True,
    )
    try:
        x = cp.Variable()
        problem = cp.Problem(cp.Minimize((x - 1) ** 2), [])
        log.solve_with_logging(problem, echo_verbose=True, solver=cp.CLARABEL)
    finally:
        log.shutdown_run_logging()

    assert "CVXPY" in capsys.readouterr().out


def test_solve_time_limit_hours_option_converts_to_seconds():
    assert log.solve_time_limit_seconds_from_options({"solve_time_limit_hours": 12}) == 43200.0
    assert log.solve_time_limit_seconds_from_options({"solve_time_limit_minutes": 2.5}) == 150.0


@pytest.mark.parametrize("value", [0, -1, True, "many"])
def test_solve_time_limit_option_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="solve_time_limit_hours"):
        log.solve_time_limit_seconds_from_options({"solve_time_limit_hours": value})


def test_default_solve_time_limit_adds_mosek_params_only_for_mosek():
    previous = log.get_solve_time_limit_seconds()
    try:
        log.set_solve_time_limit_seconds(43200)

        mosek_kwargs = log._solve_kwargs_with_default_time_limit({"solver": "MOSEK"})
        assert mosek_kwargs["mosek_params"] == {
            "MSK_DPAR_OPTIMIZER_MAX_TIME": 43200.0,
            "MSK_DPAR_MIO_MAX_TIME": 43200.0,
        }

        clarabel_kwargs = log._solve_kwargs_with_default_time_limit({"solver": cp.CLARABEL})
        assert "mosek_params" not in clarabel_kwargs
    finally:
        log.set_solve_time_limit_seconds(previous)


def test_default_solve_time_limit_preserves_explicit_mosek_params():
    previous = log.get_solve_time_limit_seconds()
    try:
        log.set_solve_time_limit_seconds(43200)

        kwargs = log._solve_kwargs_with_default_time_limit(
            {
                "solver": "MOSEK",
                "mosek_params": {"MSK_DPAR_OPTIMIZER_MAX_TIME": 10},
            }
        )

        assert kwargs["mosek_params"]["MSK_DPAR_OPTIMIZER_MAX_TIME"] == 10
        assert kwargs["mosek_params"]["MSK_DPAR_MIO_MAX_TIME"] == 43200.0
    finally:
        log.set_solve_time_limit_seconds(previous)


def test_solution_warning_summary_filters_tiny_battery_command_adjustments(tmp_path):
    warnings_errors_log = tmp_path / "warnings_errors.log"
    sol = SimpleNamespace(
        validation_warnings={
            "battery_simultaneous_command_netted": {
                "message": "Simultaneous battery charge and discharge commands were netted.",
                "count": 26,
                "max_amount": 1.6924e-7,
            },
            "battery_charge_command_reduced": {
                "message": "Battery charge command was reduced by charge power or SOC headroom.",
                "count": 1,
                "max_amount": 3.4e-5,
            },
            "battery_discharge_command_reduced": {
                "message": "Battery discharge command was reduced by discharge power or SOC availability.",
                "count": 1,
                "max_amount": 0.5,
            },
        },
        fit_range_warnings={},
        validation_errors={},
        failure_reason="",
    )

    row = summarize_solution("fipspo_ti", "FiPSPo-TI", sol)
    assert row["validation_warning_count"] == 1

    log.configure_run_logging(
        debug_log_path=tmp_path / "debug.log",
        warnings_errors_log_path=warnings_errors_log,
        console_verbose=False,
    )
    try:
        _log_solution_quality("FiPSPo-TI", sol)
    finally:
        log.shutdown_run_logging()

    warnings_text = warnings_errors_log.read_text(encoding="utf-8")
    assert "Simultaneous battery charge and discharge commands were netted" not in warnings_text
    assert "Battery charge command was reduced" not in warnings_text
    assert "Battery discharge command was reduced" in warnings_text


def test_fit_warning_log_includes_bound_side_and_recommendation(tmp_path):
    warnings_errors_log = tmp_path / "warnings_errors.log"
    sol = SimpleNamespace(
        validation_warnings={},
        fit_range_warnings={
            "wind_speed_outside_fit_range": {
                "message": "Optimizer ship speed is outside the wind model fit range.",
                "count": 2,
                "max_amount": 0.5,
                "bound_side": "lower_and_upper",
                "recommendation": (
                    "decrease [fit_range].lower_speed_factor and "
                    "increase [fit_range].upper_speed_factor"
                ),
            },
        },
        validation_errors={},
        failure_reason="",
    )

    log.configure_run_logging(
        debug_log_path=tmp_path / "debug.log",
        warnings_errors_log_path=warnings_errors_log,
        console_verbose=False,
    )
    try:
        _log_solution_quality("FiPSPo-TI", sol)
    finally:
        log.shutdown_run_logging()

    warnings_text = warnings_errors_log.read_text(encoding="utf-8")
    assert "bound=lower and upper out-of-bounds" in warnings_text
    assert (
        "recommendation=decrease [fit_range].lower_speed_factor and "
        "increase [fit_range].upper_speed_factor"
    ) in warnings_text
