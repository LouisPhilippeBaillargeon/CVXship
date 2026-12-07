import csv
from pathlib import Path
from types import SimpleNamespace

from lib.experiment import RunContext, save_solution_record, write_fit_range_report, write_run_summary_files


def test_save_solution_record_writes_pickle_and_refreshes_summary(tmp_path):
    run_dir = tmp_path / "run"
    ctx = RunContext(
        case_dir=None,
        case_name="case",
        run_name="run",
        run_id="run",
        run_dir=run_dir,
        inputs_dir=run_dir / "inputs",
        plots_dir=run_dir / "plots",
        solutions_dir=run_dir / "solutions",
        cache_dir=run_dir / "cache",
        weather_files={},
        trajectory_generation_time_s=1.234,
    )
    ctx.solutions_dir.mkdir(parents=True)

    sol = SimpleNamespace(
        estimated_cost=12.5,
        solve_time=3.0,
        zone_membership_binary_count=18,
        first_stage_optimizer="FiPSPo-ST",
        solver_status="optimal",
        optimizer_estimated_cost=10.0,
        evaluation_delta_cost=2.5,
        is_valid=True,
    )

    row = save_solution_record(
        ctx,
        "fipspo_st",
        "FiPSPo-ST",
        sol,
        path_generation="shortest path",
        path_generation_time_s=0.5,
    )
    write_run_summary_files(ctx, [row])

    assert (ctx.solutions_dir / "fipspo_st.pkl").exists()
    assert (run_dir / "summary.csv").exists()
    assert (run_dir / "summary.json").exists()
    assert row["zone_membership_binary_count"] == 18
    assert row["path_generation"] == "shortest path"
    assert row["speed_power"] == "FiPSPo-ST"
    assert row["optimizer_estimated_cost"] == 10.0
    assert row["evaluation_delta_cost"] == 2.5
    assert row["path_generation_time_s"] == 0.5
    assert row["trajectory_generation_time_s"] == 1.234
    summary_csv = (run_dir / "summary.csv").read_text(encoding="utf-8")
    assert summary_csv.splitlines()[0].startswith(
        "path_generation,speed_power,path_generation_time_s"
    )
    assert "zone_membership_binary_count" in summary_csv
    assert "optimizer_estimated_cost" in summary_csv
    assert "evaluation_delta_cost" in summary_csv
    assert "path_generation_time_s" in summary_csv
    assert "trajectory_generation_time_s" in summary_csv
    assert "1.234" in summary_csv
    assert Path(row["solution_file"]) == Path("solutions/fipspo_st.pkl")


def test_fit_range_report_preserves_saved_comparisons_on_resume(tmp_path):
    ctx = SimpleNamespace(run_dir=tmp_path)
    spacs = {"key": "spacs", "label": "SPaCS"}
    previous = {"key": "greedy", "label": "Greedy"}
    failed = {"key": "jopspo_d", "label": "JoPSPo-D"}

    report = write_fit_range_report(ctx, [spacs], {
        "spacs": {"wind_speed": {
            "unit": "m/s", "non_port_min": 4.0, "non_port_max": 7.0,
            "fit_min": 3.0, "fit_max": 6.0, "sample_count": 2,
            "below_count": 0, "above_count": 1, "status": "above_range",
        }},
    })
    write_fit_range_report(ctx, [spacs, previous, failed], {"jopspo_d": {}})

    with report.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["key"] for row in rows] == ["spacs", "greedy", "jopspo_d"]
    assert [row["status"] for row in rows] == ["above_range", "not_recorded", "no_solution"]
    assert rows[0]["non_port_min"] == "4.0"
    assert rows[0]["non_port_max"] == "7.0"
    assert rows[0]["fit_max"] == "6.0"
    assert rows[2]["non_port_min"] == ""
