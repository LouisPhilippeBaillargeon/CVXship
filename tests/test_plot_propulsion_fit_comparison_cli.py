from pathlib import Path

import pytest

import plot_propulsion_fit_comparison as ppfc


def test_plot_propulsion_fit_requires_case_flag():
    with pytest.raises(SystemExit):
        ppfc._parse_args([])


def test_plot_propulsion_fit_accepts_big_plot_flag():
    args = ppfc._parse_args(["--case", "cases/sept-iles-gaspe", "--BIG"])

    assert args.plot_text_size == "big"


def test_plot_propulsion_fit_defaults_to_refitting_ship_model():
    args = ppfc._parse_args(["--case", "cases/sept-iles-gaspe"])

    assert args.new_ship is None


def test_plot_propulsion_fit_accepts_reuse_ship_flag():
    args = ppfc._parse_args(["--case", "cases/sept-iles-gaspe", "--reuse-ship"])

    assert args.new_ship is False


def test_plot_propulsion_fit_path_options_are_resolved_from_case_toml(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    args = ppfc._parse_args(["--case", str(case_dir)])

    options = ppfc._resolve_path_options(
        args,
        {
            "path_solution_json": "routes/path_solution.json",
        },
        case_dir,
    )

    assert options.path_generator == "saved"
    assert options.path_solution_json == (case_dir / "routes/path_solution.json").resolve()
