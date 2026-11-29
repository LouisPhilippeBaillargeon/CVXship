import pytest

import plot_wind_fit_comparison as pwfc


def test_plot_wind_fit_requires_case_flag():
    with pytest.raises(SystemExit):
        pwfc._parse_args([])


def test_plot_wind_fit_accepts_big_plot_flag():
    args = pwfc._parse_args(["--case", "cases/sept-iles-gaspe", "--BIG"])

    assert args.plot_text_size == "big"


def test_plot_wind_fit_accepts_dimension_override():
    args = pwfc._parse_args(
        ["--case", "cases/sept-iles-gaspe", "--dimensions", "1D"]
    )

    assert args.dimensions == "1D"


def test_plot_wind_fit_defaults_to_refitting_weather_models():
    args = pwfc._parse_args(["--case", "cases/sept-iles-gaspe"])

    assert args.new_weather is None


def test_plot_wind_fit_accepts_reuse_weather_flag():
    args = pwfc._parse_args(["--case", "cases/sept-iles-gaspe", "--reuse-weather"])

    assert args.new_weather is False


def test_plot_wind_fit_path_options_are_resolved_from_case_toml(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    args = pwfc._parse_args(["--case", str(case_dir)])

    options = pwfc._resolve_path_options(
        args,
        {
            "path_solution_json": "routes/path_solution.json",
        },
        case_dir,
    )

    assert options.path_generator == "saved"
    assert options.path_solution_json == (case_dir / "routes/path_solution.json").resolve()
