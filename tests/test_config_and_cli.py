from __future__ import annotations

import pandas as pd
import pytest

from commodity_swing import StrategyConfig
from commodity_swing.cli import main


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_hold_days": 10, "max_hold_days": 5},
        {"min_hold_days": 0},
        {"min_score": 0},
        {"min_score": 8},
        {"rsi_oversold": 70, "rsi_overbought": 65},
        {"cci_oversold": 100, "cci_overbought": 100},
        {"atr_stop_mult": 0},
        {"min_size": 2.0, "max_size": 1.0},
        {"cost_per_side": -0.001},
        {"rsi_period": 1},
        {"direction": "sideways"},
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        StrategyConfig(**overrides)


def test_cli_runs_on_csv(ohlcv: pd.DataFrame, tmp_path, capsys) -> None:
    path = tmp_path / "ung.csv"
    ohlcv.to_csv(path)
    assert main(["--symbol", "UNG", "--csv", str(path), "--trades", "3"]) == 0
    output = capsys.readouterr().out
    assert "UNG backtest" in output
    assert "Profit factor" in output
    assert "Long vs short" in output


def test_cli_long_only(ohlcv: pd.DataFrame, tmp_path, capsys) -> None:
    path = tmp_path / "ung.csv"
    ohlcv.to_csv(path)
    assert main(["--csv", str(path), "--direction", "long", "--min-score", "4"]) == 0
    output = capsys.readouterr().out
    assert "long only" in output
    assert " SHORT " not in output.split("Exit reasons")[-1]


def test_cli_walk_forward_on_csv(long_ohlcv: pd.DataFrame, tmp_path, capsys) -> None:
    path = tmp_path / "ung.csv"
    long_ohlcv.to_csv(path)
    argv = ["--csv", str(path), "--walk-forward", "--train-years", "3", "--min-trades", "3"]
    assert main(argv) == 0
    output = capsys.readouterr().out
    assert "UNG walk-forward" in output
    assert "Fixed model" in output
    assert "Walk-forward long vs short" in output


def test_cli_reports_errors(tmp_path, capsys) -> None:
    assert main(["--csv", str(tmp_path / "missing.csv")]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_rejects_invalid_config(ohlcv: pd.DataFrame, tmp_path, capsys) -> None:
    path = tmp_path / "ung.csv"
    ohlcv.to_csv(path)
    assert main(["--csv", str(path), "--min-hold", "40"]) == 1
    assert "min_hold_days" in capsys.readouterr().err
