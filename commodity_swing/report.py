from __future__ import annotations

import pandas as pd

from .backtest import BacktestResult
from .walkforward import WalkForwardResult

DISPLAY = {"display.width": 200, "display.max_columns": 50}


def _table(frame: pd.DataFrame, index: bool = False) -> str:
    options = [item for pair in DISPLAY.items() for item in pair]
    with pd.option_context(*options):
        return frame.to_string(index=index)


def _pct(value: float, digits: int = 2) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}%}"


def _num(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:.2f}"


def _period(result: BacktestResult) -> str:
    return f"{result.equity.index[0].date()} -> {result.equity.index[-1].date()}"


def format_side_table(result: BacktestResult) -> str:
    sides = result.by_side()
    view = pd.DataFrame(
        {
            "trades": sides["trades"].astype(int),
            "win_rate": sides["win_rate"].map(lambda v: _pct(v, 1)),
            "avg_trade": sides["avg_return"].map(_pct),
            "compounded": sides["compounded_return"].map(_pct),
            "profit_factor": sides["profit_factor"].map(_num),
            "avg_hold": sides["avg_hold_days"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}"),
        },
        index=sides.index,
    )
    return _table(view, index=True)


def _direction_label(direction: str) -> str:
    return "" if direction == "both" else f", {direction} only"


def format_report(result: BacktestResult, last_n: int = 10, direction: str = "both") -> str:
    rows = [
        ("Trades", f"{result.total_trades}"),
        ("Win rate", _pct(result.win_rate, 1)),
        ("Average trade", _pct(result.avg_return)),
        ("Total return", _pct(result.total_return)),
        ("Annualized return", _pct(result.annualized_return)),
        ("Buy and hold", _pct(result.buy_hold_return)),
        ("Profit factor", _num(result.profit_factor)),
        ("Max drawdown", _pct(result.max_drawdown)),
        ("Sharpe ratio", _num(result.sharpe)),
        ("Time in market", _pct(result.exposure, 1)),
    ]
    width = max(len(label) for label, _ in rows)
    lines = [f"=== {result.symbol} backtest ({_period(result)}{_direction_label(direction)}) ==="]
    lines += [f"{label:<{width}}  {value}" for label, value in rows]

    if not result.trades.empty:
        lines += ["", "Long vs short:", format_side_table(result)]
        lines += _trade_details(result.trades, last_n)
    return "\n".join(lines)


def _trade_details(trades: pd.DataFrame, last_n: int) -> list[str]:
    reasons = ", ".join(
        f"{reason}: {count}" for reason, count in trades["reason"].value_counts().items()
    )
    lines = ["", f"Exit reasons: {reasons}"]
    if last_n > 0:
        recent = trades.tail(last_n).copy()
        recent["entry_date"] = recent["entry_date"].dt.date
        recent["exit_date"] = recent["exit_date"].dt.date
        recent["entry_price"] = recent["entry_price"].map("{:.4f}".format)
        recent["exit_price"] = recent["exit_price"].map("{:.4f}".format)
        recent["size"] = recent["size"].map("{:.2f}".format)
        recent["pnl"] = recent["pnl"].map("{:+.2%}".format)
        lines += ["", f"Last {len(recent)} trades:", _table(recent)]
    return lines


def _comparison(result: WalkForwardResult) -> str:
    def column(backtest: BacktestResult) -> dict[str, str]:
        return {
            "Trades": f"{backtest.total_trades}",
            "Win rate": _pct(backtest.win_rate, 1),
            "Total return": _pct(backtest.total_return),
            "Annualized return": _pct(backtest.annualized_return),
            "Max drawdown": _pct(backtest.max_drawdown),
            "Sharpe ratio": _num(backtest.sharpe),
            "Profit factor": _num(backtest.profit_factor),
            "Time in market": _pct(backtest.exposure, 1),
        }

    frame = pd.DataFrame(
        {
            "Walk-forward": column(result.out_of_sample),
            "Fixed model": column(result.baseline),
        }
    )
    frame.loc["Buy and hold"] = [_pct(result.out_of_sample.buy_hold_return)] * 2
    return _table(frame, index=True)


def format_walk_forward_report(result: WalkForwardResult, last_n: int = 10) -> str:
    oos = result.out_of_sample
    folds = result.folds_frame()
    score_column = f"train_{result.objective}"
    folds[score_column] = folds[score_column].map(_num)
    folds["train_dsr"] = folds["train_dsr"].map(lambda v: _pct(v, 0))
    folds["test_return"] = folds["test_return"].map(_pct)

    details = f"{_period(oos)}, {len(result.folds)} folds"
    details += _direction_label(result.base_config.direction)
    lines = [
        f"=== {result.symbol} walk-forward ({details}) ===",
        "",
        "Parameters and seasonal months are chosen on each training window only.",
        f"train_dsr: deflated Sharpe ratio of the chosen set against all {result.n_trials} grid "
        "candidates,",
        "  the chance its training Sharpe is not selection luck (> 95% is the usual bar).",
        "",
        _table(folds),
        "",
        "Out-of-sample comparison on the same period:",
        "  Walk-forward = re-optimized each fold, seasonality estimated from training data",
        "  Fixed model  = default parameters with the hard-coded seasonal months",
        "",
        _comparison(result),
    ]
    if not result.baseline.trades.empty:
        lines += ["", "Fixed model long vs short:", format_side_table(result.baseline)]
    if not oos.trades.empty:
        lines += ["", "Walk-forward long vs short:", format_side_table(oos)]
        lines += _trade_details(oos.trades, last_n)
    return "\n".join(lines)
