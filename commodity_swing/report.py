from __future__ import annotations

import pandas as pd

from .backtest import BacktestResult


def format_report(result: BacktestResult, last_n: int = 10) -> str:
    start = result.equity.index[0].date()
    end = result.equity.index[-1].date()
    rows = [
        ("Trades", f"{result.total_trades}"),
        ("Win rate", f"{result.win_rate:.1%}"),
        ("Average trade", f"{result.avg_return:.2%}"),
        ("Total return", f"{result.total_return:.2%}"),
        ("Annualized return", f"{result.annualized_return:.2%}"),
        ("Buy and hold", f"{result.buy_hold_return:.2%}"),
        ("Profit factor", f"{result.profit_factor:.2f}"),
        ("Max drawdown", f"{result.max_drawdown:.2%}"),
        ("Sharpe ratio", f"{result.sharpe:.2f}"),
        ("Time in market", f"{result.exposure:.1%}"),
    ]
    width = max(len(label) for label, _ in rows)
    lines = [f"=== {result.symbol} backtest ({start} -> {end}) ==="]
    lines += [f"{label:<{width}}  {value}" for label, value in rows]

    trades = result.trades
    if trades.empty or last_n <= 0:
        return "\n".join(lines)

    reasons = ", ".join(
        f"{reason}: {count}" for reason, count in trades["reason"].value_counts().items()
    )
    recent = trades.tail(last_n).copy()
    recent["entry_date"] = recent["entry_date"].dt.date
    recent["exit_date"] = recent["exit_date"].dt.date
    recent["pnl"] = recent["pnl"].map("{:+.2%}".format)
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        table = recent.to_string(index=False)
    lines += ["", f"Exit reasons: {reasons}", "", f"Last {len(recent)} trades:", table]
    return "\n".join(lines)
