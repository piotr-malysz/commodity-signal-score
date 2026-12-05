from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .benchmark import format_benchmark, random_entry_benchmark
from .config import DIRECTIONS, StrategyConfig
from .data import download_ohlcv, load_csv
from .model import CommoditySwingModel
from .report import format_report, format_walk_forward_report
from .spa import buy_hold_returns, format_spa, grid_returns, spa_test
from .walkforward import OBJECTIVES, WalkForwardConfig, walk_forward


def build_parser() -> argparse.ArgumentParser:
    defaults = StrategyConfig()
    wf_defaults = WalkForwardConfig()
    parser = argparse.ArgumentParser(
        prog="commodity-swing",
        description="Backtest a swing-trading model on a commodity ETF.",
    )
    parser.add_argument("--symbol", default="UNG", help="ticker symbol (default: UNG)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--period", help="yfinance period, e.g. 3y or max (default: 5y, or max with --walk-forward)"
    )
    source.add_argument("--csv", type=Path, help="read OHLCV data from a CSV file instead")
    parser.add_argument(
        "--direction",
        choices=DIRECTIONS,
        default=defaults.direction,
        help="which side to trade (default: both)",
    )
    parser.add_argument("--min-score", type=int, default=defaults.min_score)
    parser.add_argument("--min-hold", type=int, default=defaults.min_hold_days)
    parser.add_argument("--max-hold", type=int, default=defaults.max_hold_days)
    parser.add_argument("--stop-atr", type=float, default=defaults.atr_stop_mult)
    parser.add_argument("--target-atr", type=float, default=defaults.atr_target_mult)
    parser.add_argument(
        "--cost", type=float, default=defaults.cost_per_side, help="cost per side, 0.0005 = 5 bps"
    )
    parser.add_argument("--trades", type=int, default=10, help="number of recent trades to show")
    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        metavar="N",
        help="compare the entries with N random-entry backtests (same exits, stops and costs)",
    )

    parser.add_argument(
        "--spa",
        type=int,
        default=0,
        metavar="N",
        help="data-snooping check of the grid: Reality Check and SPA with N bootstrap draws",
    )

    wf = parser.add_argument_group(
        "walk-forward", "re-optimize min-score, stop-atr and target-atr on each training window"
    )
    wf.add_argument("--walk-forward", action="store_true", help="run a walk-forward analysis")
    wf.add_argument("--train-years", type=int, default=wf_defaults.train_years)
    wf.add_argument("--test-years", type=int, default=wf_defaults.test_years)
    wf.add_argument(
        "--rolling", action="store_true", help="use a rolling instead of an anchored train window"
    )
    wf.add_argument("--objective", choices=sorted(OBJECTIVES), default=wf_defaults.objective)
    wf.add_argument(
        "--min-trades",
        type=int,
        default=wf_defaults.min_trades,
        help="minimum training trades for a parameter set to be eligible",
    )
    wf.add_argument(
        "--seasonal-months",
        type=int,
        default=wf_defaults.seasonal_months,
        help="number of strong and weak months to estimate",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = StrategyConfig(
            direction=args.direction,
            min_score=args.min_score,
            min_hold_days=args.min_hold,
            max_hold_days=args.max_hold,
            atr_stop_mult=args.stop_atr,
            atr_target_mult=args.target_atr,
            cost_per_side=args.cost,
        )
        if args.csv:
            data = load_csv(args.csv)
        else:
            period = args.period or ("max" if args.walk_forward else "5y")
            data = download_ohlcv(args.symbol, period)

        if args.walk_forward:
            wf_config = WalkForwardConfig(
                train_years=args.train_years,
                test_years=args.test_years,
                anchored=not args.rolling,
                seasonal_months=args.seasonal_months,
                min_trades=args.min_trades,
                objective=args.objective,
            )
            result = walk_forward(data, args.symbol, config, wf_config)
            report = format_walk_forward_report(result, last_n=args.trades)
        else:
            model = CommoditySwingModel(data, args.symbol, config)
            backtest = model.backtest()
            report = format_report(backtest, last_n=args.trades, direction=args.direction)
            if args.spa:
                rets = grid_returns(data, args.symbol, config)
                hold = buy_hold_returns(data, rets.index)
                report += "\n\n" + format_spa(spa_test(rets, draws=args.spa))
                hold_test = spa_test(rets, draws=args.spa, benchmark=hold)
                report += "\n\n" + format_spa(hold_test, against="buy-and-hold")
            if args.benchmark:
                bench = random_entry_benchmark(
                    model.signals, config, model.symbol, draws=args.benchmark
                )
                report += "\n\n" + format_benchmark(bench)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0
