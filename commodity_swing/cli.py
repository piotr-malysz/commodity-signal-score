from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import StrategyConfig
from .data import download_ohlcv, load_csv
from .model import CommoditySwingModel
from .report import format_report


def build_parser() -> argparse.ArgumentParser:
    defaults = StrategyConfig()
    parser = argparse.ArgumentParser(
        prog="commodity-swing",
        description="Backtest a swing-trading model on a commodity ETF.",
    )
    parser.add_argument("--symbol", default="UNG", help="ticker symbol (default: UNG)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--period", default="5y", help="yfinance period, e.g. 3y, 5y, max")
    source.add_argument("--csv", type=Path, help="read OHLCV data from a CSV file instead")
    parser.add_argument("--min-score", type=int, default=defaults.min_score)
    parser.add_argument("--min-hold", type=int, default=defaults.min_hold_days)
    parser.add_argument("--max-hold", type=int, default=defaults.max_hold_days)
    parser.add_argument("--stop-atr", type=float, default=defaults.atr_stop_mult)
    parser.add_argument("--target-atr", type=float, default=defaults.atr_target_mult)
    parser.add_argument(
        "--cost", type=float, default=defaults.cost_per_side, help="cost per side, 0.0005 = 5 bps"
    )
    parser.add_argument("--trades", type=int, default=10, help="number of recent trades to show")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = StrategyConfig(
            min_score=args.min_score,
            min_hold_days=args.min_hold,
            max_hold_days=args.max_hold,
            atr_stop_mult=args.stop_atr,
            atr_target_mult=args.target_atr,
            cost_per_side=args.cost,
        )
        data = load_csv(args.csv) if args.csv else download_ohlcv(args.symbol, args.period)
        result = CommoditySwingModel(data, args.symbol, config).backtest()
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_report(result, last_n=args.trades))
    return 0
