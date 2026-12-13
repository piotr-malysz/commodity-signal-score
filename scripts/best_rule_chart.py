"""Best rule of the 27-set grid against holding the ETF, full history; the README chart.

python scripts/best_rule_chart.py results/best_rule_vs_hold.png
Downloads each ETF from Yahoo Finance, runs the default grid in both directions with default
costs and prints the Sharpe ratios and SPA p-values behind the README table.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

from commodity_swing import StrategyConfig, download_ohlcv
from commodity_swing.spa import buy_hold_returns, grid_returns, spa_test

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RULE, HOLD = "#2a78d6", "#eb6834"
ETFS = ["GLD", "SLV", "USO", "DBA", "UNG"]
TITLE = (
    "Best of 27 swing rules against holding the ETF, full history, both directions, costs included"
)


def main(out: str) -> None:
    fig, axes = plt.subplots(1, len(ETFS), figsize=(16, 3.9))
    fig.patch.set_facecolor(SURFACE)
    for ax, sym in zip(axes, ETFS, strict=True):
        data = download_ohlcv(sym, period="max")
        rets = grid_returns(data, sym, StrategyConfig())
        hold = buy_hold_returns(data, rets.index)
        cash = spa_test(rets, draws=1000)
        vs_hold = spa_test(rets, draws=1000, benchmark=hold)
        best = rets[cash.best]
        hold_sr = hold.mean() / hold.std(ddof=1) * np.sqrt(252)
        print(
            f"{sym} {rets.index[0].date()}..{rets.index[-1].date()}: "
            f"best vs cash Sharpe {cash.best_sharpe:.2f} (RC p {cash.p_reality_check:.3f}, "
            f"SPA p {cash.p_spa:.3f}); vs holding excess Sharpe {vs_hold.best_sharpe:.2f} "
            f"(RC p {vs_hold.p_reality_check:.3f}, SPA p {vs_hold.p_spa:.3f}); "
            f"hold Sharpe {hold_sr:.2f}"
        )

        ax.set_facecolor(SURFACE)
        ax.plot((1 + hold).cumprod(), color=HOLD, lw=1.4, label="buy and hold")
        ax.plot((1 + best).cumprod(), color=RULE, lw=1.4, label="best rule of the grid")
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        subs = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0) if hi / lo < 5 else (1.0, 2.0, 5.0)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(mdates.YearLocator(6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.margins(x=0.01)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_title(sym, loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("growth of 1, log scale", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    fig.suptitle(TITLE, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=110, facecolor=SURFACE)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/best_rule_vs_hold.png")
