"""The figures of the study, from the tables in results/."""
from pathlib import Path

import numpy as np
import pandas as pd

from .after import BOOKS, ORDER
from .config import FIGURES, RESULTS, SAMPLES, STOP_ATRS, YAHOO_TO
from .study import monthly_results
from .theory import share_kept

INK, INK_SECONDARY, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, QUIET, VIOLET, GREEN = "#2a78d6", "#eb6834", "#a3a19a", "#6a4ce2", "#00997b"
DPI = 160
STYLE = {"font.family": "DejaVu Sans", "text.hinting": "default", "figure.dpi": 100}      # the same on every machine
COLORS = {"research": BLUE, "holdout": ORANGE, "later": ORANGE}       # orange: years that were scored once
FILL = {"research": BLUE, "holdout": ORANGE, "later": SURFACE}        # hollow: from 2020
MINUS = "\N{MINUS SIGN}"


def _axes(width: float, height: float, columns: int = 1, grid: str = "y", **kwargs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, columns, figsize=(width, height), facecolor=SURFACE, layout="constrained", **kwargs)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    return fig, axes


def _save(fig, file: str) -> Path:
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / file, dpi=DPI)
    plt.close(fig)
    return FIGURES / file


def _years(sample: str) -> str:
    s = SAMPLES[sample]
    return f"{s.start[:4]} to {s.end[:4]}"


def _read(sample: str, table: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / sample / f"{table}.csv")


def _signed(v: float, digits: int = 0) -> str:
    return f"{v:+.{digits}f}".replace("-", MINUS)


def _dots(ax, x, y, sample: str, size: float = 46, **kwargs) -> None:
    ax.scatter(x, y, s=size, facecolor=FILL[sample], edgecolor=COLORS[sample] if sample == "later" else SURFACE,
               linewidth=1.6 if sample == "later" else 1.0, zorder=3, **kwargs)


def waiting(top: float = 2.2) -> Path:
    """What is left of the Sharpe ratio of the votes once a book waits until all signals agree."""
    fig, ax = _axes(9, 4.8)
    k = np.arange(1, 7)
    kept = [share_kept(n) for n in k]
    ax.plot(k, kept, color=INK, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, zorder=2)
    for n, v in zip(k, kept, strict=True):
        ax.annotate(f"{v:.2f}", (n, v), xytext=(-4 if n > 1 else 0, -15), textcoords="offset points", ha="center",
                    fontsize=9, color=INK)
    for shift, sample in zip((0.10, 0.20, 0.30), ("research", "holdout", "later"), strict=True):
        d = _read(sample, "waiting_mean").query("rule == 'all agree' and k != '3 and 4'")
        x = d["k"].astype(int) + shift
        ax.vlines(x, d["lo90"], d["hi90"].clip(upper=top), color=COLORS[sample], linewidth=2)
        _dots(ax, x, d["kept"], sample, label=_years(sample))
        for a, high in zip(x[d["hi90"] > top], d["hi90"][d["hi90"] > top], strict=True):
            ax.annotate(f"up to {high:.1f}", (a, top), xytext=(6, -10), textcoords="offset points", fontsize=9,
                        color=INK_SECONDARY)
    ax.annotate("formula for independent signals", (5.5, (kept[4] + kept[5]) / 2), xytext=(6, 8), fontsize=9.5,
                textcoords="offset points", color=INK, ha="left")
    ax.set_xticks(k)
    ax.set_xlim(0.8, 6.9)
    ax.set_ylim(0.2, top)
    ax.set_xlabel("number of signals that have to agree", fontsize=9.5, color=INK_SECONDARY)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    ax.set_title("What is left of the Sharpe ratio once a book waits until all signals agree, 1 = votes added up",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "waiting.png")


def hypotheses() -> Path:
    """Every hypothesis that compares books, in the sample on which it was made and in those that were scored once."""
    names = {"H1": "The calendar alone", "H2": "Score of trend, season and carry\nminus the trend",
             "H3": "Adding up minus waiting\n(main test)", "H4": "Strength minus votes",
             "H6": "Score minus the rule\nwith the best past",
             "H7": "Stop at 2 ATR minus no stop\n(front contracts, to 2026)"}
    tables = {s: _read(s, "verdicts").set_index("hypothesis") for s in ("research", "holdout", "later")}
    fig, ax = _axes(9, 5.4, grid="x")
    for shift, (sample, t) in zip((-0.22, 0.0, 0.22), tables.items(), strict=True):
        have = [h for h in names if h in t.index]
        y = np.array([list(names).index(h) for h in have]) + shift
        ax.hlines(y, t.loc[have, "lo90"], t.loc[have, "hi90"], color=COLORS[sample], linewidth=2)
        _dots(ax, t.loc[have, "estimate"], y, sample, label=_years(sample))
    ax.axvline(0, color=INK_SECONDARY, linewidth=0.9)
    ax.set_yticks(range(len(names)), names.values(), color=INK, fontsize=9.5)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], [_signed(v, 1) if v else "0" for v in (-1, -0.5, 0, 0.5, 1)])
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    ax.set_title("Sharpe ratio after costs, or difference of two, with 90% intervals", loc="left", fontsize=11,
                 color=INK)
    return _save(fig, "hypotheses.png")


def results() -> Path:
    """Forty-three years of four books, added up month by month."""
    net = pd.concat([monthly_results(s, RESULTS) for s in ORDER])
    x = 100 * net.cumsum()
    days = x.index.to_timestamp("M")
    fig, ax = _axes(9, 4.9)
    ax.axvspan(pd.Timestamp(SAMPLES["research"].start), pd.Timestamp(SAMPLES["research"].end), color=BLUE, alpha=0.07,
               linewidth=0)
    ax.text(pd.Timestamp("2001-12-01"), 0.97, "the rules were made\non these years", va="top", fontsize=9,
            color=INK_SECONDARY, transform=ax.get_xaxis_transform())
    lines = {"trend": INK, "score of three": VIOLET, "all three agree": QUIET, "season": GREEN}
    called = {"trend": "trend alone", "score of three": "trend + season + carry", "season": "season alone",
              "all three agree": "only where\nall three agree"}
    for book, color in lines.items():
        ax.plot(days, x[BOOKS[book]], color=color, linewidth=1.8)
    ends = pd.Series({book: x[BOOKS[book]].iloc[-1] for book in lines}).sort_values()
    at = ends.to_numpy().copy()
    for k in range(1, len(at)):
        at[k] = max(at[k], at[k - 1] + 27)
    for (book, _), y in zip(ends.items(), at, strict=True):
        ax.annotate(called[book], (days[-1], y), xytext=(6, 0 if book != "all three agree" else -6), va="center",
                    textcoords="offset points", fontsize=9.5, color=INK_SECONDARY if lines[book] == QUIET else
                    lines[book])
    ax.set_xlim(pd.Timestamp("1980-06-01"), pd.Timestamp("2033-06-01"))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(1985, 2025, 5)], [str(y) for y in range(1985, 2025, 5)])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%".replace("-", MINUS))
    ax.set_title("Results after costs at 10% volatility a year, added up", loc="left", fontsize=11, color=INK)
    return _save(fig, "results.png")


def votes() -> Path:
    """The next month of a market by the number of signals for and against it."""
    t = _read("after", "by_votes")
    fig, ax = _axes(9, 4.8)
    d = t[t["sample"] == "all years"]
    ax.fill_between(d["votes"], d["lo90"], d["hi90"], color=QUIET, alpha=0.20, linewidth=0)
    ax.plot(d["votes"], d["bp"], color=INK, linewidth=2.4, label="all years", zorder=2)
    for shift, sample in zip((-0.09, 0.09, 0.27), ("holdout", "research", "later"), strict=True):
        g = t[t["sample"] == sample]
        ax.vlines(g["votes"] + shift, g["lo90"], g["hi90"], color=COLORS[sample], linewidth=1.6)
        _dots(ax, g["votes"] + shift, g["bp"], sample, label=_years(sample))
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_xticks([-4, -2, 0, 2, 4], ["all four short", "three short,\none long", "two against two",
                                      "three long,\none short", "all four long"])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} bp".replace("-", MINUS))
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.4)
    ax.set_title("Return of a market in the next month, by what trend, season, carry and chart said about it",
                 loc="left", fontsize=11, color=INK)
    return _save(fig, "votes.png")


def rules() -> Path:
    """The Sharpe ratio of every rule in the research sample against the holdout."""
    t = _read("after", "rules").set_index("rule")
    rank = _read("after", "rank_correlation").set_index("sample").loc["research", "holdout"]
    kinds = {"all agree:": (QUIET, "waits until all agree", QUIET),
             "all but one:": (QUIET, "waits until all but one agree", SURFACE),
             "score:": (VIOLET, "adds up strengths", VIOLET), "votes:": (VIOLET, "adds up votes", SURFACE),
             "alone:": (INK, "one signal alone", INK),
             "trend, vetoed": (INK, "trend with a veto by the season", SURFACE)}
    fig, ax = _axes(9, 5.2, grid="both")
    x, y = t["research"], t["holdout"]
    for kind, (color, label, fill) in kinds.items():
        mine = t.index.str.startswith(kind)
        ax.scatter(x[mine], y[mine], s=44, facecolor=fill, edgecolor=color, linewidth=1.5, zorder=3, label=label)
    for book, text, offset, side in ((BOOKS["trend"], "trend", (-8, -3), "right"),
                                     (BOOKS["season"], "season", (8, -3), "left"),
                                     (BOOKS["carry"], "carry", (-8, -3), "right"),
                                     (BOOKS["chart"], "chart", (8, -3), "left"),
                                     (BOOKS["score of three"], "trend + season + carry,\nbest of the research years",
                                      (8, -9), "left")):
        ax.annotate(text, (x[book], y[book]), xytext=offset, textcoords="offset points", ha=side, fontsize=9,
                    color=INK)
    ax.set_xlim(right=1.29)
    ax.set_xlabel(f"Sharpe ratio, {_years('research')}", fontsize=9.5, color=INK_SECONDARY)
    ax.set_ylabel(f"Sharpe ratio, {_years('holdout')}", fontsize=9.5, color=INK_SECONDARY)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    ax.set_title(f"All {len(t)} rules in two samples: the correlation of their ranks is {rank:.2f}", loc="left",
                 fontsize=11, color=INK)
    return _save(fig, "rules.png")


def stops() -> Path:
    """What an ATR stop adds to the score of trend and season, by the price at which it is filled."""
    fills = {"at the stop": ("filled at the stop", ORANGE), "at the stop, a tenth of an ATR of slippage":
             ("a tenth of an ATR worse", QUIET), "at the next close": ("at the next close", BLUE)}
    fig, axes = _axes(10, 4.1, 2, sharey=True)
    for ax, sample, years in zip(axes, ("research", "later"), (_years("research"), f"2020 to {YAHOO_TO[:4]}"),
                                 strict=True):
        t = pd.read_csv(RESULTS / sample / "yahoo" / "stops.csv").set_index(["filled", "stop_atrs"])["estimate"]
        for k, (fill, (label, color)) in enumerate(fills.items()):
            x, y = np.arange(len(STOP_ATRS)) + 0.27 * (k - 1), [t[fill, a] for a in STOP_ATRS]
            ax.bar(x, y, width=0.25, color=color, label=label)
            for a, b in zip(x, y, strict=True):
                ax.annotate(_signed(b, 2), (a, max(b, 0)), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=9, color=INK)
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
        ax.set_xticks(range(len(STOP_ATRS)), [f"{a:g} ATR" for a in STOP_ATRS], fontsize=10, color=INK)
        ax.yaxis.set_major_formatter(lambda v, _: _signed(v, 1) if abs(v) > 1e-9 else "0")
        ax.set_title(years, loc="left", fontsize=10, color=INK)
    axes[1].legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=INK, borderaxespad=0)
    fig.suptitle("What a stop adds to the Sharpe ratio of the score of trend and season, by the price of the exit",
                 x=0.01, ha="left", fontsize=11, color=INK)
    return _save(fig, "stops.png")


def study_figures() -> list[Path]:
    """All figures; the tables of every sample have to be there."""
    return [waiting(), hypotheses(), results(), votes(), rules(), stops()]
