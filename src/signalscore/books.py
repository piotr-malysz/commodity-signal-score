"""From signals to books: added up, counted as votes, held only where they agree, or with a veto."""
import numpy as np
import pandas as pd

from .config import OUTER, ROUND_TRIP_BP, TARGET, YEAR
from .prices import Panel


def complete(signals: dict[str, np.ndarray], names) -> np.ndarray:
    """Markets for which every one of these signals is known."""
    return np.logical_and.reduce([np.isfinite(signals[n]) for n in names])


def alone(signals: dict[str, np.ndarray], name: str, ok: np.ndarray) -> np.ndarray:
    return np.where(ok, signals[name], 0.0)


def rescaled(w: np.ndarray, p: Panel) -> np.ndarray:
    """Every month set to the target volatility, measured on what today's positions did over the past year."""
    out, r = np.zeros(w.shape), np.nan_to_num(p.r)
    for i, a in enumerate(p.ends[:-1]):
        level = (r[a - YEAR + 1:a + 1] @ w[i]).std() * np.sqrt(YEAR)
        if level > 0:
            out[i] = TARGET * w[i] / level
    return out


def sized(side: np.ndarray, p: Panel) -> np.ndarray:
    """Positions in proportion to signal / volatility, at the target volatility."""
    vol = p.vol[p.ends[:-1]]
    return rescaled(np.where(side != 0, side / np.where(vol > 0, vol, np.inf), 0.0), p)


def agree(signals: dict[str, np.ndarray], names, ok: np.ndarray, least: int | None = None) -> np.ndarray:
    """Long or short where at least ``least`` of the signals say so, by default all of them; flat elsewhere."""
    votes = np.array([np.sign(alone(signals, n, ok)) for n in names])
    least = len(names) if least is None else least
    return ((votes > 0).sum(axis=0) >= least).astype(float) - ((votes < 0).sum(axis=0) >= least)


def veto(signals: dict[str, np.ndarray], ok: np.ndarray) -> np.ndarray:
    """The trend, but nothing that stands against an outer fifth of the season (Baltas 2016)."""
    trend, season = alone(signals, "trend", ok), alone(signals, "season", ok)
    return np.where(trend * season < -OUTER, 0.0, trend)


def costs(held: np.ndarray, p: Panel) -> dict[str, np.ndarray]:
    """What trades and rolls cost a day. ``held`` are the positions over each day; a new one is traded at the close
    before it earns."""
    round_trip = 1e-4 * np.array([ROUND_TRIP_BP[s] for s in p.sector])
    return {"trades": np.abs(np.diff(held, axis=0, append=held[-1:])) @ round_trip / 2,
            "rolls": (np.abs(held) * p.rolled) @ round_trip}


def run(w: np.ndarray, p: Panel, wait: int = 1) -> pd.DataFrame:
    """Daily result of positions that are fixed at the month ends and traded ``wait`` closes later: before costs, and
    the costs."""
    held = np.zeros(p.r.shape)
    for i, (a, b) in enumerate(zip(p.ends[:-1], p.ends[1:], strict=True)):
        held[a + 1 + wait:b + 1 + wait] = w[i]
    return pd.DataFrame({"gross": (held * np.nan_to_num(p.r)).sum(axis=1)} | costs(held, p), p.days).iloc[p.first:]


def monthly(daily: pd.DataFrame, times: float = 1.0) -> pd.Series:
    """Result of every month after ``times`` the assumed costs."""
    net = daily["gross"] - times * (daily["trades"] + daily["rolls"])
    return net.groupby(net.index.to_period("M")).sum()
