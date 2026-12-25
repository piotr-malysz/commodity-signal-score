"""What waiting for agreement costs, exactly, when signals say only long or short.

Each of k signals is long or short half of the time, and each one that points the same way as the trade adds the same to
its expected return. The books of all rules carry the same average risk."""
from itertools import product

import numpy as np


def patterns(k: int) -> np.ndarray:
    """Every way in which k signals can point: 2^k rows of -1 and 1."""
    return np.array(list(product((-1, 1), repeat=k)))


def share_kept(k: int, least: int | None = None, chance: np.ndarray | None = None) -> float:
    """Sharpe ratio of a book that trades only where at least ``least`` of the k signals agree, by default all of them,
    as a share of the Sharpe ratio of the votes added up. ``chance`` is how often each pattern occurs, by default all of
    them equally: then the signals are independent, and for all k the share is sqrt(k) * 2^((1 - k) / 2)."""
    s = patterns(k)
    least = k if least is None else least
    chance = np.full(len(s), 0.5**k) if chance is None else np.asarray(chance, dtype=float)
    votes = s.sum(axis=1)
    side = ((s > 0).sum(axis=1) >= least).astype(float) - ((s < 0).sum(axis=1) >= least)
    traded = chance @ side**2
    return float(chance @ (side * votes) / np.sqrt(traded * (chance @ votes**2))) if traded > 0 else 0.0


def worth(k: int, least: int | None = None) -> float:
    """How many signals a score would need to be as good as this rule: k^2 * 2^(1 - k) where all k have to agree."""
    return k * share_kept(k, least)**2


def seen(votes: np.ndarray) -> np.ndarray:
    """How often each pattern of ``patterns`` occurs among the rows of ``votes``, one column a signal."""
    k = votes.shape[1]
    code = ((votes > 0) * 2 ** np.arange(k - 1, -1, -1)).sum(axis=1)
    return np.bincount(code, minlength=2**k) / len(votes)
