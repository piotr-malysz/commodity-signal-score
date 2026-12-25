"""Futures prices contract by contract from the pysystemtrade repository, front contracts from Yahoo Finance.

Both are kept as snapshots in one folder and never redistributed; their hashes are in results/data.csv."""
import hashlib
import logging
import urllib.request
from pathlib import Path

import pandas as pd

from .config import AT_YAHOO, BY_CONTRACT, DATA, MARKETS, YAHOO_FROM, YAHOO_TO

log = logging.getLogger(__name__)
COMMIT = "bbf5cf823e16be1cca27493a94099eb8cf33f6e7"        # 2 November 2026; the prices end in March 2024
CONTRACTS = ("https://raw.githubusercontent.com/robcarver17/pysystemtrade/{commit}/"
             "data/futures/multiple_prices_csv/{file}.csv")
BARS = ["Open", "High", "Low", "Close", "Volume"]


def contract_file(market: str, folder: Path = DATA) -> Path:
    file = Path(folder) / f"{MARKETS[market].file}_{COMMIT[:7]}.csv"
    if not file.exists():
        log.info("Downloading %s", file)
        file.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(CONTRACTS.format(commit=COMMIT, file=MARKETS[market].file), timeout=180) as answer:
            file.write_bytes(answer.read())
    return file


def yahoo_file(market: str, folder: Path = DATA, start: str = YAHOO_FROM, end: str = YAHOO_TO) -> Path:
    ticker = MARKETS[market].ticker
    file = Path(folder) / f"{ticker.replace('=', '_')}_{start}_{end}.csv"
    if not file.exists():
        import yfinance as yf

        log.info("Downloading %s", file)
        after = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
        frame = yf.Ticker(ticker).history(start=start, end=after, auto_adjust=False)
        if frame.empty:
            raise ValueError(f"No data returned for {ticker} between {start} and {end}")
        frame.index = frame.index.tz_localize(None).normalize().rename("Date")
        file.parent.mkdir(parents=True, exist_ok=True)
        frame[BARS].to_csv(file)
    return file


def contracts(market: str, start: str, end: str, folder: Path = DATA) -> pd.DataFrame:
    """Every price of the held contract with the next contract and the one that shows the carry, nothing outside the
    dates: a run on one sample cannot see a later one."""
    d = pd.read_csv(contract_file(market, folder), parse_dates=["DATETIME"])
    return d[(d["DATETIME"] >= start) & (d["DATETIME"] < pd.Timestamp(end) + pd.Timedelta(days=1))]


def front(market: str, start: str, end: str, folder: Path = DATA) -> pd.DataFrame:
    """Open, high, low, close and volume of Yahoo's front contract between the dates."""
    file = yahoo_file(market, folder) if end <= YAHOO_TO else yahoo_file(market, folder, start, end)
    return pd.read_csv(file, index_col="Date", parse_dates=True).loc[start:end]


def snapshots(folder: Path = DATA) -> pd.DataFrame:
    """Every file the study reads: source, first and last day, rows and SHA-256. Downloads what is missing."""
    files = [(MARKETS[m].file, "pysystemtrade", contract_file(m, folder)) for m in BY_CONTRACT]
    files += [(MARKETS[m].ticker, "Yahoo Finance", yahoo_file(m, folder)) for m in AT_YAHOO]
    rows = []
    for name, source, file in files:
        days = pd.read_csv(file, usecols=[0], parse_dates=[0]).iloc[:, 0]
        rows.append({"series": name, "source": source, "first": days.min().date(), "last": days.max().date(),
                     "rows": len(days), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)
