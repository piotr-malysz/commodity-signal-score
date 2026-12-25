"""Markets, samples and every choice of the study."""
from dataclasses import dataclass
from pathlib import Path

DATA, RESULTS, FIGURES = Path("data"), Path("results"), Path("figures")

EVERY_MONTH = "FGHJKMNQUVXZ"


@dataclass(frozen=True)
class Market:
    name: str
    sector: str
    file: str | None                # prices contract by contract, from 1970 at the earliest
    ticker: str | None = None       # Yahoo's front contract
    months: str = ""                # delivery months of that contract


MARKETS = {
    "CL": Market("WTI crude oil", "energy", "CRUDE_W", "CL=F", EVERY_MONTH),
    "BZ": Market("Brent crude oil", "energy", "BRENT_W"),
    "HO": Market("heating oil", "energy", "HEATOIL", "HO=F", EVERY_MONTH),
    "RB": Market("gasoline", "energy", "GASOILINE", "RB=F", EVERY_MONTH),
    "GO": Market("gasoil", "energy", "GASOIL"),
    "NG": Market("natural gas", "energy", "GAS_US", "NG=F", EVERY_MONTH),
    "GC": Market("gold", "metals", "GOLD", "GC=F", "GJMQVZ"),
    "SI": Market("silver", "metals", "SILVER", "SI=F", "HKNUZ"),
    "HG": Market("copper", "metals", "COPPER", "HG=F", EVERY_MONTH),
    "PL": Market("platinum", "metals", "PLAT", "PL=F", "FJNV"),
    "PA": Market("palladium", "metals", "PALLAD", "PA=F", "HMUZ"),
    "ZC": Market("corn", "grains", "CORN", "ZC=F", "HKNUZ"),
    "ZW": Market("Chicago wheat", "grains", "WHEAT", "ZW=F", "HKNUZ"),
    "KE": Market("Kansas wheat", "grains", "REDWHEAT", "KE=F", "HKNUZ"),
    "ZS": Market("soybeans", "grains", "SOYBEAN", "ZS=F", "FHKNQUX"),
    "ZM": Market("soybean meal", "grains", "SOYMEAL", "ZM=F", "FHKNQUVZ"),
    "ZL": Market("soybean oil", "grains", "SOYOIL", "ZL=F", "FHKNQUVZ"),
    "ZO": Market("oats", "grains", "OATIES"),
    "ZR": Market("rough rice", "grains", "RICE"),
    "SB": Market("sugar", "softs", "SUGAR11", "SB=F", "HKNV"),
    "CC": Market("cocoa", "softs", "COCOA"),
    "KC": Market("coffee", "softs", None, "KC=F", "HKNUZ"),
    "CT": Market("cotton", "softs", "COTTON2", "CT=F", "HKNVZ"),
    "OJ": Market("orange juice", "softs", "OJ"),
    "LE": Market("live cattle", "livestock", "LIVECOW", "LE=F", "GJMQVZ"),
    "GF": Market("feeder cattle", "livestock", "FEEDCOW", "GF=F", "FHJKQUVX"),
    "HE": Market("lean hogs", "livestock", "LEANHOG", "HE=F", "GJKMNQVZ"),
    "DC": Market("milk", "livestock", "MILK"),
}
BY_CONTRACT = [m for m, x in MARKETS.items() if x.file]
AT_YAHOO = [m for m, x in MARKETS.items() if x.ticker]
SECTORS = list(dict.fromkeys(x.sector for x in MARKETS.values()))


@dataclass(frozen=True)
class Sample:
    start: str          # positions are held from here on
    end: str


SAMPLES = {
    "research": Sample("2001-08-01", "2019-12-31"),
    "holdout": Sample("1981-01-01", "2001-07-31"),
    "later": Sample("2020-01-01", "2024-03-28"),
}
SCORE_ONCE = ("holdout", "later")
HISTORY = "1970-01-01"              # signals may look back to here, never beyond the end of a sample
YAHOO_FROM, YAHOO_TO = "2000-06-01", "2026-12-23"
FRONT = {"research": SAMPLES["research"], "later": Sample("2020-01-01", YAHOO_TO)}

# Prices
AFTERNOON = 15                      # a day with prices from 15:00 on is closed at the last of them
HALF_YEAR, REPEATED = 125, 4        # a daily limit: the largest move of the half years around it, at least 4 times
HALFLIFE = 60                       # sessions, volatility: the best speed in commodity-vol-targeting
YEAR, MONTH = 252, 21               # sessions
SEEN, UNCHANGED = 45, 0.20          # of the last 61 sessions: prices at least, unchanged prices at most

# Signals
LEAST_YEARS = 10                    # a season is known once a market has seen its month ten times
TENKAN, KIJUN, SENKOU, DISPLACED = 9, 26, 52, 26        # Ichimoku
OBV_MEAN = 10

SIGNALS = ("trend", "season", "carry", "chart")
SCORE = ("trend", "season", "carry")

# Books
TARGET = 0.10                       # volatility a year, by the past year of today's positions
OUTER = 0.6                         # the outer fifths of a rank from -1 to 1

# Round trip in basis points of the value, as in commodity-sleeve-pl: a trade pays half of it, a roll all of it
ROUND_TRIP_BP = {"energy": 6.0, "metals": 6.0, "grains": 8.0, "softs": 10.0, "livestock": 8.0}

# The swing model as it was
ATR, SWING_DAYS, SWING_VOL, SWING_SIZE = 14, 20, 0.20, (0.5, 2.0)
STOP_ATRS, TARGET_ATRS = (1.5, 2.0, 3.0), (2.0, 3.0, 4.0)
HOLD = (5, 30)                      # sessions: a signal can close a position from the 5th on, the 30th always does
SWING_STOP = 2.0                    # the stop the model came with, in ATRs
SEASON_MONTHS = 4                   # strong and weak months of the calendar

# Tests
LEVEL = 0.05
BLOCK, DRAWS, SEED = 12, 5000, 1    # months in a block of the bootstrap
WARM_UP = 5                         # years before a rule can be picked by its past
NEAR = 0.15                         # a share of the Sharpe ratio counts as that of the formula within this distance
SHUFFLES = 500                      # books in which every market gets the calendar of another one
RECENT_YEARS, WEEK = 20, 5          # other choices: a shorter memory for the season, trades five closes later
MONTHS = {"research": 221, "holdout": 247, "later": 51}
