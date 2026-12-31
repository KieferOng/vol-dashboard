import pandas as pd

SPLIT_FACTORS = (2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 50)
TOLERANCE = 0.12


def split_adjust(spot: pd.Series) -> pd.Series:
    """Put unadjusted closes on the latest share basis, so a split isn't read as a crash.

    The history files store the price actually traded each day. A day-to-day price ratio
    close to a whole number (3:1 split) or its inverse (reverse split) is treated as a split.
    """
    spot = spot.astype(float)
    ratio = spot.shift(1) / spot
    factor = pd.Series(1.0, index=spot.index)
    for n in SPLIT_FACTORS:
        factor[(ratio / n - 1).abs() <= TOLERANCE] = float(n)
        factor[(ratio * n - 1).abs() <= TOLERANCE] = 1.0 / n
    # Each price is divided by every split that happened after it
    later_splits = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return spot / later_splits
