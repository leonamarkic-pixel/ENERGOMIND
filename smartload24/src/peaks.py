import numpy as np
import pandas as pd

def detect_peaks(series: pd.Series, q: float = 0.9):
    """Return a boolean mask of peak positions where values >= quantile q."""
    thr = series.quantile(q)
    mask = series >= thr
    return mask, thr
