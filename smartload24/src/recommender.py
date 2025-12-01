from dataclasses import dataclass
from typing import List, Tuple
import pandas as pd
import numpy as np

@dataclass
class Device:
    name: str
    duration_h: int
    power_kw: float
    window_start: int  # hour inclusive (0-23)
    window_end: int    # hour exclusive (0-24)
    flexible: bool = True

def _in_window(hour: int, start: int, end: int) -> bool:
    if start < end:
        return start <= hour < end
    # window crosses midnight
    return hour >= start or hour < end

def recommend_load_shift(forecast_df: pd.DataFrame, devices: List[Device]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Greedy placement of device cycles into lowest forecast hours within allowed windows.
    Returns (schedule_df, recs_df).
    forecast_df must contain columns: timestamp, pred_kWh, tariff_zone, hour
    """
    fc = forecast_df.copy()
    fc['rank'] = fc['pred_kWh'].rank(method='first')  # lower rank = lower load
    schedule_rows = []
    rec_rows = []

    for d in devices:
        if not d.flexible:
            continue
        # candidate hours within window
        candidates = []
        for i, row in fc.iterrows():
            h = int(row['hour'])
            if _in_window(h, d.window_start, d.window_end):
                candidates.append((i, row['rank'], row['pred_kWh'], row['tariff_zone']))
        if not candidates:
            continue
        # choose a block of consecutive hours with minimal summed pred (greedy slide)
        idxs = [c[0] for c in candidates]
        vals = [c[2] for c in candidates]
        best_sum = float('inf')
        best_start = None
        # map back from candidate index to global index
        for s in range(0, len(vals)-d.duration_h+1):
            window_sum = sum(vals[s:s+d.duration_h])
            if window_sum < best_sum:
                best_sum = window_sum
                best_start = s
        if best_start is None:
            continue
        chosen_idxs = idxs[best_start:best_start+d.duration_h]
        for gi in chosen_idxs:
            schedule_rows.append({
                "timestamp": fc.loc[gi, "timestamp"],
                "device": d.name,
                "power_kw": d.power_kw
            })
        start_ts = fc.loc[chosen_idxs[0], "timestamp"]
        end_ts = fc.loc[chosen_idxs[-1], "timestamp"]
        rec_rows.append({
            "device": d.name,
            "when": f"{start_ts.strftime('%H:%M')}–{(end_ts + pd.Timedelta(hours=1)).strftime('%H:%M')}",
            "note": "Pomjeri u period niže predikcije / jeftinije tarife"
        })

    schedule_df = pd.DataFrame(schedule_rows)
    recs_df = pd.DataFrame(rec_rows)
    return schedule_df, recs_df

def default_devices() -> List[Device]:
    return [
        Device(name="EV punjenje", duration_h=4, power_kw=3.6, window_start=22, window_end=7, flexible=True),
        Device(name="Bojler", duration_h=2, power_kw=2.0, window_start=10, window_end=18, flexible=True),
        Device(name="Veš mašina", duration_h=1, power_kw=1.2, window_start=9, window_end=20, flexible=True),
        Device(name="Mašina za suđe", duration_h=1, power_kw=1.0, window_start=20, window_end=6, flexible=True),
        Device(name="Klima uređaj", duration_h=3, power_kw=2.5, window_start=12, window_end=23, flexible=True),
        Device(name="Toplotna pumpa", duration_h=5, power_kw=3.0, window_start=6, window_end=22, flexible=True),
    ]

