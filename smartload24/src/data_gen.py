import numpy as np
import pandas as pd

def _seasonal_temp(index: pd.DatetimeIndex) -> np.ndarray:
    # simple yearly sinus for temperature (°C)
    day_of_year = index.dayofyear.values
    return 15 + 10*np.sin(2*np.pi*day_of_year/365.0)

def _tariff_zone(hour: int) -> str:
    # Example: jeftina 23-07h, skupa 07-23h
    return "jeftina" if (hour >= 23 or hour < 7) else "skupa"

def generate_synthetic(start: str = "2024-01-01", end: str = "2024-12-31 23:00", freq: str = "H") -> pd.DataFrame:
    rng = pd.date_range(start, end, freq=freq, inclusive="both")
    temp = _seasonal_temp(rng)
    # Base load with higher when colder (heating) + morning/evening peaks
    base = 1.2 + 0.03*(20 - temp)  # more when colder
    morning_peak = ((rng.hour >= 7) & (rng.hour <= 9)).astype(float) * 0.9
    evening_peak = ((rng.hour >= 18) & (rng.hour <= 22)).astype(float) * 1.1
    weekend = rng.dayofweek >= 5
    weekend_boost = weekend.astype(float) * 0.2
    noise = np.random.normal(0, 0.08, len(rng))
    cons = np.clip(base + morning_peak + evening_peak + weekend_boost + noise, 0.2, None)

    df = pd.DataFrame({
        "timestamp": rng,
        "temperature": temp,
        "consumption_kWh": cons,
        "hour": rng.hour,
        "dayofweek": rng.dayofweek,
        "is_weekend": weekend.astype(int),
        "tariff_zone": [ _tariff_zone(h) for h in rng.hour ]
    })
    return df
