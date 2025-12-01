from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

def naive_forecast(df: pd.DataFrame, horizon_h: int = 24) -> pd.DataFrame:
    # naive: use same hour previous day
    hist = df.set_index('timestamp').copy()
    pred_index = pd.date_range(hist.index[-1] + pd.Timedelta(hours=1), periods=horizon_h, freq='H')
    # shift by 24h
    yhat = hist['consumption_kWh'].iloc[-24:].values.tolist()
    # if not enough history, pad
    if len(yhat) < horizon_h:
        yhat = (yhat * (horizon_h//len(yhat)+1))[:horizon_h]
    return pd.DataFrame({'timestamp': pred_index, 'pred_kWh': yhat})

def _make_features(df: pd.DataFrame, lags=24) -> pd.DataFrame:
    out = df.copy()
    for l in range(1, lags+1):
        out[f'lag_{l}'] = out['consumption_kWh'].shift(l)
    out['hour'] = out['timestamp'].dt.hour
    out['dayofweek'] = out['timestamp'].dt.dayofweek
    out = pd.get_dummies(out, columns=['tariff_zone'], drop_first=True)
    out = out.dropna()
    return out

def xgb_train_predict(df: pd.DataFrame, horizon_h: int = 24, lags: int = 24) -> Tuple[pd.DataFrame, float]:
    # prepare features
    work = df[['timestamp','consumption_kWh','temperature','tariff_zone']].copy()
    feat = _make_features(work, lags=lags)
    X = feat.drop(columns=['timestamp','consumption_kWh'])
    y = feat['consumption_kWh']

    # train/valid split (last 10% for valid)
    split_idx = int(len(X) * 0.9)
    X_tr, X_va = X.iloc[:split_idx], X.iloc[split_idx:]
    y_tr, y_va = y.iloc[:split_idx], y.iloc[split_idx:]

    # 🔴zapamti tačan redosljed kolona i koristi ga pri predikciji
    feature_cols = X.columns.tolist()

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective='reg:squarederror',
        n_jobs=0,
        random_state=42
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    va_pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, va_pred))
    va_pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, va_pred))
    print("MAE (mean absolute error):", mae)   # 👈 OVDJE UBACI OVAJ RED


    # recursive 24h forecast using last known data
    preds = []
    cur_time = df['timestamp'].iloc[-1]
    hist_vals = df['consumption_kWh'].tolist()

    for h in range(1, horizon_h+1):
        cur_time = cur_time + pd.Timedelta(hours=1)
        hour = cur_time.hour
        dayofweek = cur_time.dayofweek
        tariff_zone = 'jeftina' if (hour >= 23 or hour < 7) else 'skupa'

        # lags: najskorije vrijednosti -> lag_1 je posljednja posmatrana
        last_lags = hist_vals[-lags:][::-1]
        if len(last_lags) < lags:
            last_lags = (last_lags + [hist_vals[0]])[:lags]

        row = {
            'temperature': 15 + 10*np.sin(2*np.pi*cur_time.dayofyear/365.0),
            'hour': hour,
            'dayofweek': dayofweek,
            'tariff_zone_skupa': 1 if tariff_zone == 'skupa' else 0
        }
        for i, val in enumerate(last_lags, start=1):
            row[f'lag_{i}'] = val

        # ✅ poravnaj kolone po istom redoslijedu kao u treningu
        X_f = pd.DataFrame([row]).reindex(columns=feature_cols, fill_value=0)
        y_hat = float(model.predict(X_f)[0])
        preds.append((cur_time, y_hat))
        hist_vals.append(y_hat)

    pred_df = pd.DataFrame(preds, columns=['timestamp','pred_kWh'])
    return pred_df, mae

