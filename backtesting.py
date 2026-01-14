# backtesting_fixed.py
"""
NUMIN-COMPATIBLE BACKTESTING SCRIPT

- Uses NUMIN's run_backtest() correctly
- Strategy returns ONLY (id, predictions)
- No stop-loss / target logic (not used by NUMIN backtest)
- Keeps 3-class system: -1 (Sell), 0 (Hold), 1 (Buy)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import json
from numin import NuminAPI
from config import API_KEY
from datetime import datetime

# --------------------------------------------------
# Initialize NUMIN client
# --------------------------------------------------
numin_client = NuminAPI(api_key=API_KEY)

# --------------------------------------------------
# Load model and features
# --------------------------------------------------
def load_model_and_features():
    model = lgb.Booster(model_file="models/lgbm_model.txt")
    with open("models/feature_names.json", "r") as f:
        feature_names = json.load(f)
    return model, feature_names

# --------------------------------------------------
# Feature engineering
# --------------------------------------------------
def engineer_features(df):
    df = df.copy()

    if {"High_n", "Low_n", "Close_n"}.issubset(df.columns):
        df["volatility_ratio"] = (df["High_n"] - df["Low_n"]) / (df["Close_n"].abs() + 1e-10)

    if {"MOM_30", "RSI_14"}.issubset(df.columns):
        df["momentum_strength"] = df["MOM_30"] * (df["RSI_14"] - 50) / 50

    if {"MACD_12_26_9", "MACDs_12_26_9"}.issubset(df.columns):
        df["trend_strength"] = df["MACD_12_26_9"] - df["MACDs_12_26_9"]

    if {"Close_n_slope_5", "Close_n_slope_10"}.issubset(df.columns):
        df["price_momentum"] = df["Close_n_slope_5"] * df["Close_n_slope_10"]

    if {"VOL_SMA_20", "Close_n"}.issubset(df.columns):
        df["vol_price_strength"] = df["VOL_SMA_20"] * df["Close_n"]

    if "RSI_14" in df.columns:
        df["rsi_overbought"] = (df["RSI_14"] > 70).astype(int)
        df["rsi_oversold"] = (df["RSI_14"] < 30).astype(int)

    return df

def create_numin_strategy():
    model, feature_names = load_model_and_features()

    def strategy(df, current_round=None, **kwargs):
        if df is None or df.empty:
            return pd.DataFrame(columns=["id", "predictions", "round_no"])

        df_eng = engineer_features(df)

        available_features = [f for f in feature_names if f in df_eng.columns]

        # Fallback: HOLD everywhere
        if not available_features:
            preds = np.zeros(len(df), dtype=int)
        else:
            X = df_eng[available_features].fillna(0)
            probs = model.predict(X)
            classes = np.argmax(probs, axis=1)

            preds = classes.astype(int)
            preds[classes == 0] = -1  # Sell
            preds[classes == 1] = 0   # Hold
            preds[classes == 2] = 1   # Buy

        # IMPORTANT: round_no is REQUIRED
        round_no = int(current_round) if current_round is not None else 0

        return pd.DataFrame({
            "id": df["id"].values,
            "predictions": preds,
            "round_no": round_no
        })

    return strategy

# --------------------------------------------------
# NUMIN BACKTEST
# --------------------------------------------------
def run_numin_backtest():
    print("=" * 70)
    print("NUMIN OFFICIAL BACKTEST")
    print("=" * 70)

    print("\nFetching validation dates...")
    try:
        validation_dates = numin_client.get_validation_dates()
        print(f"Found {len(validation_dates)} dates")
    except Exception as e:
        print(f"Failed to fetch dates: {e}")
        return None

    test_dates = validation_dates[::10][:20]

    print(f"\nRunning backtest on {len(test_dates)} dates\n")

    user_strategy = create_numin_strategy()
    results = []

    for i, date in enumerate(test_dates, 1):
        print(f"[{i}/{len(test_dates)}] Date: {date}")

        try:
            result = numin_client.run_backtest(
                user_strategy=user_strategy,
                date=date
            )

            if isinstance(result, dict) and "returns" in result:
                ret = result["returns"]
            elif isinstance(result, (int, float)):
                ret = result
            else:
                ret = 0.0

            results.append({"date": date, "return": ret})
            print(f"   Return: {ret * 100:.2f}%")

        except Exception as e:
            print(f"   Error: {e}")
            results.append({"date": date, "return": 0.0})

    df = pd.DataFrame(results)
    df.to_csv("models/numin_backtest_results.csv", index=False)

    print("\nBacktest complete")
    print(f"Results saved to models/numin_backtest_results.csv")
    return df

# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("NUMIN BACKTEST SCRIPT")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Prediction classes: -1 (Sell), 0 (Hold), 1 (Buy)\n")

    run_numin_backtest()

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
