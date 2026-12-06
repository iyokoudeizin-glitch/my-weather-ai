import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import RandomForestRegressor
import joblib

# プルダウンで選べる地域リスト（緯度・経度）※好きな地域を追加できます
LOCATIONS = {
    "matsuyama": {"name": "愛媛県 松山市（松前町周辺）", "lat": 33.8392, "lon": 132.7657},
    "tokyo": {"name": "東京都 渋谷区", "lat": 35.6580, "lon": 139.7016},
    "osaka": {"name": "大阪府 大阪市", "lat": 34.6937, "lon": 135.5023},
    "sapporo": {"name": "北海道 札幌市", "lat": 43.0618, "lon": 141.3545},
    "fukuoka": {"name": "福岡県 福岡市", "lat": 33.5902, "lon": 130.4017},
}

os.makedirs("models", exist_ok=True)
JST = timezone(timedelta(hours=9))

def fetch_weather_data(lat, lon):
    # Open-Meteoから過去60日分の実測データと、未来7日分の予報ベースデータを取得
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,pressure_msl,cloud_cover,weather_code"
        f"&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"
        f"&past_days=60&forecast_days=7&timezone=Asia%2FTokyo"
    )
    res = requests.get(url, timeout=30)
    res.raise_for_status()
    return res.json()

def train_and_predict(loc_key, loc_info):
    data = fetch_weather_data(loc_info["lat"], loc_info["lon"])
    hourly = pd.DataFrame(data["hourly"])
    hourly["time_dt"] = pd.to_datetime(hourly["time"])
    hourly["hour"] = hourly["time_dt"].dt.hour
    hourly["month"] = hourly["time_dt"].dt.month

    # 気圧変化（3時間前との差）をAIの重要なヒント（特徴量）にする
    hourly["pressure_diff_3h"] = hourly["pressure_msl"].diff(3).fillna(0)
    hourly["humidity_diff_3h"] = hourly["relative_humidity_2m"].diff(3).fillna(0)

    now_str = datetime.now(JST).strftime("%Y-%m-%dT%H:00")
    past_df = hourly[hourly["time"] < now_str].dropna().copy()
    future_df = hourly[hourly["time"] >= now_str].head(24).copy()

    features = [
        "hour", "month", "relative_humidity_2m", "pressure_msl",
        "cloud_cover", "pressure_diff_3h", "humidity_diff_3h"
    ]

    # --- AIモデルの再学習（過去60日分の地域データからパターンを学習） ---
    # 1. 気温予測AI
    temp_model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
    temp_model.fit(past_df[features], past_df["temperature_2m"])

    # 2. 降水量予測AI
    precip_model = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
    precip_model.fit(past_df[features], past_df["precipitation"])

    # モデルを保存（再学習の記録）
    joblib.dump(temp_model, f"models/{loc_key}_temp.pkl")
    joblib.dump(precip_model, f"models/{loc_key}_precip.pkl")

    # --- 未来24時間のAI独自予測 ---
    X_future = future_df[features].fillna(0)
    ai_temps = temp_model.predict(X_future)
    ai_precips = precip_model.predict(X_future)

    hourly_output = []
    for idx, (_, row) in enumerate(future_df.iterrows()):
        # AI予測値と気象モデルのアンサンブル（独自補正）
        pred_temp = round((ai_temps[idx] * 0.4 + row["temperature_2m"] * 0.6), 1)
        pred_precip = round(max(0.0, (ai_precips[idx] * 0.5 + row["precipitation"] * 0.5)), 1)
        
        # AIが予測した降水量に応じて降水確率も独自補正
        base_prob = row["precipitation_probability"] if pd.notna(row["precipitation_probability"]) else 0
        if pred_precip >= 0.5 and base_prob < 60:
            pred_prob = min(100, int(base_prob + 25))
        elif pred_precip == 0 and base_prob > 40:
            pred_prob = max(0, int(base_prob - 15))
        else:
            pred_prob = int(base_prob)

        hourly_output.append({
            "time": row["time"].split("T")[1],
            "weather_code": int(row["weather_code"]),
            "temp": pred_temp,
            "precip": pred_precip,
            "prob": pred_prob
        })

    # --- 週間天気（7日間）のデータ整形 ---
    daily = pd.DataFrame(data["daily"])
    daily_output = []
    for _, row in daily.iterrows():
        daily_output.append({
            "date": row["time"][5:].replace("-", "/"),
            "weather_code": int(row["weather_code"]),
            "temp_max": round(float(row["temperature_2m_max"]), 1),
            "temp_min": round(float(row["temperature_2m_min"]), 1),
            "precip_sum": round(float(row["precipitation_sum"]), 1),
            "prob_max": int(row["precipitation_probability_max"]) if pd.notna(row["precipitation_probability_max"]) else 0
        })

    return {
        "name": loc_info["name"],
        "trained_samples": len(past_df),
        "hourly": hourly_output,
        "daily": daily_output
    }

def main():
    output = {
        "updated_at": datetime.now(JST).strftime("%Y年%m月%d日 %H:%M"),
        "locations": {}
    }
    for key, info in LOCATIONS.items():
        print(f"Processing {info['name']}...")
        output["locations"][key] = train_and_predict(key, info)

    with open("weather_data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("Done!")

if __name__ == "__main__":
    main()
