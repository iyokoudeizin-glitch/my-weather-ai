import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

LOCATIONS = {
    "matsuyama": {"name": "愛媛県 松山市（松前町周辺）", "lat": 33.8392, "lon": 132.7657},
    "tokyo": {"name": "東京都 渋谷区", "lat": 35.6580, "lon": 139.7016},
    "osaka": {"name": "大阪府 大阪市", "lat": 34.6937, "lon": 135.5023},
    "sapporo": {"name": "北海道 札幌市", "lat": 43.0618, "lon": 141.3545},
    "fukuoka": {"name": "福岡県 福岡市", "lat": 33.5902, "lon": 130.4017},
}

FEATURE_NAMES_JA = {
    "hour": "時間帯",
    "month": "季節（月）",
    "relative_humidity_2m": "湿度",
    "dew_point_2m": "露点温度（水蒸気量）",
    "pressure_msl": "海面気圧",
    "cloud_cover": "雲量",
    "wind_speed_10m": "風速",
    "wind_direction_10m": "風向",
    "pressure_diff_3h": "3時間の気圧変化",
    "pressure_diff_6h": "6時間の気圧変化",
    "humidity_diff_3h": "3時間の湿度変化",
}

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
JST = timezone(timedelta(hours=9))

def get_rain_intensity(precip_mm):
    """降水量(mm/h)から雨の強さと傘の目安を判定"""
    if precip_mm <= 0.0:
        return {"level": "なし", "advice": "傘は不要です", "color": "#64748b"}
    elif precip_mm < 1.0:
        return {"level": "霧雨・パラパラ", "advice": "折りたたみ傘があると安心", "color": "#0ea5e9"}
    elif precip_mm < 3.0:
        return {"level": "小雨（シトシト）", "advice": "傘が必要です", "color": "#0284c7"}
    elif precip_mm < 10.0:
        return {"level": "やや強い雨（本降り）", "advice": "しっかりした傘が必要・足元注意", "color": "#2563eb"}
    elif precip_mm < 20.0:
        return {"level": "強い雨（ザーザー）", "advice": "濡れやすい強い雨・視界注意", "color": "#d97706"}
    else:
        return {"level": "激しい雨（土砂降り）", "advice": "外出注意・道路の冠水に警戒", "color": "#dc2626"}

def analyze_rain_schedule(hourly_output):
    """24時間予測から、雨が降る時間帯（開始〜終了）とピークの強さを解析"""
    rain_hours = [h for h in hourly_output if h["precip"] > 0.0 or h["prob"] >= 60]
    
    if not rain_hours:
        return {
            "has_rain": False,
            "headline": "☀️ 今後24時間、雨の心配はありません",
            "detail": "傘を持たずに出かけられます。",
            "peak_level": "なし",
            "max_precip": 0.0
        }

    periods = []
    start_t = None
    prev_t = None
    max_p = 0.0

    for h in hourly_output:
        is_rainy = (h["precip"] > 0.0 or h["prob"] >= 60)
        if is_rainy:
            if start_t is None:
                start_t = h["time"]
            prev_t = h["time"]
            if h["precip"] > max_p:
                max_p = h["precip"]
        else:
            if start_t is not None:
                periods.append(f"{start_t}頃 〜 {prev_t}過ぎ")
                start_t = None
    if start_t is not None:
        periods.append(f"{start_t}頃 〜 24時間後以降も継続")

    intensity = get_rain_intensity(max_p if max_p > 0 else 0.5)
    period_str = " / ".join(periods)

    return {
        "has_rain": True,
        "headline": f"☔ 降雨予測：{period_str}",
        "detail": f"ピーク時の強さ：【{intensity['level']}】（最大 {max_p}mm/h）— {intensity['advice']}",
        "peak_level": intensity["level"],
        "max_precip": max_p
    }

def fetch_weather_data(lat, lon):
    # API上限の過去92日分（約3ヶ月）を取得して初期学習量を最大化
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,precipitation_probability,precipitation,pressure_msl,cloud_cover,wind_speed_10m,wind_direction_10m,weather_code"
        f"&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"
        f"&past_days=92&forecast_days=7&timezone=Asia%2FTokyo"
    )
    res = requests.get(url, timeout=30)
    res.raise_for_status()
    return res.json()

def generate_ai_reasoning_logs(future_df, temp_model, precip_model, features, mae_temp, mae_precip, rain_summary, total_samples):
    logs = []
    days_count = round(total_samples / 24, 1)
    logs.append(f"【蓄積学習完了】累計 {total_samples}時間分（約{days_count}日分）の気象データを学習しました（気温誤差: ±{mae_temp:.2f}℃ / 降水量誤差: ±{mae_precip:.2f}mm）。")

    importances = precip_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:3]
    top_reasons = [f"{FEATURE_NAMES_JA[features[i]]}({importances[i]*100:.1f}%)" for i in top_indices]
    logs.append(f"【AIの着眼点】今回の降水予測でAIが特に重視したデータ: {', '.join(top_reasons)}")

    first_row = future_df.iloc[0]
    min_pressure_diff = future_df["pressure_diff_3h"].min()

    if min_pressure_diff <= -2.0:
        logs.append(f"【気圧警戒】3時間で {abs(min_pressure_diff):.1f}hPa の急な気圧低下を検知したため、雨のリスクを高く見積もりました。")
    elif first_row["pressure_diff_3h"] >= 1.5:
        logs.append(f"【回復傾向】気圧が上昇傾向（+{first_row['pressure_diff_3h']:.1f}hPa）にあるため、天気は安定・回復に向かうと判断しました。")

    if rain_summary["has_rain"]:
        logs.append(f"【降雨タイムライン解析】{rain_summary['headline']}（{rain_summary['detail']}）")
    else:
        logs.append("【晴曇判断】今後24時間は雨雲が発達する湿度・気圧条件が揃わないため、雨は降らないと判定しました。")

    return logs

def train_and_predict(loc_key, loc_info):
    data = fetch_weather_data(loc_info["lat"], loc_info["lon"])
    hourly = pd.DataFrame(data["hourly"])
    hourly["time_dt"] = pd.to_datetime(hourly["time"])
    hourly["hour"] = hourly["time_dt"].dt.hour
    hourly["month"] = hourly["time_dt"].dt.month

    hourly["pressure_diff_3h"] = hourly["pressure_msl"].diff(3).fillna(0)
    hourly["pressure_diff_6h"] = hourly["pressure_msl"].diff(6).fillna(0)
    hourly["humidity_diff_3h"] = hourly["relative_humidity_2m"].diff(3).fillna(0)

    now_str = datetime.now(JST).strftime("%Y-%m-%dT%H:00")
    new_past_df = hourly[hourly["time"] < now_str].dropna().copy()
    future_df = hourly[hourly["time"] >= now_str].head(24).copy()

    # --- 過去の蓄積データ（CSV）と結合して永続学習する ---
    history_path = f"data/{loc_key}_history.csv"
    if os.path.exists(history_path):
        old_past_df = pd.read_csv(history_path)
        past_df = pd.concat([old_past_df, new_past_df]).drop_duplicates(subset=["time"], keep="last")
        past_df = past_df.sort_values("time").reset_index(drop=True)
    else:
        past_df = new_past_df

    # 蓄積データをCSVに保存（最大2年分=17520時間まで保持）
    past_df.tail(17520).to_csv(history_path, index=False)

    features = [
        "hour", "month", "relative_humidity_2m", "dew_point_2m",
        "pressure_msl", "cloud_cover", "wind_speed_10m", "wind_direction_10m",
        "pressure_diff_3h", "pressure_diff_6h", "humidity_diff_3h"
    ]

    split_idx = len(past_df) - 72
    train_df = past_df.iloc[:split_idx]
    val_df = past_df.iloc[split_idx:]

    temp_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
    temp_model.fit(train_df[features], train_df["temperature_2m"])
    mae_temp = mean_absolute_error(val_df["temperature_2m"], temp_model.predict(val_df[features]))

    precip_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
    precip_model.fit(train_df[features], train_df["precipitation"])
    mae_precip = mean_absolute_error(val_df["precipitation"], precip_model.predict(val_df[features]))

    temp_model.fit(past_df[features], past_df["temperature_2m"])
    precip_model.fit(past_df[features], past_df["precipitation"])

    joblib.dump(temp_model, f"models/{loc_key}_temp.pkl")
    joblib.dump(precip_model, f"models/{loc_key}_precip.pkl")

    X_future = future_df[features].fillna(0)
    ai_temps = temp_model.predict(X_future)
    ai_precips = precip_model.predict(X_future)

    hourly_output = []
    for idx, (_, row) in enumerate(future_df.iterrows()):
        pred_temp = round((ai_temps[idx] * 0.4 + row["temperature_2m"] * 0.6), 1)
        pred_precip = round(max(0.0, (ai_precips[idx] * 0.5 + row["precipitation"] * 0.5)), 1)
        
        if pred_precip < 0.1 and row["precipitation"] == 0:
            pred_precip = 0.0

        base_prob = row["precipitation_probability"] if pd.notna(row["precipitation_probability"]) else 0
        if pred_precip >= 0.5 and base_prob < 60:
            pred_prob = min(100, int(base_prob + 25))
        elif pred_precip == 0 and base_prob > 40:
            pred_prob = max(0, int(base_prob - 15))
        else:
            pred_prob = int(base_prob)

        intensity = get_rain_intensity(pred_precip)

        hourly_output.append({
            "time": row["time"].split("T")[1],
            "weather_code": int(row["weather_code"]),
            "temp": pred_temp,
            "precip": pred_precip,
            "prob": pred_prob,
            "rain_level": intensity["level"],
            "rain_color": intensity["color"]
        })

    rain_summary = analyze_rain_schedule(hourly_output)
    ai_logs = generate_ai_reasoning_logs(future_df, temp_model, precip_model, features, mae_temp, mae_precip, rain_summary, len(past_df))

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
        "rain_summary": rain_summary,
        "ai_logs": ai_logs,
        "hourly": hourly_output,
        "daily": daily_output
    }

def main():
    output = {
        "updated_at": datetime.now(JST).strftime("%Y年%m月%d日 %H:%M"),
        "locations": {}
    }
    for key, info in LOCATIONS.items():
        print(f"Training & predicting for {info['name']}...")
        output["locations"][key] = train_and_predict(key, info)

    with open("weather_data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("All done!")

if __name__ == "__main__":
    main()
