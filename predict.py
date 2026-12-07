import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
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
    "dew_point_spread": "気温と露点の差（雲のできやすさ）",
    "pressure_msl": "海面気圧",
    "cloud_cover": "雲量",
    "wind_speed_10m": "風速",
    "wind_direction_10m": "風向",
    "pressure_diff_3h": "3時間の気圧変化",
    "pressure_diff_12h": "12時間の気圧変化",
    "humidity_diff_3h": "3時間の湿度変化",
    "moisture_wind_index": "湿った風の流入指数",
}

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)
JST = timezone(timedelta(hours=9))

def classify_detailed_weather(code, precip, cloud_cover, temp):
    """気象データとAI予測値から詳細な天気の種類・アイコン・色を判定"""
    if code >= 95:
        return {"text": "雷雨", "icon": "⛈️", "color": "#7c3aed"}
    if code in [71, 73, 75, 77, 85, 86] or (precip >= 0.2 and temp <= 1.5):
        return {"text": "雪", "icon": "⛄", "color": "#06b6d4"}
    if precip >= 10.0:
        return {"text": "激しい雨", "icon": "🌧️", "color": "#dc2626"}
    if precip >= 3.0:
        return {"text": "本降りの雨", "icon": "☔", "color": "#2563eb"}
    if precip >= 0.2 or code in [51, 53, 55, 61, 63, 65, 80, 81, 82]:
        return {"text": "小雨", "icon": "🌦️", "color": "#0284c7"}
    if cloud_cover >= 80 or code == 3:
        return {"text": "曇り", "icon": "☁️", "color": "#64748b"}
    if cloud_cover >= 40 or code == 2:
        return {"text": "晴れ時々曇り", "icon": "⛅", "color": "#f59e0b"}
    if cloud_cover >= 15 or code == 1:
        return {"text": "晴れ", "icon": "🌤️", "color": "#f97316"}
    return {"text": "快晴", "icon": "☀️", "color": "#ea580c"}

def build_daily_transition_text(day_hours_df):
    """1日の時間帯ごとの変化から『晴れのち曇り』『曇り一時雨』などの自然な天気予報文を生成"""
    if day_hours_df.empty:
        return "晴れ", "☀️"

    am = day_hours_df[day_hours_df["hour"].between(6, 11)]
    pm = day_hours_df[day_hours_df["hour"].between(12, 20)]
    if am.empty:
        am = day_hours_df.iloc[:len(day_hours_df)//2 + 1]
    if pm.empty:
        pm = day_hours_df.iloc[len(day_hours_df)//2:]

    def summarize_half(df):
        if df["precipitation"].max() >= 1.0 or (df["precipitation"] > 0).sum() >= 3:
            return "雨", "☔"
        if (df["precipitation"] > 0).any():
            return "一時雨", "🌦️"
        avg_cloud = df["cloud_cover"].mean()
        if avg_cloud >= 75:
            return "曇り", "☁️"
        if avg_cloud >= 35:
            return "晴れ", "⛅"
        return "快晴", "☀️"

    am_text, am_icon = summarize_half(am)
    pm_text, pm_icon = summarize_half(pm)

    if am_text == pm_text:
        return am_text, am_icon
    if pm_text == "一時雨":
        return f"{am_text}一時雨", "🌦️"
    if am_text == "一時雨":
        return f"雨のち{pm_text}", pm_icon
    return f"{am_text}のち{pm_text}", (pm_icon if pm_text == "雨" else am_icon)

def get_rain_intensity(precip_mm):
    if precip_mm <= 0.0:
        return {"level": "なし", "advice": "傘は不要です", "color": "#64748b"}
    elif precip_mm < 1.0:
        return {"level": "霧雨・パラパラ", "advice": "折りたたみ傘があると安心", "color": "#0ea5e9"}
    elif precip_mm < 3.0:
        return {"level": "小雨", "advice": "傘が必要です", "color": "#0284c7"}
    elif precip_mm < 10.0:
        return {"level": "本降り", "advice": "しっかりした傘が必要", "color": "#2563eb"}
    elif precip_mm < 20.0:
        return {"level": "強い雨", "advice": "濡れやすい強い雨・注意", "color": "#d97706"}
    else:
        return {"level": "激しい雨", "advice": "外出注意・冠水警戒", "color": "#dc2626"}

def analyze_rain_schedule(hourly_output):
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

def add_meteorological_features(df):
    """気象予報士レベルの専門特徴量を計算してAIの頭を良くする"""
    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"])
    df["hour"] = df["time_dt"].dt.hour
    df["month"] = df["time_dt"].dt.month

    # 1. 気温と露点温度の差（小さいほど空気が飽和して雲・雨になりやすい）
    df["dew_point_spread"] = (df["temperature_2m"] - df["dew_point_2m"]).clip(lower=0)

    # 2. 気圧の急変・長期トレンド（3時間変化・12時間変化）
    df["pressure_diff_3h"] = df["pressure_msl"].diff(3).fillna(0)
    df["pressure_diff_12h"] = df["pressure_msl"].diff(12).fillna(0)

    # 3. 湿度の変化率
    df["humidity_diff_3h"] = df["relative_humidity_2m"].diff(3).fillna(0)

    # 4. 湿った風の流入指数（風速 × 湿度）
    df["moisture_wind_index"] = (df["wind_speed_10m"] * df["relative_humidity_2m"]) / 100.0
    return df

def fetch_weather_data(lat, lon):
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

def generate_ai_reasoning_logs(future_df, importance_model, features, mae_temp, mae_precip, rain_summary, total_samples):
    logs = []
    days_count = round(total_samples / 24, 1)
    logs.append(f"【頭脳強化・学習完了】勾配ブースティングAIが累計 {total_samples}時間分（約{days_count}日分）の気象パターンを解析しました（気温誤差: ±{mae_temp:.2f}℃ / 降水量誤差: ±{mae_precip:.2f}mm）。")

    importances = importance_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:3]
    top_reasons = [f"{FEATURE_NAMES_JA[features[i]]}({importances[i]*100:.1f}%)" for i in top_indices]
    logs.append(f"【AIの高度着眼点】気象物理指標の中で今回AIが最も重視した要素: {', '.join(top_reasons)}")

    first_row = future_df.iloc[0]
    min_p_12h = future_df["pressure_diff_12h"].min()
    min_spread = future_df["dew_point_spread"].min()

    if min_p_12h <= -4.0:
        logs.append(f"【低気圧接近検知】12時間で {abs(min_p_12h):.1f}hPa の大きな気圧低下を捉えました。前線や低気圧の通過に伴う天気の崩れを警戒しています。")
    elif first_row["pressure_diff_3h"] >= 1.5:
        logs.append(f"【高気圧張り出し】気圧が上昇中（+{first_row['pressure_diff_3h']:.1f}hPa）で空気も乾き始めており、天気は回復傾向です。")

    if min_spread <= 1.5:
        logs.append(f"【飽和雲判定】気温と露点の差が {min_spread:.1f}℃ まで縮まり、大気中の水蒸気が飽和して雨雲・霧が発生しやすい状態です。")

    if rain_summary["has_rain"]:
        logs.append(f"【降雨タイムライン】{rain_summary['headline']}（{rain_summary['detail']}）")
    else:
        logs.append("【晴曇安定判定】大気の飽和度と気圧トレンドが安定しているため、今後24時間は降水なしと結論づけました。")

    return logs

def train_and_predict(loc_key, loc_info):
    data = fetch_weather_data(loc_info["lat"], loc_info["lon"])
    hourly = add_meteorological_features(pd.DataFrame(data["hourly"]))

    now_str = datetime.now(JST).strftime("%Y-%m-%dT%H:00")
    new_past_df = hourly[hourly["time"] < now_str].dropna().copy()
    future_all_df = hourly[hourly["time"] >= now_str].copy()
    future_24h_df = future_all_df.head(24).copy()

    history_path = f"data/{loc_key}_history.csv"
    if os.path.exists(history_path):
        old_past_df = pd.read_csv(history_path)
        past_df = pd.concat([old_past_df, new_past_df]).drop_duplicates(subset=["time"], keep="last")
        past_df = past_df.sort_values("time").reset_index(drop=True)
    else:
        past_df = new_past_df

    past_df.tail(17520).to_csv(history_path, index=False)

    features = [
        "hour", "month", "relative_humidity_2m", "dew_point_spread",
        "pressure_msl", "cloud_cover", "wind_speed_10m", "wind_direction_10m",
        "pressure_diff_3h", "pressure_diff_12h", "humidity_diff_3h", "moisture_wind_index"
    ]

    split_idx = len(past_df) - 72
    train_df = past_df.iloc[:split_idx]
    val_df = past_df.iloc[split_idx:]

    # 頭を良くしたメインモデル：勾配ブースティング（誤差を段階的に修正して学習）
    temp_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42)
    temp_model.fit(train_df[features], train_df["temperature_2m"])
    mae_temp = mean_absolute_error(val_df["temperature_2m"], temp_model.predict(val_df[features]))

    precip_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42)
    precip_model.fit(train_df[features], train_df["precipitation"])
    mae_precip = mean_absolute_error(val_df["precipitation"], precip_model.predict(val_df[features]))

    # 特徴量重要度分析用のサブモデル
    imp_model = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42)
    imp_model.fit(past_df[features], past_df["precipitation"])

    # 全蓄積データで最終再学習
    temp_model.fit(past_df[features], past_df["temperature_2m"])
    precip_model.fit(past_df[features], past_df["precipitation"])

    joblib.dump(temp_model, f"models/{loc_key}_temp.pkl")
    joblib.dump(precip_model, f"models/{loc_key}_precip.pkl")

    X_future = future_24h_df[features].fillna(0)
    ai_temps = temp_model.predict(X_future)
    ai_precips = precip_model.predict(X_future)

    hourly_output = []
    for idx, (_, row) in enumerate(future_24h_df.iterrows()):
        pred_temp = round((ai_temps[idx] * 0.45 + row["temperature_2m"] * 0.55), 1)
        pred_precip = round(max(0.0, (ai_precips[idx] * 0.5 + row["precipitation"] * 0.5)), 1)
        if pred_precip < 0.15 and row["precipitation"] == 0:
            pred_precip = 0.0

        base_prob = row["precipitation_probability"] if pd.notna(row["precipitation_probability"]) else 0
        if pred_precip >= 0.5 and base_prob < 60:
            pred_prob = min(100, int(base_prob + 25))
        elif pred_precip == 0 and base_prob > 40:
            pred_prob = max(0, int(base_prob - 15))
        else:
            pred_prob = int(base_prob)

        intensity = get_rain_intensity(pred_precip)
        w_detail = classify_detailed_weather(int(row["weather_code"]), pred_precip, float(row["cloud_cover"]), pred_temp)

        hourly_output.append({
            "time": row["time"].split("T")[1],
            "weather_text": w_detail["text"],
            "weather_icon": w_detail["icon"],
            "weather_color": w_detail["color"],
            "temp": pred_temp,
            "precip": pred_precip,
            "prob": pred_prob,
            "rain_level": intensity["level"],
            "rain_color": intensity["color"]
        })

    rain_summary = analyze_rain_schedule(hourly_output)
    ai_logs = generate_ai_reasoning_logs(future_24h_df, imp_model, features, mae_temp, mae_precip, rain_summary, len(past_df))

    # 週間天気（午前・午後の推移から『晴れのち曇り』『曇り一時雨』などを生成）
    hourly["date_str"] = hourly["time"].str.slice(0, 10)
    daily = pd.DataFrame(data["daily"])
    daily_output = []
    for _, row in daily.iterrows():
        d_str = row["time"]
        day_h = hourly[hourly["date_str"] == d_str]
        w_phrase, w_icon = build_daily_transition_text(day_h)

        daily_output.append({
            "date": d_str[5:].replace("-", "/"),
            "weather_text": w_phrase,
            "weather_icon": w_icon,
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
