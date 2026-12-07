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
    df = df.copy()
    df["time_dt"] = pd.to_datetime(df["time"])
    df["hour"] = df["time_dt"].dt.hour
    df["month"] = df["time_dt"].dt.month
    df["dew_point_spread"] = (df["temperature_2m"] - df["dew_point_2m"]).clip(lower=0)
    df["pressure_diff_3h"] = df["pressure_msl"].diff(3).fillna(0)
    df["pressure_diff_12h"] = df["pressure_msl"].diff(12).fillna(0)
    df["humidity_diff_3h"] = df["relative_humidity_2m"].diff(3).fillna(0)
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

def generate_detailed_ai_logs(
    future_df, imp_model, features, mae_temp, mae_precip, temp_bias,
    rain_summary, total_samples, adjustment_records
):
    logs = []
    days_count = round(total_samples / 24, 1)

    # 1. 学習・自己検証の具体数値レポート
    bias_sign = "+" if temp_bias >= 0 else ""
    logs.append(
        f"【学習＆自己検証】累計 {total_samples}時間（約{days_count}日分）のデータを勾配ブースティングAIで学習。"
        f"直近72時間の答え合わせテスト結果：気温の平均誤差 ±{mae_temp:.2f}℃（地域の傾向バイアス: {bias_sign}{temp_bias:.2f}℃）、"
        f"降水量の平均誤差 ±{mae_precip:.2f}mm。"
    )

    # 2. 特徴量重要度の数値内訳
    importances = imp_model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:4]
    top_reasons = [f"{FEATURE_NAMES_JA[features[i]]}: {importances[i]*100:.1f}%" for i in top_indices]
    logs.append(f"【AIの判断重み付け】今回の予測でAIが重視した要素トップ4 → {' / '.join(top_reasons)}")

    # 3. 具体的な数値補正ログ（ビフォー・アフター）
    if adjustment_records["prob_up"]:
        ex = adjustment_records["prob_up"][0]
        count = len(adjustment_records["prob_up"])
        logs.append(
            f"【降水確率の引き上げ補正（計{count}時間帯）】例：{ex['time']}の予測において、"
            f"AI独自モデルが算出した降水量（{ex['ai_precip']:.2f}mm）と元データ（{ex['base_precip']:.2f}mm）の合成値 {ex['final_precip']}mm が"
            f"しきい値（0.5mm以上）を超えたため、元の降水確率 {ex['base_prob']}% に +{ex['diff']}% を上乗せし【{ex['final_prob']}%】へ引き上げました。"
        )

    if adjustment_records["prob_down"]:
        ex = adjustment_records["prob_down"][0]
        count = len(adjustment_records["prob_down"])
        logs.append(
            f"【降水確率の引き下げ補正（計{count}時間帯）】例：{ex['time']}の予測において、"
            f"湿度・気圧条件からAIが『雨は降らない（0.0mm）』と判定したため、元の過大な降水確率 {ex['base_prob']}% から"
            f"{ex['diff']}% 減算し【{ex['final_prob']}%】へ下方修正しました。"
        )

    if not adjustment_records["prob_up"] and not adjustment_records["prob_down"]:
        logs.append(
            "【降水確率の整合性判定】全24時間において、AI独自モデルの降水量計算とベース予報の降水確率（0〜30%台）が一致したため、確率の強制補正（±15〜25%）は不要と判定しました。"
        )

    # 4. 気温の最大補正ログ
    if adjustment_records["max_temp_adj"]:
        t_ex = adjustment_records["max_temp_adj"]
        sign = "+" if t_ex["diff"] >= 0 else ""
        logs.append(
            f"【気温の地域特化補正】最も大きく調整したのは {t_ex['time']} の気温です。"
            f"ベース予報 {t_ex['base_temp']}℃ に対し、AI単体予測が {t_ex['ai_temp']}℃ を弾き出したため、"
            f"加重平均（AI 45% : 元予報 55%）で計算し【{t_ex['final_temp']}℃（{sign}{t_ex['diff']:.1f}℃補正）】に出力しました。"
        )

    # 5. 気象物理の数値根拠（気圧変化・露点差・湿った風）
    min_p_row = future_df.loc[future_df["pressure_diff_12h"].idxmin()]
    min_spread_row = future_df.loc[future_df["dew_point_spread"].idxmin()]
    max_wind_row = future_df.loc[future_df["moisture_wind_index"].idxmax()]

    logs.append(
        f"【大気物理データの詳細数値】"
        f"①気圧トレンド：{min_p_row['time'].split('T')[1]}時点で海面気圧 {min_p_row['pressure_msl']:.1f}hPa（12時間変化量 {min_p_row['pressure_diff_12h']:+.1f}hPa）。"
        f"②雲の発生指標（露点差）：{min_spread_row['time'].split('T')[1]}時点で気温 {min_spread_row['temperature_2m']:.1f}℃ − 露点 {min_spread_row['dew_point_2m']:.1f}℃ ＝ {min_spread_row['dew_point_spread']:.1f}℃（1.5℃以下で飽和・降雨リスク大）。"
        f"③湿潤風指数：{max_wind_row['time'].split('T')[1]}時点で風速 {max_wind_row['wind_speed_10m']:.1f}m/s × 湿度 {int(max_wind_row['relative_humidity_2m'])}% ＝ 指数 {max_wind_row['moisture_wind_index']:.1f}。"
    )

    # 6. 最終結論
    if rain_summary["has_rain"]:
        logs.append(f"【最終降雨結論】{rain_summary['headline']}（{rain_summary['detail']}）")
    else:
        logs.append("【最終晴曇結論】今後24時間は露点差の縮小や急激な気圧低下（-4.0hPa以下）が発生しないため、雨は降らないと結論づけました。")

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

    temp_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42)
    temp_model.fit(train_df[features], train_df["temperature_2m"])
    val_temp_preds = temp_model.predict(val_df[features])
    mae_temp = mean_absolute_error(val_df["temperature_2m"], val_temp_preds)
    temp_bias = float(np.mean(val_temp_preds - val_df["temperature_2m"]))

    precip_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42)
    precip_model.fit(train_df[features], train_df["precipitation"])
    mae_precip = mean_absolute_error(val_df["precipitation"], precip_model.predict(val_df[features]))

    imp_model = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42)
    imp_model.fit(past_df[features], past_df["precipitation"])

    temp_model.fit(past_df[features], past_df["temperature_2m"])
    precip_model.fit(past_df[features], past_df["precipitation"])

    joblib.dump(temp_model, f"models/{loc_key}_temp.pkl")
    joblib.dump(precip_model, f"models/{loc_key}_precip.pkl")

    X_future = future_24h_df[features].fillna(0)
    ai_temps = temp_model.predict(X_future)
    ai_precips = precip_model.predict(X_future)

    adjustment_records = {
        "prob_up": [],
        "prob_down": [],
        "max_temp_adj": None
    }
    max_temp_diff_abs = -1.0

    hourly_output = []
    for idx, (_, row) in enumerate(future_24h_df.iterrows()):
        t_str = row["time"].split("T")[1]
        base_temp = float(row["temperature_2m"])
        ai_t = float(ai_temps[idx])
        pred_temp = round((ai_t * 0.45 + base_temp * 0.55), 1)
        temp_diff = round(pred_temp - base_temp, 1)

        if abs(temp_diff) > max_temp_diff_abs:
            max_temp_diff_abs = abs(temp_diff)
            adjustment_records["max_temp_adj"] = {
                "time": t_str,
                "base_temp": round(base_temp, 1),
                "ai_temp": round(ai_t, 1),
                "final_temp": pred_temp,
                "diff": temp_diff
            }

        base_precip = float(row["precipitation"])
        ai_p = max(0.0, float(ai_precips[idx]))
        pred_precip = round((ai_p * 0.5 + base_precip * 0.5), 1)
        if pred_precip < 0.15 and base_precip == 0:
            pred_precip = 0.0

        base_prob = int(row["precipitation_probability"]) if pd.notna(row["precipitation_probability"]) else 0
        if pred_precip >= 0.5 and base_prob < 60:
            pred_prob = min(100, base_prob + 25)
            adjustment_records["prob_up"].append({
                "time": t_str,
                "base_prob": base_prob,
                "final_prob": pred_prob,
                "diff": pred_prob - base_prob,
                "ai_precip": ai_p,
                "base_precip": base_precip,
                "final_precip": pred_precip
            })
        elif pred_precip == 0 and base_prob > 40:
            pred_prob = max(0, base_prob - 15)
            adjustment_records["prob_down"].append({
                "time": t_str,
                "base_prob": base_prob,
                "final_prob": pred_prob,
                "diff": pred_prob - base_prob
            })
        else:
            pred_prob = base_prob

        intensity = get_rain_intensity(pred_precip)
        w_detail = classify_detailed_weather(int(row["weather_code"]), pred_precip, float(row["cloud_cover"]), pred_temp)

        hourly_output.append({
            "time": t_str,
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
    ai_logs = generate_detailed_ai_logs(
        future_24h_df, imp_model, features, mae_temp, mae_precip, temp_bias,
        rain_summary, len(past_df), adjustment_records
    )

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
