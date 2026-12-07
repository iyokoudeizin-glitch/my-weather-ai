<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>独自AI天気予報（最強版）</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f0f4f8; color: #1e293b; margin: 0; padding: 16px; }
    .container { max-width: 860px; margin: 0 auto; }
    header { background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: white; padding: 20px; border-radius: 12px; margin-bottom: 16px; }
    h1 { margin: 0 0 10px 0; font-size: 1.4rem; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
    select { padding: 10px 14px; font-size: 1rem; border-radius: 8px; border: none; font-weight: bold; cursor: pointer; }
    .meta { font-size: 0.85rem; color: #cbd5e1; }
    .card { background: white; border-radius: 12px; padding: 16px; margin-bottom: 16px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
    h2 { font-size: 1.1rem; margin-top: 0; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }
    
    .rain-banner { border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; border-left: 6px solid #0284c7; background: #e0f2fe; }
    .rain-banner.clear { border-left-color: #10b981; background: #ecfdf5; }
    .rain-headline { font-size: 1.1rem; font-weight: bold; margin-bottom: 4px; color: #0f172a; }
    .rain-detail { font-size: 0.92rem; color: #334155; }

    .log-box { background: #0f172a; color: #e2e8f0; font-family: monospace; font-size: 0.86rem; padding: 14px; border-radius: 8px; line-height: 1.65; }
    .log-item { margin-bottom: 8px; padding-left: 10px; border-left: 3px solid #38bdf8; }
    
    .hourly-scroll { display: flex; overflow-x: auto; gap: 10px; padding-bottom: 8px; }
    .hour-box { min-width: 94px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 6px; text-align: center; }
    .hour-box.rainy { background: #f0f9ff; border-color: #7dd3fc; }
    .hour-time { font-weight: bold; font-size: 0.9rem; }
    .hour-icon { font-size: 1.6rem; margin: 4px 0 2px 0; }
    .hour-wtext { font-size: 0.75rem; font-weight: bold; margin-bottom: 4px; }
    .hour-temp { font-weight: bold; color: #ef4444; }
    .hour-prob { font-size: 0.8rem; color: #0284c7; margin-top: 2px; }
    .hour-precip { font-size: 0.78rem; color: #475569; font-weight: bold; }
    .rain-badge { display: inline-block; margin-top: 5px; padding: 2px 6px; font-size: 0.7rem; border-radius: 4px; color: white; font-weight: bold; }

    table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
    th, td { padding: 10px 6px; text-align: center; border-bottom: 1px solid #e2e8f0; }
    .daily-weather-cell { display: flex; align-items: center; justify-content: center; gap: 6px; font-weight: bold; }
    .max-t { color: #ef4444; font-weight: bold; }
    .min-t { color: #3b82f6; font-weight: bold; }
    .conf-badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: bold; }
    .conf-high { background: #dcfce7; color: #166534; }
    .conf-mid { background: #fef9c3; color: #854d0e; }
    .conf-low { background: #fee2e2; color: #991b1b; }
    .conf-note { display: block; font-size: 0.72rem; color: #64748b; margin-top: 2px; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>⚡ 4大スパコン融合×高層空間AI ピンポイント天気予報</h1>
    <div class="controls">
      <select id="locationSelect"></select>
      <div class="meta" id="metaInfo">データ読み込み中...</div>
    </div>
  </header>

  <div class="rain-banner" id="rainBanner">
    <div class="rain-headline" id="rainHeadline">雨の予測を解析中...</div>
    <div class="rain-detail" id="rainDetail"></div>
  </div>

  <div class="card">
    <h2>⏱ 1時間ごとのAI独自予測（24時間・天気の種類・雨の強さ）</h2>
    <div class="hourly-scroll" id="hourlyContainer"></div>
  </div>

  <div class="card">
    <h2>📅 週間AI独自予報（7日間・4大スパコン会議＆予報信頼度）</h2>
    <table>
      <thead>
        <tr>
          <th>日付</th>
          <th>AI予測天気</th>
          <th>最高 / 最低</th>
          <th>降水確率 / 量</th>
          <th>予報信頼度（4機関一致）</th>
        </tr>
      </thead>
      <tbody id="dailyContainer"></tbody>
    </table>
  </div>

  <div class="card">
    <h2>🧠 AIの学習・空間高層解析・数値補正ログ</h2>
    <div class="log-box" id="aiLogContainer">ログを読み込み中...</div>
  </div>
</div>

<script>
  let weatherData = null;

  function renderLocation(key) {
    const loc = weatherData.locations[key];
    document.getElementById("metaInfo").textContent =
      `最終更新: ${weatherData.updated_at}（AI学習データ: ${loc.trained_samples}時間分）`;

    const bannerEl = document.getElementById("rainBanner");
    const headlineEl = document.getElementById("rainHeadline");
    const detailEl = document.getElementById("rainDetail");
    if (loc.rain_summary) {
      headlineEl.textContent = loc.rain_summary.headline;
      detailEl.textContent = loc.rain_summary.detail;
      if (loc.rain_summary.has_rain) {
        bannerEl.classList.remove("clear");
      } else {
        bannerEl.classList.add("clear");
      }
    }

    const hourlyEl = document.getElementById("hourlyContainer");
    hourlyEl.innerHTML = loc.hourly.map(h => {
      const isRainy = h.precip > 0 || h.prob >= 60;
      const badgeHtml = h.precip > 0
        ? `<div class="rain-badge" style="background:${h.rain_color};">${h.rain_level}</div>`
        : `<div class="rain-badge" style="background:#cbd5e1; color:#475569;">雨なし</div>`;
      return `
        <div class="hour-box ${isRainy ? 'rainy' : ''}">
          <div class="hour-time">${h.time}</div>
          <div class="hour-icon">${h.weather_icon || "🌤️"}</div>
          <div class="hour-wtext" style="color:${h.weather_color || '#334155'};">${h.weather_text || ""}</div>
          <div class="hour-temp">${h.temp}℃</div>
          <div class="hour-prob">💧${h.prob}%</div>
          <div class="hour-precip">${h.precip}mm</div>
          ${badgeHtml}
        </div>
      `;
    }).join("");

    const dailyEl = document.getElementById("dailyContainer");
    dailyEl.innerHTML = loc.daily.map(d => {
      const conf = d.confidence || 80;
      let confClass = "conf-high";
      if (conf < 65) confClass = "conf-low";
      else if (conf < 80) confClass = "conf-mid";

      return `
        <tr>
          <td><strong>${d.date}</strong></td>
          <td>
            <div class="daily-weather-cell">
              <span style="font-size:1.3rem;">${d.weather_icon || "🌤️"}</span>
              <span>${d.weather_text || ""}</span>
            </div>
          </td>
          <td><span class="max-t">${d.temp_max}℃</span> / <span class="min-t">${d.temp_min}℃</span></td>
          <td><span style="color:#0284c7; font-weight:bold;">${d.prob_max}%</span> <span style="font-size:0.8rem; color:#64748b;">(${d.precip_sum}mm)</span></td>
          <td>
            <span class="conf-badge ${confClass}">信頼度 ${conf}%</span>
            <span class="conf-note">${d.consensus_note || ""}</span>
          </td>
        </tr>
      `;
    }).join("");

    const logEl = document.getElementById("aiLogContainer");
    if (loc.ai_logs && loc.ai_logs.length > 0) {
      logEl.innerHTML = loc.ai_logs.map(log => `<div class="log-item">${log}</div>`).join("");
    }
  }

  async function init() {
    const res = await fetch("./weather_data.json?t=" + Date.now());
    weatherData = await res.json();

    const select = document.getElementById("locationSelect");
    Object.keys(weatherData.locations).forEach(key => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = weatherData.locations[key].name;
      select.appendChild(opt);
    });

    select.addEventListener("change", (e) => renderLocation(e.target.value));
    renderLocation(select.value);
  }

  init();
</script>
</body>
</html>
