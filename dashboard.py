import streamlit as st
import pandas as pd
import os
from collections import defaultdict
from datetime import datetime, timezone
from streamlit_autorefresh import st_autorefresh

LOG_FILE = "logs/security.log"

st.set_page_config(
    page_title="AI Cloud Security Monitor",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;500;600&display=swap');

    .stApp { background-color: #080c10; color: #e6edf3; font-family: 'Inter', sans-serif; }

    div[data-testid="metric-container"] {
        background: #0d1117;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 16px;
    }

    .attack-card {
        background: #0d1117;
        border-left: 4px solid #f85149;
        border-radius: 6px;
        padding: 8px 14px;
        margin: 4px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .attack-name { font-size: 0.88rem; color: #e6edf3; font-weight: 500; font-family: 'JetBrains Mono', monospace; }
    .attack-count {
        color: white; border-radius: 10px;
        padding: 2px 10px; font-weight: 700;
        font-size: 0.9rem; min-width: 40px; text-align: center;
        font-family: 'JetBrains Mono', monospace;
    }
    .ddos  { background: #b91c1c; }
    .brute { background: #c2500a; }
    .bot   { background: #6d28d9; }
    .infil { background: #065f46; }
    .dos   { background: #9d174d; }
    .web   { background: #1d4ed8; }
    .other { background: #374151; }

    .status-banner {
        border-radius: 10px; padding: 18px 24px;
        font-size: 1.25rem; font-weight: 700;
        text-align: center; margin: 12px 0;
        letter-spacing: 0.04em;
        font-family: 'JetBrains Mono', monospace;
    }
    .status-idle {
        background: #0d1117; color: #8b949e;
        border: 1px dashed #30363d;
    }
    .status-normal {
        background: #0a1f0a; color: #3fb950;
        border: 1px solid #238636;
        box-shadow: 0 0 12px rgba(35, 134, 54, 0.15);
    }
    .status-warn {
        background: #1a1200; color: #d29922;
        border: 1px solid #9e6a03;
        box-shadow: 0 0 12px rgba(158, 106, 3, 0.2);
    }
    .status-attack {
        background: #1a0505; color: #f85149;
        border: 2px solid #f85149;
        box-shadow: 0 0 20px rgba(248, 81, 73, 0.3);
        animation: pulse-attack 1.8s ease-in-out infinite;
    }
    .status-critical {
        background: #200000; color: #ff6b6b;
        border: 2px solid #ff4444;
        box-shadow: 0 0 32px rgba(255, 68, 68, 0.5);
        animation: pulse-critical 1s ease-in-out infinite;
    }

    @keyframes pulse-attack {
        0%,100% { box-shadow: 0 0 10px rgba(248,81,73,0.3); }
        50%     { box-shadow: 0 0 28px rgba(248,81,73,0.6); }
    }
    @keyframes pulse-critical {
        0%,100% { box-shadow: 0 0 20px rgba(255,68,68,0.4); }
        50%     { box-shadow: 0 0 40px rgba(255,68,68,0.8); }
    }

    .dot {
        display: inline-block; width: 10px; height: 10px;
        border-radius: 50%; margin-right: 10px; vertical-align: middle;
    }
    .dot-idle   { background: #444; }
    .dot-ok     { background: #3fb950; box-shadow: 0 0 6px #3fb950; animation: blink 2s infinite; }
    .dot-warn   { background: #d29922; box-shadow: 0 0 6px #d29922; }
    .dot-attack { background: #f85149; box-shadow: 0 0 10px #f85149; animation: blink 0.8s infinite; }
    .dot-crit   { background: #ff4444; box-shadow: 0 0 14px #ff4444; animation: blink 0.4s infinite; }

    @keyframes blink { 0%,100% { opacity:1; } 50% { opacity:0.3; } }

    h1, h2, h3 { color: #58a6ff !important; font-family: 'JetBrains Mono', monospace !important; }
    hr { border-color: #21262d; }

    /* Severity bar colours via CSS targeting Streamlit's vega-lite chart */
    .sev-legend { display:flex; gap:16px; margin-bottom:6px; flex-wrap:wrap; }
    .sev-dot { width:12px; height:12px; border-radius:3px; display:inline-block; margin-right:5px; vertical-align:middle; }
</style>
""", unsafe_allow_html=True)

# header
c1, c2 = st.columns([1, 9])
with c1:
    st.markdown("<div style='font-size:3rem;line-height:1.1;padding-top:8px'>🛡️</div>",
                unsafe_allow_html=True)
with c2:
    st.markdown("<h1 style='margin:0;font-size:1.8rem'>AI Cloud Security Monitor</h1>",
                unsafe_allow_html=True)
    st.markdown(
        "<span style='color:#8b949e;font-family:JetBrains Mono,monospace;font-size:0.8rem'>"
        "CICIDS 2018 &nbsp;·&nbsp; Random Forest &nbsp;·&nbsp; Real-Time ML Detection"
        "</span>",
        unsafe_allow_html=True,
    )

st.markdown("---")
st_autorefresh(interval=3000, key="refresh")


def classify_attack(label: str) -> tuple:
    l = label.lower()
    if "ddos" in l:                                    return "ddos",  "DDoS"
    elif "brute" in l or "ftp" in l or "ssh" in l:    return "brute", "Brute Force"
    elif "bot" in l:                                   return "bot",   "Bot"
    elif "infiltr" in l:                               return "infil", "Infiltration"
    elif "dos" in l:                                   return "dos",   "DoS"
    elif "web" in l or "sql" in l or "xss" in l:      return "web",   "Web Attack"
    else:                                              return "other", "Other"


def load_logs() -> pd.DataFrame:
    empty = pd.DataFrame(columns=["timestamp","prediction","score","severity","attack_types"])
    if not os.path.exists(LOG_FILE):
        return empty
    rows = []
    with open(LOG_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 5:
                continue
            try:
                timestamp  = parts[0]
                prediction = parts[2].split("=",1)[1].strip()
                score      = float(parts[3].split("=",1)[1].strip())
                severity   = parts[4].split("=",1)[1].strip()
                attack_types: dict = {}
                if len(parts) >= 6:
                    at_str = parts[5].split("=",1)[1].strip()
                    if at_str and at_str.lower() != "none":
                        for item in at_str.split(";"):
                            if "=" in item:
                                *nm, cnt = item.split("=")
                                name = "=".join(nm).strip()
                                try:   attack_types[name] = int(cnt.strip())
                                except ValueError: pass
                rows.append([timestamp, prediction, score, severity, attack_types])
            except Exception:
                continue
    if not rows:
        return empty
    df = pd.DataFrame(rows, columns=["timestamp","prediction","score","severity","attack_types"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S,%f", errors="coerce")
    return df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def get_attack_totals(df: pd.DataFrame) -> dict:
    totals: dict = defaultdict(int)
    for at_dict in df["attack_types"]:
        if isinstance(at_dict, dict):
            for k, v in at_dict.items():
                if k and k.lower() not in ("none","benign",""):
                    totals[k.strip()] += v
    return dict(sorted(totals.items(), key=lambda x: x[1], reverse=True))


SEVERITY_ORDER = ["CRITICAL","HIGH","MEDIUM","LOW","NORMAL"]
SEVERITY_COLOR = {
    "CRITICAL": "#f85149",
    "HIGH":     "#ffa657",
    "MEDIUM":   "#d29922",
    "LOW":      "#3fb950",
    "NORMAL":   "#8b949e",
}

df            = load_logs()
total_events  = len(df)
attack_totals = get_attack_totals(df) if total_events > 0 else {}

if total_events > 0:
    now_utc         = pd.Timestamp.now().replace(tzinfo=None)
    cutoff          = now_utc - pd.Timedelta(seconds=60)
    ts_naive        = df["timestamp"].dt.tz_localize(None) if df["timestamp"].dt.tz is not None else df["timestamp"]
    recent_df       = df[ts_naive >= cutoff]
    alerts_last_min = len(recent_df)
    critical_count  = len(df[df["severity"] == "CRITICAL"])
    high_count      = len(df[df["severity"] == "HIGH"])
    avg_score       = df["score"].mean()
    unique_types    = len(attack_totals)
    total_atk_flows = sum(attack_totals.values())

    recent_batch_alerts = len(recent_df[recent_df["prediction"] == "Batch Alert"])
    recent_attacks  = sum(
        sum(d.values()) for d in recent_df["attack_types"]
        if isinstance(d, dict)
    )
    recent_critical = len(recent_df[recent_df["severity"] == "CRITICAL"])
    recent_high     = len(recent_df[recent_df["severity"] == "HIGH"])
    recent_medium   = len(recent_df[recent_df["severity"] == "MEDIUM"])

    if recent_critical >= 3:
        status_class = "status-critical"
        dot_class    = "dot-crit"
        status_text  = "SYSTEM UNDER ATTACK"
        status_sub   = f"{recent_critical} CRITICAL batches detected in last 60s"

    elif recent_batch_alerts > 0 and (recent_critical > 0 or recent_high > 0):
        status_class = "status-attack"
        dot_class    = "dot-attack"
        top_attack   = max(attack_totals, key=attack_totals.get) if attack_totals else "Unknown"
        status_text  = "ATTACK DETECTED"
        status_sub   = f"Active threat: {top_attack}"

    elif recent_batch_alerts > 0 and recent_medium > 0:
        status_class = "status-warn"
        dot_class    = "dot-warn"
        top_attack   = max(attack_totals, key=attack_totals.get) if attack_totals else "Unknown"
        status_text  = "SUSPICIOUS ACTIVITY"
        status_sub   = f"{recent_batch_alerts} suspicious batches in last 60s · {top_attack}"

    elif recent_batch_alerts > 0:
        status_class = "status-warn"
        dot_class    = "dot-warn"
        status_text  = "SUSPICIOUS ACTIVITY"
        status_sub   = f"{recent_batch_alerts} low-confidence alerts in last 60s"

    else:
        status_class = "status-normal"
        dot_class    = "dot-ok"
        status_text  = "SYSTEM NORMAL"
        status_sub   = f"Monitoring active · {total_events:,} events logged · No recent attacks"

else:
    alerts_last_min = critical_count = unique_types = total_atk_flows = 0
    high_count = 0
    avg_score = 0.0
    status_class = "status-idle"
    dot_class    = "dot-idle"
    status_text  = "WAITING FOR DATA"
    status_sub   = "Start main.py (monitor service) to begin real-time simulation"


st.markdown(f"""
<div class='status-banner {status_class}'>
  <span class='dot {dot_class}'></span>
  {status_text}
  <div style='font-size:0.75rem;font-weight:400;opacity:0.75;margin-top:4px;
              font-family:Inter,sans-serif;letter-spacing:0'>{status_sub}</div>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Events",       total_events)
m2.metric("Batches (Last 60s)", alerts_last_min)
m3.metric("Critical Alerts",    critical_count)
m4.metric("Attack Types",       unique_types)
m5.metric("Avg Score",          f"{avg_score:.4f}")

st.markdown("---")

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("### Live Attack Type Counter")
    if attack_totals:
        for label, count in list(attack_totals.items())[:15]:
            css_class, _ = classify_attack(label)
            pct = count / total_atk_flows * 100 if total_atk_flows > 0 else 0
            st.markdown(
                f"<div class='attack-card'>"
                f"<span class='attack-name'>{label}</span>"
                f"<span class='attack-count {css_class}'>{count:,}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.progress(min(pct / 100, 1.0), text=f"{pct:.1f}% of confirmed attack flows")
    else:
        st.markdown(
            "<div style='color:#8b949e;font-size:0.85rem;padding:4px 0'>"
            "Counter will populate once the monitor starts detecting attacks."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Expected attack types from CICIDS 2018:**")
        for name, css in [
            ("DDoS - LOIC-HTTP / LOIC-UDP / HOIC", "ddos"),
            ("FTP-BruteForce / SSH-Bruteforce",     "brute"),
            ("Brute Force - Web / Brute Force - XSS","brute"),
            ("SQL Injection",                        "web"),
            ("DoS - SlowLoris / Hulk / GoldenEye",  "dos"),
            ("Infiltration",                         "infil"),
            ("Bot",                                  "bot"),
        ]:
            st.markdown(
                f"<div class='attack-card'>"
                f"<span class='attack-name'>{name}</span>"
                f"<span class='attack-count {css}' style='opacity:0.35'>-</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

with right:
    st.markdown("### Attack Type Distribution")
    if attack_totals:
        try:
            import altair as alt
            atk_df = pd.DataFrame(
                list(attack_totals.items())[:12], columns=["Attack Type", "Flows Detected"]
            )
            atk_chart = (
                alt.Chart(atk_df)
                .mark_bar(color="#58a6ff")
                .encode(
                    x=alt.X("Attack Type:N", axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e")),
                    y=alt.Y("Flows Detected:Q",
                            scale=alt.Scale(domainMin=0, zero=True),
                            axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e")),
                    tooltip=["Attack Type", "Flows Detected"],
                )
                .properties(height=280)
                .configure_view(strokeWidth=0, fill="#0d1117")
                .configure_axis(gridColor="#21262d", domainColor="#21262d")
            )
            st.altair_chart(atk_chart, use_container_width=True)
        except ImportError:
            chart_df = pd.DataFrame(
                list(attack_totals.items())[:12], columns=["Attack Type", "Flows Detected"]
            ).set_index("Attack Type")
            st.bar_chart(chart_df)
    else:
        st.info("Chart will appear once attacks are logged.")

    st.markdown("---")
    st.markdown("### Attack Score Over Time (Last 1 Hour)")
    if total_events > 0:
        try:
            import altair as alt
            score_df = df[["timestamp", "score"]].copy()
            t_max = score_df["timestamp"].max()
            t_min_default = t_max - pd.Timedelta(hours=1)
            x_pan_score = alt.selection_interval(bind="scales", encodings=["x"])
            score_chart = (
                alt.Chart(score_df)
                .mark_line(color="#58a6ff")
                .encode(
                    x=alt.X("timestamp:T",
                            scale=alt.Scale(domain=[t_min_default.isoformat(), t_max.isoformat()]),
                            axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e", title="Time")),
                    y=alt.Y("score:Q",
                            scale=alt.Scale(domainMin=0),
                            axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e")),
                    tooltip=["timestamp:T", "score:Q"],
                )
                .add_params(x_pan_score)
                .properties(height=220)
                .configure_view(strokeWidth=0, fill="#0d1117")
                .configure_axis(gridColor="#21262d", domainColor="#21262d")
            )
            st.altair_chart(score_chart, use_container_width=True)
        except ImportError:
            st.line_chart(df[["timestamp", "score"]].set_index("timestamp"))
    else:
        st.info("Waiting for data...")

st.markdown("---")

# Severity Breakdown
st.markdown("### Severity Breakdown")
if total_events > 0:
    sev_counts = (
        df["severity"].value_counts()
        .reindex(SEVERITY_ORDER, fill_value=0)
        .reset_index()
    )
    sev_counts.columns = ["Severity", "Count"]

    # text legend
    legend_parts = []
    for sev in SEVERITY_ORDER:
        cnt = int(sev_counts.loc[sev_counts["Severity"] == sev, "Count"].iloc[0])
        legend_parts.append(
            f"<span style='font-family:JetBrains Mono,monospace;font-size:0.82rem;"
            f"font-weight:600;color:#e6edf3'>{sev}</span> "
            f"<span style='color:#8b949e;font-size:0.78rem'>({cnt:,})</span>"
        )
    legend_html = (
        "<div class='sev-legend'>" + "".join(legend_parts) + "</div>"
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    # Altair chart
    try:
        import altair as alt
        chart = (
            alt.Chart(sev_counts)
            .mark_bar(color="#58a6ff")
            .encode(
                x=alt.X("Severity:N", sort=SEVERITY_ORDER, axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e")),
                y=alt.Y("Count:Q", scale=alt.Scale(domainMin=0, zero=True), axis=alt.Axis(labelColor="#8b949e", titleColor="#8b949e")),
                tooltip=["Severity", "Count"],
            )
            .properties(height=280)
            .configure_view(strokeWidth=0, fill="#0d1117")
            .configure_axis(gridColor="#21262d", domainColor="#21262d")
        )
        st.altair_chart(chart, use_container_width=True)
    except ImportError:
        # Altair not available — fall back to plain bar chart
        st.bar_chart(sev_counts.set_index("Severity"))
else:
    st.info("No data yet.")

st.markdown("---")

# ── Recent Events — Latest 100 events, newest first ──
st.markdown(f"### Latest 100 Events — newest first")
if total_events > 0:
    # Show only the latest 100 rows sorted newest first; reset_index so row numbers start at 1
    disp = df.sort_values("timestamp", ascending=False).head(100).reset_index(drop=True).copy()
    disp.index = disp.index + 1   # 1-based row numbers

    disp["attack_types"] = disp["attack_types"].apply(
        lambda d: ", ".join(f"{k} ({v})" for k, v in d.items())
        if isinstance(d, dict) and d else "-"
    )

    styled = (
        disp[["timestamp", "prediction", "score", "severity", "attack_types"]]
        .style
        .map(
            lambda v: f"color:{SEVERITY_COLOR.get(v,'#8b949e')};font-weight:bold",
            subset=["severity"],
        )
    )
    # height=600 makes the table scrollable — all rows accessible without pagination
    st.dataframe(styled, use_container_width=True, height=600)
else:
    st.markdown(
        "<div style='background:#0d1117;border:1px dashed #30363d;border-radius:8px;"
        "padding:24px;text-align:center;color:#8b949e;font-family:JetBrains Mono,monospace'>"
        "No events yet - start the monitor service to begin simulation."
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#484f58;font-size:0.75rem;"
    "font-family:JetBrains Mono,monospace'>"
    "AI Cloud Security Monitor &nbsp;·&nbsp; CICIDS 2018 Dataset "
    "&nbsp;·&nbsp; Auto-refreshing every 3s"
    "</div>",
    unsafe_allow_html=True,
)