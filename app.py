"""FlyPredict: flight delay analytics and prediction dashboard.

Runs on Streamlit Community Cloud (and locally) with:  streamlit run app.py
Only relative paths are used; the dashboard reads small precomputed files from
data/analytics/ and the trained models from models/. It never loads the full raw dataset.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

from flypredict_utils import (AIRLINES, AIRPORTS, ALL_FEATURES, WEATHER, build_single_flight,
                              is_peak_period)

# ------------------------------------------------------------------ page config
st.set_page_config(page_title="FlyPredict", page_icon="✈️", layout="wide",
                   initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ANALYTICS_DIR = DATA_DIR / "analytics"
MODEL_PATH = BASE_DIR / "models" / "flight_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessing_pipeline.pkl"
SAMPLE_PATH = DATA_DIR / "flights_sample.csv"

INK, AMBER, SLATE, MIST = "#14213D", "#FCA311", "#5C677D", "#EEF2F7"
GREEN, ORANGE, RED = "#2A9D8F", "#E58F1F", "#D1495B"
# lighter tints used on the dark boarding-pass card
PASS_GREEN, PASS_ORANGE, PASS_RED = "#5FD3C2", "#FFB454", "#FF7A88"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PAGES = ["Overview", "Delay analytics", "Predict a flight", "Model performance", "Data explorer", "About"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea {{
    font-family: 'Manrope', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
.hero-title {{ font-size: clamp(1.9rem, 4.5vw, 3rem); font-weight: 800; color: {INK};
    line-height: 1.1; margin: 0 0 .5rem 0; }}
.hero-sub {{ font-size: 1.05rem; color: {SLATE}; max-width: 46rem; margin-bottom: 1.4rem; }}
div[data-testid="stMetric"] {{ background: {MIST}; border-radius: 6px; padding: .8rem 1rem; }}
.pass {{ display: flex; flex-wrap: wrap; background: {INK}; color: #fff; border-radius: 10px;
    overflow: hidden; margin: .5rem 0 1.2rem 0; }}
.pass-main {{ flex: 2 1 320px; padding: 1.4rem 1.6rem; }}
.pass-stub {{ flex: 1 1 200px; padding: 1.4rem 1.6rem; border-left: 2px dashed {SLATE};
    display: flex; flex-direction: column; justify-content: center; }}
.pass-kicker {{ font-size: .85rem; color: #B8C2D6; }}
.pass-route {{ font-size: clamp(2.2rem, 7vw, 3.6rem); font-weight: 800; color: {AMBER};
    line-height: 1.05; margin: .2rem 0; }}
.pass-cities {{ font-size: 1rem; color: #E6EBF5; }}
.pass-risk {{ font-size: clamp(2.4rem, 6vw, 3.4rem); font-weight: 800; line-height: 1; }}
.pass-tier {{ font-size: 1.05rem; font-weight: 700; margin-top: .25rem; }}
@media (max-width: 640px) {{
    .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
    .pass-stub {{ border-left: none; border-top: 2px dashed {SLATE}; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ safe file loading
def require_file(path: Path, hint: str = "") -> None:
    """Stop the app with a clear, actionable message if a required file is missing."""
    if not path.exists():
        rel = path.relative_to(BASE_DIR).as_posix()
        st.error(
            f"**Missing file: `{rel}`**\n\n"
            "The app could not find this file in the repository. Make sure it was uploaded to "
            "GitHub (folder names are case-sensitive) and, if you changed the data or model, "
            "regenerate it:\n\n"
            "```\npython scripts/generate_dataset.py\npython scripts/train_model.py\n"
            "python scripts/build_analytics.py\n```\n" + hint
        )
        st.stop()


@st.cache_data(show_spinner=False)
def _read_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _read_json(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def get_csv(name: str, folder: Path = ANALYTICS_DIR) -> pd.DataFrame:
    require_file(folder / name)
    return _read_csv(str(folder / name))


def get_json(name: str) -> dict:
    require_file(ANALYTICS_DIR / name)
    return _read_json(str(ANALYTICS_DIR / name))


@st.cache_resource(show_spinner="Loading prediction model…")
def _load_models():
    """Load the pickled preprocessing pipeline and model bundle once per server process."""
    try:
        pre = joblib.load(PREPROCESSOR_PATH)
        bundle = joblib.load(MODEL_PATH)
        return pre, bundle, None
    except Exception as exc:  # noqa: BLE001 (we show the reason to the user)
        return None, None, f"{type(exc).__name__}: {exc}"


def get_models():
    require_file(MODEL_PATH)
    require_file(PREPROCESSOR_PATH)
    pre, bundle, err = _load_models()
    if err:
        st.error(
            "**The model files exist but could not be loaded.**\n\n"
            f"`{err}`\n\n"
            "This usually means the scikit-learn version on the server differs from the one used "
            "to train the model. Fix: run `python scripts/train_model.py` with the versions from "
            "`requirements.txt`, then commit the new files in `models/`."
        )
        st.stop()
    trained_with = bundle.get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        st.warning(f"Model trained with scikit-learn {trained_with}; this server has "
                   f"{sklearn.__version__}. Predictions may be affected. Retrain if you see errors.")
    return pre, bundle


# ------------------------------------------------------------------ helpers
def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), template="plotly_white",
        font=dict(family="Manrope, system-ui, sans-serif", color=INK),
        title=dict(font=dict(size=15)), coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


RISK_SCALE = [[0, "#BFD9D5"], [0.5, AMBER], [1, RED]]


def risk_tier(p: float) -> tuple[str, str]:
    if p < 0.20:
        return "Low risk", PASS_GREEN
    if p < 0.40:
        return "Moderate risk", PASS_ORANGE
    if p < 0.60:
        return "High risk", PASS_RED
    return "Very high risk", PASS_RED


def predict(pre, bundle, flights: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = pre.transform(flights[ALL_FEATURES])
    return bundle["classifier"].predict_proba(X)[:, 1], bundle["regressor"].predict(X)


def hour_label(h: int) -> str:
    return f"{int(h):02d}:00"


# ------------------------------------------------------------------ sidebar navigation
st.sidebar.markdown(f"<div style='font-size:1.5rem;font-weight:800;color:{INK}'>✈️ FlyPredict</div>",
                    unsafe_allow_html=True)
st.sidebar.caption("Flight delay analytics and prediction")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Demo dataset: synthetic flights between 14 Indian airports on fictional airlines. "
                   "Not real operational data.")


# ================================================================== PAGES
def page_overview():
    k = get_json("kpis.json")
    st.markdown("<div class='hero-title'>Will your flight leave on time?</div>"
                "<div class='hero-sub'>FlyPredict studies "
                f"{k['total_flights']:,} flights to show when, where and why departures run late, "
                "and estimates the delay risk of a flight you choose.</div>", unsafe_allow_html=True)

    c = st.columns(4)
    c[0].metric("Flights analysed", f"{k['total_flights']:,}")
    c[1].metric("Delayed 15+ min", f"{k['delay_rate_pct']}%")
    c[2].metric("Average delay", f"{k['avg_delay_min']} min")
    c[3].metric("Delayed 60+ min", f"{k['severe_delay_pct']}%")

    left, right = st.columns(2)
    hour = get_csv("by_hour.csv").assign(label=lambda d: d["scheduled_dep_hour"].map(hour_label))
    fig = px.bar(hour, x="label", y="delay_rate", color="delay_rate", color_continuous_scale=RISK_SCALE,
                 title="Share of flights delayed, by scheduled departure hour",
                 labels={"label": "Scheduled departure", "delay_rate": "Delayed (%)"})
    left.plotly_chart(style(fig))

    hist = get_csv("delay_histogram.csv")
    fig = px.bar(hist, x="bin_start", y="flights", title="How late are flights? (minutes vs schedule)",
                 labels={"bin_start": "Minutes late (negative = early; last bar = 180+)", "flights": "Flights"})
    fig.update_traces(marker_color=INK)
    right.plotly_chart(style(fig))

    st.info("Go to **Predict a flight** in the sidebar to estimate the delay risk of a specific route, "
            "time and weather condition.")


def page_analytics():
    st.header("Delay analytics")
    t1, t2, t3, t4 = st.tabs(["Airlines and airports", "Time patterns", "Weather", "Routes"])

    with t1:
        a, b = st.columns(2)
        air = get_csv("by_airline.csv").sort_values("delay_rate")
        fig = px.bar(air, x="delay_rate", y="airline", orientation="h", color="delay_rate",
                     color_continuous_scale=RISK_SCALE, title="Delayed flights by airline (%)",
                     labels={"delay_rate": "Delayed (%)", "airline": ""})
        a.plotly_chart(style(fig))
        org = get_csv("by_origin.csv").sort_values("delay_rate")
        fig = px.bar(org, x="delay_rate", y="origin", orientation="h", color="delay_rate",
                     color_continuous_scale=RISK_SCALE, title="Delayed flights by departure airport (%)",
                     labels={"delay_rate": "Delayed (%)", "origin": ""})
        b.plotly_chart(style(fig, 420))
        st.dataframe(air.sort_values("delay_rate", ascending=False).rename(columns={
            "airline": "Airline", "flights": "Flights", "delay_rate": "Delayed (%)",
            "avg_delay_min": "Avg delay (min)"}), hide_index=True)

    with t2:
        heat = get_csv("heatmap_dow_hour.csv")
        pivot = heat.pivot(index="day_of_week", columns="scheduled_dep_hour", values="is_delayed")
        pivot.index = [DAYS[i] for i in pivot.index]
        fig = px.imshow(pivot, aspect="auto", color_continuous_scale=RISK_SCALE,
                        labels=dict(x="Scheduled departure hour", y="", color="Delayed (%)"),
                        title="Delay rate by weekday and hour (%)")
        st.plotly_chart(style(fig, 330))
        a, b = st.columns(2)
        mon = get_csv("by_month.csv").assign(name=lambda d: d["month"].map(lambda m: MONTHS[m - 1]))
        fig = px.line(mon, x="name", y="delay_rate", markers=True, title="Delay rate by month (%)",
                      labels={"name": "", "delay_rate": "Delayed (%)"})
        fig.update_traces(line_color=INK)
        a.plotly_chart(style(fig))
        dow = get_csv("by_dow.csv").assign(name=lambda d: d["day_of_week"].map(lambda i: DAYS[i]))
        fig = px.bar(dow, x="name", y="delay_rate", color="delay_rate", color_continuous_scale=RISK_SCALE,
                     title="Delay rate by weekday (%)", labels={"name": "", "delay_rate": "Delayed (%)"})
        b.plotly_chart(style(fig))
        peak = get_csv("by_peak.csv")
        if len(peak) == 2:
            on, off = peak.set_index("is_peak_period").loc[1], peak.set_index("is_peak_period").loc[0]
            st.caption(f"Festive and holiday travel periods: {on['delay_rate']:.1f}% of flights delayed, "
                       f"versus {off['delay_rate']:.1f}% on other days.")

    with t3:
        a, b = st.columns(2)
        wx = get_csv("by_weather.csv").sort_values("delay_rate")
        fig = px.bar(wx, x="delay_rate", y="weather", orientation="h", color="delay_rate",
                     color_continuous_scale=RISK_SCALE, title="Delay rate by weather at departure (%)",
                     labels={"delay_rate": "Delayed (%)", "weather": ""})
        a.plotly_chart(style(fig))
        fig = px.bar(wx, x="avg_delay_min", y="weather", orientation="h", color="avg_delay_min",
                     color_continuous_scale=RISK_SCALE, title="Average delay by weather (minutes)",
                     labels={"avg_delay_min": "Minutes", "weather": ""})
        b.plotly_chart(style(fig))
        ow = get_csv("by_origin_weather.csv")
        piv = ow.pivot(index="origin", columns="weather", values="delay_rate").reindex(columns=WEATHER)
        fig = px.imshow(piv, aspect="auto", color_continuous_scale=RISK_SCALE, text_auto=".0f",
                        labels=dict(x="", y="", color="Delayed (%)"),
                        title="Delay rate by airport and weather (%)")
        st.plotly_chart(style(fig, 460))

    with t4:
        routes = get_csv("by_route.csv")
        n = st.slider("Routes to show", 5, 20, 10)
        a, b = st.columns(2)
        worst = routes.nlargest(n, "delay_rate").sort_values("delay_rate")
        best = routes.nsmallest(n, "delay_rate").sort_values("delay_rate", ascending=False)
        fig = px.bar(worst, x="delay_rate", y="route", orientation="h", title=f"Top {n} most delay-prone routes (%)",
                     labels={"delay_rate": "Delayed (%)", "route": ""})
        fig.update_traces(marker_color=RED)
        a.plotly_chart(style(fig, 80 + 28 * n))
        fig = px.bar(best, x="delay_rate", y="route", orientation="h", title=f"Top {n} most punctual routes (%)",
                     labels={"delay_rate": "Delayed (%)", "route": ""})
        fig.update_traces(marker_color=GREEN)
        b.plotly_chart(style(fig, 80 + 28 * n))
        st.caption("Routes with fewer than 60 flights are left out so the percentages are reliable.")


def page_predict():
    pre, bundle = get_models()
    st.header("Predict a flight")
    st.write("Choose your flight details. The model compares them with the 60,000 flights it learned from.")

    codes = list(AIRPORTS)
    fmt = lambda c: f"{c}  {AIRPORTS[c]['city']}"  # noqa: E731
    with st.form("flight_form"):
        c1, c2, c3 = st.columns(3)
        origin = c1.selectbox("From", codes, index=codes.index("BLR"), format_func=fmt)
        dest = c2.selectbox("To", codes, index=codes.index("DEL"), format_func=fmt)
        airline = c3.selectbox("Airline", AIRLINES)
        c4, c5, c6 = st.columns(3)
        travel_date = c4.date_input("Travel date", value=date.today())
        hour = c5.slider("Scheduled departure hour", 0, 23, 18, format="%d:00")
        weather = c6.selectbox("Weather at departure", WEATHER)
        inbound = st.slider("Delay on the aircraft's previous flight (minutes)", 0, 180, 0, step=5,
                            help="Aircraft fly several flights a day, so a late arrival often means a late departure. "
                                 "Leave at 0 if unknown.")
        submitted = st.form_submit_button("Check delay risk", type="primary")

    if not submitted:
        st.caption("Fill in the form and select **Check delay risk**.")
        return
    if origin == dest:
        st.warning("Departure and arrival airports must be different. Change one of them and try again.")
        return

    flight = build_single_flight(airline, origin, dest, hour, travel_date, weather, inbound)
    prob, minutes = predict(pre, bundle, flight)
    p, mins = float(prob[0]), max(0.0, float(minutes[0]))
    tier, color = risk_tier(p)

    st.markdown(
        f"""<div class="pass">
  <div class="pass-main">
    <div class="pass-kicker">{airline}</div>
    <div class="pass-route">{origin} → {dest}</div>
    <div class="pass-cities">{AIRPORTS[origin]['city']} to {AIRPORTS[dest]['city']}, {travel_date:%a %d %b %Y}, departing {hour_label(hour)}</div>
  </div>
  <div class="pass-stub">
    <div class="pass-kicker">Chance of a 15+ minute delay</div>
    <div class="pass-risk">{p:.0%}</div>
    <div class="pass-tier" style="color:{color}">{tier}</div>
  </div>
</div>""", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Expected delay", f"{mins:.0f} min")
    m2.metric("Distance", f"{flight['distance_km'].iloc[0]:,.0f} km")
    peak_flag = is_peak_period(travel_date.month, travel_date.day)
    m3.metric("Travel period", "Festive / holiday" if peak_flag else "Regular")

    st.subheader("What if you changed something?")
    a, b = st.columns(2)

    sweep = pd.concat([build_single_flight(airline, origin, dest, h, travel_date, weather, inbound)
                       for h in range(24)], ignore_index=True)
    sp, _ = predict(pre, bundle, sweep)
    df_h = pd.DataFrame({"hour": [hour_label(h) for h in range(24)], "risk": sp * 100})
    fig = px.line(df_h, x="hour", y="risk", markers=True, title="Delay risk by departure hour (%)",
                  labels={"hour": "Departure", "risk": "Risk (%)"})
    fig.update_traces(line_color=INK)
    fig.add_trace(go.Scatter(x=[hour_label(hour)], y=[p * 100], mode="markers", name="Your flight",
                             marker=dict(size=14, color=AMBER, line=dict(width=2, color=INK))))
    fig.update_layout(showlegend=False)
    a.plotly_chart(style(fig))
    best_h = int(np.argmin(sp))
    a.caption(f"Lowest risk for this route and day: {hour_label(best_h)} ({sp[best_h]:.0%}).")

    comp = pd.concat([build_single_flight(al, origin, dest, hour, travel_date, weather, inbound)
                      for al in AIRLINES], ignore_index=True)
    cp, _ = predict(pre, bundle, comp)
    df_a = pd.DataFrame({"airline": AIRLINES, "risk": cp * 100}).sort_values("risk")
    fig = px.bar(df_a, x="risk", y="airline", orientation="h", color="risk", color_continuous_scale=RISK_SCALE,
                 title="Same flight, different airline (%)", labels={"risk": "Risk (%)", "airline": ""})
    b.plotly_chart(style(fig))

    if inbound >= 30:
        st.info("A late inbound aircraft is the strongest delay signal in the model. "
                "If your flight number is known, check the live status of the arriving aircraft.")
    st.caption("Estimates come from a model trained on synthetic demo data. They illustrate the method "
               "and are not a guarantee about any real flight.")


def page_model():
    st.header("Model performance")
    m = get_json("model_metrics.json")
    cl, rg = m["classifier"], m["regressor"]
    st.write(f"Two gradient-boosting models were trained on {m['n_train']:,} flights and tested on "
             f"{m['n_test']:,} flights they had never seen. A flight is *delayed* when it leaves "
             f"{m['delay_threshold_min']}+ minutes late.")

    st.subheader("Will it be delayed? (classifier)")
    c = st.columns(4)
    c[0].metric("Accuracy", f"{cl['accuracy']:.1%}", f"{(cl['accuracy'] - cl['baseline_accuracy']) * 100:+.1f} pts vs always saying on time")
    c[1].metric("ROC-AUC", f"{cl['roc_auc']:.2f}", help="1.0 is perfect ranking, 0.5 is guessing.")
    c[2].metric("Precision", f"{cl['precision']:.1%}", help="When it warns of a delay, how often it is right.")
    c[3].metric("Recall", f"{cl['recall']:.1%}", help="Share of real delays the model catches at a 50% cut-off.")

    a, b = st.columns(2)
    cm = np.array(cl["confusion_matrix"])
    fig = px.imshow(cm, text_auto=True, x=["Predicted on time", "Predicted delayed"],
                    y=["Actually on time", "Actually delayed"], color_continuous_scale=[[0, MIST], [1, INK]],
                    title="Confusion matrix (test flights)")
    a.plotly_chart(style(fig))

    fi = get_csv("feature_importance.csv")
    fi = fi[fi["importance"] > 0].sort_values("importance")
    fi["label"] = fi["feature"].str.replace("_", " ").str.replace("min", "(min)").str.capitalize()
    fig = px.bar(fi, x="importance", y="label", orientation="h", title="What drives the prediction",
                 labels={"importance": "Drop in ROC-AUC when shuffled", "label": ""})
    fig.update_traces(marker_color=AMBER)
    b.plotly_chart(style(fig))

    st.subheader("How late? (regressor)")
    c = st.columns(3)
    c[0].metric("Mean absolute error", f"{rg['mae_min']:.1f} min",
                f"{rg['mae_min'] - rg['baseline_mae_min']:+.1f} vs guessing the median", delta_color="inverse")
    c[1].metric("RMSE", f"{rg['rmse_min']:.1f} min")
    c[2].metric("R²", f"{rg['r2']:.2f}")
    st.caption("Delays depend on many things a dataset cannot capture (crew, air traffic control, technical faults), "
               "so the model ranks risk well but cannot predict the exact minutes. Treat the minutes as a guide.")


def page_explorer():
    st.header("Data explorer")
    require_file(SAMPLE_PATH)
    df = _read_csv(str(SAMPLE_PATH))
    st.caption(f"A random sample of {len(df):,} flights from the full dataset.")
    a, b, c = st.columns(3)
    airlines = a.multiselect("Airline", sorted(df["airline"].unique()))
    origins = b.multiselect("From", sorted(df["origin"].unique()))
    wx = c.multiselect("Weather", WEATHER)
    view = df
    if airlines:
        view = view[view["airline"].isin(airlines)]
    if origins:
        view = view[view["origin"].isin(origins)]
    if wx:
        view = view[view["weather"].isin(wx)]
    if view.empty:
        st.warning("No flights match these filters. Remove a filter to see data again.")
        return
    st.write(f"{len(view):,} flights shown, {view['is_delayed'].mean():.1%} delayed, "
             f"average delay {view['departure_delay_min'].mean():.1f} min.")
    st.dataframe(view, hide_index=True)
    st.download_button("Download these rows (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="flypredict_sample.csv", mime="text/csv")


def page_about():
    st.header("About FlyPredict")
    st.markdown(
        """
**What it does.** FlyPredict explores departure delays and estimates, for a flight you describe, the
chance of a 15+ minute delay and the likely delay in minutes.

**Data.** The bundled dataset is *synthetic*: 60,000 generated flights across 14 Indian airports and five
fictional airlines, built with realistic patterns (evening congestion, winter fog in the north, monsoon rain on
the coasts, delays carried over from earlier flights). It is meant for learning and demonstration. To use real
flights, replace `data/flights.csv` with a file in the same format and re-run the scripts in `scripts/`.

**How it works.**
1. Raw columns are turned into model features (for example, the hour becomes a circular sin/cos pair).
2. A preprocessing pipeline one-hot encodes categories and scales numbers.
3. A gradient-boosting classifier gives the delay probability; a gradient-boosting regressor gives minutes.
4. The dashboard reads small precomputed summaries, so it loads quickly on Streamlit Community Cloud.

**Built with** Python, pandas, scikit-learn, Plotly and Streamlit.
"""
    )


{
    "Overview": page_overview,
    "Delay analytics": page_analytics,
    "Predict a flight": page_predict,
    "Model performance": page_model,
    "Data explorer": page_explorer,
    "About": page_about,
}[page]()
