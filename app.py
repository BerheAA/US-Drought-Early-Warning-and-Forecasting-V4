
import datetime as dt
from typing import Literal

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="U.S. Drought Early Warning Dashboard",
    layout="wide",
)

st.title("U.S. Drought Early Warning & Forecasting")
st.caption(
    "Prototype Streamlit app using state-level USDM, CHIRPS-SPI, and soil moisture. "
    "Set USE_FAKE_DATA = False when your real CSVs are ready in ./data."
)

USE_FAKE_DATA = True  # change to False when real data are available

US_STATES = [
    ("Alabama", "AL"), ("Alaska", "AK"), ("Arizona", "AZ"), ("Arkansas", "AR"),
    ("California", "CA"), ("Colorado", "CO"), ("Connecticut", "CT"), ("Delaware", "DE"),
    ("Florida", "FL"), ("Georgia", "GA"), ("Hawaii", "HI"), ("Idaho", "ID"),
    ("Illinois", "IL"), ("Indiana", "IN"), ("Iowa", "IA"), ("Kansas", "KS"),
    ("Kentucky", "KY"), ("Louisiana", "LA"), ("Maine", "ME"), ("Maryland", "MD"),
    ("Massachusetts", "MA"), ("Michigan", "MI"), ("Minnesota", "MN"), ("Mississippi", "MS"),
    ("Missouri", "MO"), ("Montana", "MT"), ("Nebraska", "NE"), ("Nevada", "NV"),
    ("New Hampshire", "NH"), ("New Jersey", "NJ"), ("New Mexico", "NM"), ("New York", "NY"),
    ("North Carolina", "NC"), ("North Dakota", "ND"), ("Ohio", "OH"), ("Oklahoma", "OK"),
    ("Oregon", "OR"), ("Pennsylvania", "PA"), ("Rhode Island", "RI"), ("South Carolina", "SC"),
    ("South Dakota", "SD"), ("Tennessee", "TN"), ("Texas", "TX"), ("Utah", "UT"),
    ("Vermont", "VT"), ("Virginia", "VA"), ("Washington", "WA"), ("West Virginia", "WV"),
    ("Wisconsin", "WI"), ("Wyoming", "WY"),
]
STATE_DF = pd.DataFrame(US_STATES, columns=["state", "abbr"])

USDM_CSV = "data/usdm_by_state_weekly.csv"
SPI_SOIL_CSV = "data/spi_soil_by_state_weekly.csv"


def _load_usdm_csv() -> pd.DataFrame:
    return pd.read_csv(USDM_CSV, parse_dates=["date"])


def _load_spi_soil_csv() -> pd.DataFrame:
    return pd.read_csv(SPI_SOIL_CSV, parse_dates=["date"])


def load_usdm_for_date(date: dt.date) -> pd.DataFrame:
    if not USE_FAKE_DATA:
        all_usdm = _load_usdm_csv()
        all_usdm["date_only"] = all_usdm["date"].dt.date
        dates = sorted(all_usdm["date_only"].unique())
        if not dates:
            raise ValueError("USDM CSV has no dates.")
        closest = min(dates, key=lambda d: abs(d - date))
        df = all_usdm[all_usdm["date_only"] == closest].drop(columns=["date_only"])
        df = STATE_DF.merge(df, on=["state", "abbr"], how="left")
        return df

    rng = np.random.default_rng(42)
    n = len(STATE_DF)
    usdm_mean = rng.uniform(0.0, 2.5, size=n)
    usdm_max = np.clip(usdm_mean + rng.uniform(0.0, 1.5, size=n), 0, 4)
    pct_D4 = rng.uniform(0, 10, size=n)
    pct_D3 = rng.uniform(0, 15, size=n) + pct_D4
    pct_D2 = rng.uniform(0, 20, size=n) + pct_D3
    pct_D1 = rng.uniform(0, 25, size=n) + pct_D2
    pct_D0 = np.clip(pct_D1 + rng.uniform(0, 30, size=n), 0, 100)

    data = STATE_DF.copy()
    data["date"] = pd.to_datetime(date)
    data["usdm_mean"] = usdm_mean
    data["usdm_max"] = usdm_max.round(1)
    data["pct_D4"] = pct_D4.clip(0, 100)
    data["pct_D3_plus"] = pct_D3.clip(0, 100)
    data["pct_D2_plus"] = pct_D2.clip(0, 100)
    data["pct_D1_plus"] = pct_D1.clip(0, 100)
    data["pct_D0_plus"] = pct_D0.clip(0, 100)
    return data


def load_spi_and_soil_moisture_for_date(date: dt.date) -> pd.DataFrame:
    if not USE_FAKE_DATA:
        all_spi = _load_spi_soil_csv()
        all_spi["date_only"] = all_spi["date"].dt.date
        dates = sorted(all_spi["date_only"].unique())
        if not dates:
            raise ValueError("SPI/soil CSV has no dates.")
        closest = min(dates, key=lambda d: abs(d - date))
        df = all_spi[all_spi["date_only"] == closest].drop(columns=["date_only"])
        df = STATE_DF.merge(df, on=["state", "abbr"], how="left")
        return df

    rng = np.random.default_rng(7)
    n = len(STATE_DF)
    spi30 = rng.normal(loc=-0.3, scale=1.0, size=n)
    spi90 = rng.normal(loc=-0.2, scale=1.0, size=n)
    soil_pct = rng.uniform(0, 100, size=n)

    data = STATE_DF.copy()
    data["date"] = pd.to_datetime(date)
    data["spi30"] = spi30
    data["spi90"] = spi90
    data["soil_pct"] = soil_pct
    return data


def compute_cdi(df_usdm: pd.DataFrame, df_spi: pd.DataFrame) -> pd.DataFrame:
    df = df_usdm.merge(df_spi, on=["state", "abbr", "date"], how="inner", validate="one_to_one")
    usdm_scaled = (df["usdm_max"].fillna(0) / 4.0) * 100.0

    def scale_spi_negative(series: pd.Series) -> pd.Series:
        s = series.fillna(0).clip(-3, 3)
        return (-(s) + 3) / 6 * 100.0

    spi30_scaled = scale_spi_negative(df["spi30"])
    spi90_scaled = scale_spi_negative(df["spi90"])
    soil_scaled = 100.0 - df["soil_pct"].fillna(50).clip(0, 100)

    w_usdm, w_spi30, w_spi90, w_soil = 0.40, 0.25, 0.20, 0.15
    cdi = (
        w_usdm * usdm_scaled
        + w_spi30 * spi30_scaled
        + w_spi90 * spi90_scaled
        + w_soil * soil_scaled
    )
    df["cdi"] = cdi.clip(0, 100)
    return df


def compute_cdi_series(usdm_max, spi30, spi90, soil_pct):
    def scale_spi_negative(s):
        s = s.clip(-3, 3)
        return (-(s) + 3) / 6 * 100.0

    usdm_scaled = (usdm_max / 4.0) * 100.0
    spi30_scaled = scale_spi_negative(spi30)
    spi90_scaled = scale_spi_negative(spi90)
    soil_scaled = (100.0 - soil_pct.clip(0, 100))

    w_usdm, w_spi30, w_spi90, w_soil = 0.40, 0.25, 0.20, 0.15
    cdi = (
        w_usdm * usdm_scaled
        + w_spi30 * spi30_scaled
        + w_spi90 * spi90_scaled
        + w_soil * soil_scaled
    )
    return cdi.clip(0, 100)


def load_state_timeseries(state_abbr: str, n_weeks: int = 52) -> pd.DataFrame:
    if not USE_FAKE_DATA:
        usdm_all = _load_usdm_csv()
        spi_all = _load_spi_soil_csv()
        df = usdm_all.merge(spi_all, on=["date", "state", "abbr"], how="inner")
        df = df[df["abbr"] == state_abbr].copy().sort_values("date")
        df["cdi"] = compute_cdi_series(df["usdm_max"], df["spi30"], df["spi90"], df["soil_pct"])
        if n_weeks > 0:
            df = df.tail(n_weeks)
        return df

    end_date = dt.date.today()
    dates = [end_date - dt.timedelta(weeks=i) for i in range(n_weeks)][::-1]
    rng = np.random.default_rng(abs(hash(state_abbr)) % (2**32 - 1))

    usdm_mean = np.clip(np.cumsum(rng.normal(0, 0.05, size=n_weeks)) + 1.5, 0, 4)
    usdm_max = np.clip(usdm_mean + rng.uniform(0, 1.0, size=n_weeks), 0, 4)
    spi30 = np.cumsum(rng.normal(0, 0.1, size=n_weeks)) - 0.5
    spi90 = np.cumsum(rng.normal(0, 0.05, size=n_weeks)) - 0.3
    soil_pct = np.clip(50 + np.cumsum(rng.normal(0, 1.5, size=n_weeks)), 0, 100)
    pct_D1_plus = np.clip(usdm_mean * 20 + rng.uniform(-10, 10, size=n_weeks), 0, 100)
    pct_D2_plus = np.clip(pct_D1_plus - rng.uniform(5, 20, size=n_weeks), 0, 100)
    pct_D3_plus = np.clip(pct_D2_plus - rng.uniform(5, 20, size=n_weeks), 0, 100)
    pct_D4 = np.clip(pct_D3_plus - rng.uniform(5, 15, size=n_weeks), 0, 100)
    pct_D0_plus = np.clip(pct_D1_plus + rng.uniform(0, 15, size=n_weeks), 0, 100)

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "state": [dict(US_STATES)[state_abbr]] * n_weeks,
            "abbr": [state_abbr] * n_weeks,
            "usdm_mean": usdm_mean,
            "usdm_max": usdm_max,
            "pct_D0_plus": pct_D0_plus,
            "pct_D1_plus": pct_D1_plus,
            "pct_D2_plus": pct_D2_plus,
            "pct_D3_plus": pct_D3_plus,
            "pct_D4": pct_D4,
            "spi30": spi30,
            "spi90": spi90,
            "soil_pct": soil_pct,
        }
    )
    df["cdi"] = compute_cdi_series(df["usdm_max"], df["spi30"], df["spi90"], df["soil_pct"])
    return df


def plot_national_choropleth(df: pd.DataFrame, value_col: str, title: str):
    fig = px.choropleth(
        df,
        locations="abbr",
        locationmode="USA-states",
        color=value_col,
        scope="usa",
        hover_name="state",
        color_continuous_scale="YlOrRd",
    )
    fig.update_layout(
        title=title,
        geo=dict(showlakes=True, lakecolor="rgb(255, 255, 255)"),
        margin=dict(l=0, r=0, t=60, b=0),
        height=720,
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_state_timeseries(df_state: pd.DataFrame, state_name: str):
    st.subheader(f"{state_name} – Time Series View")

    st.markdown("**Composite Drought Index (CDI)**")
    fig_cdi = px.line(df_state, x="date", y="cdi",
                      labels={"cdi": "CDI (0–100)", "date": "Date"})
    fig_cdi.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig_cdi, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**USDM Severity (mean vs. max)**")
        fig_usdm = px.line(
            df_state,
            x="date",
            y=["usdm_mean", "usdm_max"],
            labels={"value": "USDM category (0–4)", "date": "Date", "variable": ""},
        )
        fig_usdm.update_layout(height=280, legend=dict(orientation="h"))
        st.plotly_chart(fig_usdm, use_container_width=True)

        st.markdown("**SPI-30 and SPI-90**")
        fig_spi = px.line(
            df_state,
            x="date",
            y=["spi30", "spi90"],
            labels={"value": "SPI", "date": "Date", "variable": ""},
        )
        fig_spi.update_layout(height=280, legend=dict(orientation="h"))
        st.plotly_chart(fig_spi, use_container_width=True)

    with col2:
        st.markdown("**Area in Drought Categories (% of state)**")
        fig_pct = px.area(
            df_state,
            x="date",
            y=["pct_D1_plus", "pct_D2_plus", "pct_D3_plus", "pct_D4"],
            labels={"value": "% of state", "date": "Date", "variable": ""},
        )
        fig_pct.update_layout(height=280, legend=dict(orientation="h"))
        st.plotly_chart(fig_pct, use_container_width=True)

        st.markdown("**Soil Moisture Percentile**")
        fig_soil = px.line(
            df_state,
            x="date",
            y="soil_pct",
            labels={"soil_pct": "Soil moisture percentile (0–100)", "date": "Date"},
        )
        fig_soil.update_layout(height=280)
        st.plotly_chart(fig_soil, use_container_width=True)


st.sidebar.header("Controls")

view_mode: Literal["National overview", "State detail"] = st.sidebar.radio(
    "View mode", ["National overview", "State detail"]
)

analysis_date: dt.date = st.sidebar.date_input(
    "Analysis date (USDM week)",
    value=dt.date.today(),
)

metric = st.sidebar.selectbox(
    "Map metric (national view)",
    [
        "Composite Drought Index (CDI)",
        "% area in D1+",
        "% area in D3+",
        "USDM mean severity",
        "Soil dryness index (100 - soil pct)",
        "SPI-30 drought index",
    ],
)

if view_mode == "State detail":
    state_abbr = st.sidebar.selectbox(
        "Select a state",
        options=[abbr for _, abbr in US_STATES],
        index=[abbr for _, abbr in US_STATES].index("KS"),
    )
    n_weeks_hist = st.sidebar.slider(
        "History length (weeks)",
        min_value=12,
        max_value=260,
        value=52,
        step=4,
    )

st.markdown("---")

if view_mode == "National overview":
    st.subheader("National Drought Overview")

    df_usdm = load_usdm_for_date(analysis_date)
    df_spi = load_spi_and_soil_moisture_for_date(analysis_date)
    df = compute_cdi(df_usdm, df_spi)

    st.markdown("##### Snapshot (synthetic if USE_FAKE_DATA=True)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        median_cdi = df["cdi"].median()
        st.metric("Median CDI", f"{median_cdi:.1f}")
    with c2:
        mean_usdm_max = df["usdm_max"].mean()
        st.metric("Mean USDM max", f"{mean_usdm_max:.2f}")
    with c3:
        mean_soil = df["soil_pct"].mean()
        st.metric("Mean soil moisture percentile", f"{mean_soil:.1f}")
    with c4:
        n_severe = (df["cdi"] > 70).sum()
        st.metric("States with CDI > 70", f"{n_severe} / {len(df)}")

    if metric == "Composite Drought Index (CDI)":
        value_col = "cdi"
        title = "Composite Drought Index (0–100; higher = more severe drought)"
    elif metric == "% area in D1+":
        value_col = "pct_D1_plus"
        title = "% of state area in D1+ drought (USDM)"
    elif metric == "% area in D3+":
        value_col = "pct_D3_plus"
        title = "% of state area in D3+ drought (USDM)"
    elif metric == "USDM mean severity":
        value_col = "usdm_mean"
        title = "Mean USDM drought category (0–4)"
    elif metric == "Soil dryness index (100 - soil pct)":
        df["soil_dryness"] = 100.0 - df["soil_pct"]
        value_col = "soil_dryness"
        title = "Soil dryness index (100 - soil moisture percentile)"
    elif metric == "SPI-30 drought index":
        spi_only_index = compute_cdi_series(
            usdm_max=pd.Series(np.zeros(len(df))),
            spi30=df["spi30"],
            spi90=pd.Series(np.zeros(len(df))),
            soil_pct=pd.Series(np.full(len(df), 50.0)),
        )
        df["spi30_dry_index"] = spi_only_index
        value_col = "spi30_dry_index"
        title = "SPI-30-based short-term drought index (higher = drier)"
    else:
        value_col = "cdi"
        title = "Composite Drought Index (CDI)"

    plot_national_choropleth(df, value_col=value_col, title=title)

    with st.expander("Show state-level table"):
        st.dataframe(df.sort_values("cdi", ascending=False))

else:
    state_name = dict(US_STATES)[state_abbr]
    st.subheader(f"State Detail: {state_name} ({state_abbr})")

    df_usdm = load_usdm_for_date(analysis_date)
    df_spi = load_spi_and_soil_moisture_for_date(analysis_date)
    df_today = compute_cdi(df_usdm, df_spi)
    row = df_today[df_today["abbr"] == state_abbr].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("CDI (today)", f"{row['cdi']:.1f}")
    with c2:
        st.metric("USDM max", f"{row['usdm_max']:.1f}")
    with c3:
        st.metric("% area in D1+", f"{row['pct_D1_plus']:.1f} %")
    with c4:
        st.metric("Soil moisture pct.", f"{row['soil_pct']:.1f} %")

    st.markdown(
        """
        **CDI interpretation (prototype):**  
        - 0–20: little or no drought  
        - 20–50: mild–moderate dryness  
        - 50–70: significant drought stress  
        - >70: severe/widespread drought conditions  
        """
    )

    df_hist = load_state_timeseries(state_abbr, n_weeks=n_weeks_hist)
    plot_state_timeseries(df_hist, state_name=state_name)

    with st.expander("Show historical table"):
        st.dataframe(df_hist.set_index("date"))
