import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Hyderabad Quick-Commerce Dynamic Pricing Engine",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Quick-Commerce Dynamic Pricing Dashboard")


def build_reason_column(data: pd.DataFrame) -> pd.Series:
    reasons = []
    now_ref = (
        pd.to_datetime(data["timestamp"]).max()
        if "timestamp" in data.columns
        else pd.Timestamp.now()
    )

    for _, row in data.iterrows():
        parts = []

        if "hours_to_expiry" in data.columns and pd.notnull(row.get("hours_to_expiry")):
            hrs_left = float(row["hours_to_expiry"])
            if hrs_left <= 24:
                parts.append(f"Expiring soon ({max(hrs_left, 0):.1f}h left) -> wider markdown floor")
        elif "expiry_date" in data.columns and pd.notnull(row.get("expiry_date")):
            hrs_left = (pd.to_datetime(row["expiry_date"]) - now_ref).total_seconds() / 3600
            if hrs_left <= 24:
                parts.append(f"Expiring soon ({max(hrs_left, 0):.1f}h left) -> wider markdown floor")

        pct = float(row.get("price_change_pct", 0.0) or 0.0)
        ped = row.get("price_elasticity", np.nan)

        if pct > 1.0:
            if pd.notnull(ped) and float(ped) > -1.0:
                parts.append(f"Inelastic demand (PED={float(ped):.2f}) supports +{pct:.1f}% markup")
            else:
                parts.append(f"Profit-maximizing surge (+{pct:.1f}%) under demand/load")
        elif pct < -1.0:
            if pd.notnull(ped) and float(ped) <= -1.0:
                parts.append(f"Elastic demand (PED={float(ped):.2f}) responds to {pct:.1f}% price cut")
            else:
                parts.append(f"Volume/margin trade-off discount ({pct:.1f}%)")
        else:
            parts.append("Base price already maximizes expected profit within bounds")

        if "is_peak_hour" in data.columns and row.get("is_peak_hour") in [1, True, "1", "True"]:
            parts.append("Peak hour")
        if "weather_condition" in data.columns and pd.notnull(row.get("weather_condition")):
            parts.append(f"Weather: {row['weather_condition']}")
        if "local_event" in data.columns and pd.notnull(row.get("local_event")):
            ev = str(row["local_event"]).strip()
            if ev.lower() not in ["none", "no_event", "nan", ""]:
                parts.append(f"Event: {ev}")

        reasons.append(" | ".join(parts))

    return pd.Series(reasons, index=data.index)


@st.cache_data
def load_and_prepare(filepath: str = "full_catalog_optimized_pricing.csv") -> pd.DataFrame:
    data = pd.read_csv(filepath)

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")

    if "product_name" not in data.columns:
        if "product_id" in data.columns:
            data["product_name"] = data["product_id"].astype(str)
        else:
            data["product_name"] = "All Products"
    else:
        data["product_name"] = data["product_name"].fillna("Unknown Product").astype(str)

    base_demand = (
        data["hourly_demand"]
        if "hourly_demand" in data.columns
        else data["predicted_demand_at_opt_price"]
    )
    data["baseline_demand"] = np.clip(pd.to_numeric(base_demand, errors="coerce").fillna(0.0), 0.0, None)
    data["predicted_demand_at_opt_price"] = np.clip(
        pd.to_numeric(data["predicted_demand_at_opt_price"], errors="coerce").fillna(0.0),
        0.0,
        None,
    )
    data["demand_change_units"] = data["predicted_demand_at_opt_price"] - data["baseline_demand"]

    data["base_price"] = pd.to_numeric(data["base_price"], errors="coerce").fillna(0.0)
    data["optimal_price"] = pd.to_numeric(data["optimal_price"], errors="coerce").fillna(data["base_price"])
    data["expected_profit"] = pd.to_numeric(data["expected_profit"], errors="coerce").fillna(0.0)

    if "unit_cost" in data.columns:
        unit_cost = pd.to_numeric(data["unit_cost"], errors="coerce").fillna(0.0)
        data["baseline_profit"] = (data["base_price"] - unit_cost) * data["baseline_demand"]
    else:
        data["baseline_profit"] = data["base_price"] * data["baseline_demand"]

    data["profit_uplift"] = data["expected_profit"] - data["baseline_profit"]
    data["price_change_pct"] = np.where(
        data["base_price"] > 0,
        ((data["optimal_price"] - data["base_price"]) / data["base_price"]) * 100.0,
        0.0,
    )

    data["recommendation_type"] = np.select(
        [
            data["price_change_pct"] > 1.0,
            data["price_change_pct"] < -1.0,
        ],
        ["Surge / Markup (+)", "Markdown / Promo (-)"],
        default="Hold (~Base Price)",
    )
    data["recommendation_type"] = data["recommendation_type"].astype(str)

    if "hours_to_expiry" in data.columns:
        data["is_near_expiry"] = pd.to_numeric(data["hours_to_expiry"], errors="coerce") <= 24.0
    elif "near_expiry_flag" in data.columns:
        data["is_near_expiry"] = pd.to_numeric(data["near_expiry_flag"], errors="coerce") == 1
    else:
        data["is_near_expiry"] = False

    data["recommendation_reason"] = build_reason_column(data)
    return data


try:
    df = load_and_prepare()
except FileNotFoundError:
    st.error("Missing 'full_catalog_optimized_pricing.csv' in the repository root.")
    st.stop()

st.sidebar.header("🎛️ Catalog & Context Filters")
filtered = df.copy()

if "category" in filtered.columns:
    cats = sorted(filtered["category"].dropna().astype(str).unique().tolist())
    sel_cats = st.sidebar.multiselect("Product Category", options=cats, default=cats, key="filter_category")
    filtered = filtered[filtered["category"].astype(str).isin(sel_cats)]

if "product_name" in filtered.columns:
    prods = ["All Products"] + sorted(
        filtered["product_name"].dropna().astype(str).unique().tolist()
    )
    sel_prod = st.sidebar.selectbox("Product Name", options=prods, index=0, key="filter_product_name")
    if sel_prod != "All Products":
        filtered = filtered[filtered["product_name"].astype(str) == sel_prod]

rec_options = sorted(df["recommendation_type"].dropna().astype(str).unique().tolist())
sel_recs = st.sidebar.multiselect(
    "Recommendation Type",
    options=rec_options,
    default=rec_options,
    key="filter_rec_type",
)
filtered = filtered[filtered["recommendation_type"].astype(str).isin(sel_recs)]

if "weather_condition" in filtered.columns:
    weathers = sorted(filtered["weather_condition"].dropna().astype(str).unique().tolist())
    sel_weather = st.sidebar.multiselect(
        "Weather Condition",
        options=weathers,
        default=weathers,
        key="filter_weather",
    )
    filtered = filtered[filtered["weather_condition"].astype(str).isin(sel_weather)]

if filtered.empty:
    st.warning("No records match the current filter selection. Adjust filters in the sidebar.")
    st.stop()

base_profit = filtered["baseline_profit"].sum()
opt_profit = filtered["expected_profit"].sum()
uplift = opt_profit - base_profit
uplift_pct = (uplift / abs(base_profit) * 100.0) if base_profit != 0 else 0.0

base_demand_total = filtered["baseline_demand"].sum()
opt_demand_total = filtered["predicted_demand_at_opt_price"].sum()
demand_delta_pct = (
    ((opt_demand_total - base_demand_total) / abs(base_demand_total)) * 100.0
    if base_demand_total != 0
    else 0.0
)

r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
r1_c1.metric("Baseline Profit", f"₹{base_profit:,.2f}")
r1_c2.metric(
    "Expected Optimal Profit",
    f"₹{opt_profit:,.2f}",
    delta=f"₹{uplift:,.2f} ({uplift_pct:+.2f}%)",
)
r1_c3.metric("Net Profit Uplift", f"₹{uplift:,.2f}", delta=f"{uplift_pct:+.2f}% vs. Baseline")
r1_c4.metric(
    "Forecasted Optimal Demand",
    f"{opt_demand_total:,.1f} units",
    delta=f"{demand_delta_pct:+.2f}% vs. Baseline",
)

avg_price_pct = filtered["price_change_pct"].mean()
surge_share = (filtered["recommendation_type"] == "Surge / Markup (+)").mean() * 100.0
promo_share = (filtered["recommendation_type"] == "Markdown / Promo (-)").mean() * 100.0
near_expiry_share = filtered["is_near_expiry"].mean() * 100.0

r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
r2_c1.metric("Avg. Price Adjustment", f"{avg_price_pct:+.2f}%")
if "price_elasticity" in filtered.columns:
    mean_ped = pd.to_numeric(filtered["price_elasticity"], errors="coerce").mean()
    r2_c2.metric("Mean Price Elasticity (PED)", f"{mean_ped:.2f}")
else:
    r2_c2.metric("Evaluated SKU-Hours", f"{len(filtered):,}")
r2_c3.metric("Surge vs. Markdown Mix", f"{surge_share:.1f}% Surge / {promo_share:.1f}% Promo")
r2_c4.metric("Near-Expiry SKU Share (≤24h)", f"{near_expiry_share:.1f}%")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Demand & Profit Trajectory")
    if "timestamp" in filtered.columns and filtered["timestamp"].notna().any():
        traj_df = filtered.dropna(subset=["timestamp"]).copy()
        traj_df["hour_bucket"] = traj_df["timestamp"].dt.floor("h")
        ts = (
            traj_df.groupby("hour_bucket", as_index=False)[
                ["predicted_demand_at_opt_price", "expected_profit"]
            ]
            .sum()
            .sort_values("hour_bucket")
        )
        fig_fc = px.line(
            ts,
            x="hour_bucket",
            y=["predicted_demand_at_opt_price", "expected_profit"],
            labels={"value": "Value", "hour_bucket": "Hour", "variable": "Metric"},
        )
        st.plotly_chart(fig_fc, use_container_width=True)
    else:
        cat_summary = (
            filtered.groupby("category", as_index=False)[
                ["baseline_profit", "expected_profit"]
            ]
            .sum()
        )
        fig_cat = px.bar(
            cat_summary,
            x="category",
            y=["baseline_profit", "expected_profit"],
            barmode="group",
            labels={"value": "Profit (₹)", "category": "Category", "variable": "Scenario"},
        )
        st.plotly_chart(fig_cat, use_container_width=True)

with right:
    st.subheader("Price Recommendations Breakdown")
    rec_counts = filtered["recommendation_type"].value_counts().reset_index()
    rec_counts.columns = ["recommendation_type", "records"]
    fig_rec = px.bar(
        rec_counts,
        x="recommendation_type",
        y="records",
        color="recommendation_type",
        labels={"recommendation_type": "Recommendation Type", "records": "SKU-Hours"},
    )
    st.plotly_chart(fig_rec, use_container_width=True)

st.subheader("Multi-Metric Pricing & Forecast Multiline Chart")

multiline_df = filtered.copy()
if "timestamp" in multiline_df.columns and multiline_df["timestamp"].notna().any():
    multiline_df = multiline_df.dropna(subset=["timestamp"]).copy()
    multiline_df["hour_bucket"] = multiline_df["timestamp"].dt.floor("h")
    x_col = "hour_bucket"
    x_label = "Hour"
else:
    multiline_df["record_index"] = np.arange(len(multiline_df))
    x_col = "record_index"
    x_label = "Record Index"

agg_map = {
    "Base Price (₹)": ("base_price", "mean"),
    "Optimal Price (₹)": ("optimal_price", "mean"),
    "Forecast Demand (Units)": ("predicted_demand_at_opt_price", "sum"),
    "Expected Profit (₹)": ("expected_profit", "sum"),
}

grouped_multi = (
    multiline_df.groupby(x_col, as_index=False)
    .agg(**agg_map)
    .sort_values(x_col)
)

available_series = list(agg_map.keys())
selected_series = st.multiselect(
    "Select Metrics for Multiline Chart",
    options=available_series,
    default=["Base Price (₹)", "Optimal Price (₹)", "Expected Profit (₹)"],
    key="multiline_metrics",
)

if selected_series:
    fig_multi = px.line(
        grouped_multi,
        x=x_col,
        y=selected_series,
        markers=True,
        labels={x_col: x_label, "value": "Metric Value", "variable": "Series"},
    )
    fig_multi.update_layout(hovermode="x unified")
    st.plotly_chart(fig_multi, use_container_width=True)
else:
    st.info("Select at least one metric above to render the multiline chart.")

export_cols = [
    c
    for c in [
        "timestamp",
        "product_name",
        "product_id",
        "category",
        "base_price",
        "optimal_price",
        "price_change_pct",
        "recommendation_type",
        "predicted_demand_at_opt_price",
        "expected_profit",
        "price_elasticity",
        "recommendation_reason",
    ]
    if c in filtered.columns
]

st.download_button(
    label="⬇️ Download Filtered Pricing CSV",
    data=filtered[export_cols].to_csv(index=False).encode("utf-8"),
    file_name="step5_filtered_pricing_decisions.csv",
    mime="text/csv",
)
