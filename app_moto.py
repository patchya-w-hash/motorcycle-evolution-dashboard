from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="Motorcycle Evolution & Market Dynamics Dashboard",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ERA_ORDER = [
    "Classic (<1990)",
    "Golden 90s (1990-2009)",
    "Modern FI (2010-2019)",
    "EV Era (2020+)",
]

ENGINE_COLORS = {
    "2-Stroke": "#E76F51",
    "4-Stroke (Carb)": "#F4A261",
    "4-Stroke (FI)": "#2A9D8F",
    "Electric (EV)": "#264653",
}

DATA_PATH = Path(__file__).parent / "motorcycle_evolution_clean.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["era_period"] = pd.Categorical(df["era_period"], categories=ERA_ORDER, ordered=True)
    return df


@st.cache_data
def train_era_classifier(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Train a RandomForestClassifier to predict era_period and return accuracy + feature importance."""
    numeric_features = [
        "displacement_cc",
        "fuel_efficiency_km_l",
        "annual_sales_units",
        "safety_score",
    ]
    segment_dummies = pd.get_dummies(df["segment"], prefix="segment", dtype=float)
    X = pd.concat([df[numeric_features], segment_dummies], axis=1)
    y = df["era_period"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    raw_importances = pd.Series(clf.feature_importances_, index=X.columns)
    segment_cols = [col for col in X.columns if col.startswith("segment_")]

    importance_df = pd.DataFrame(
        [
            {"Feature": "Safety Score", "Importance": float(raw_importances["safety_score"])},
            {
                "Feature": "Fuel Efficiency (km/L)",
                "Importance": float(raw_importances["fuel_efficiency_km_l"]),
            },
            {
                "Feature": "Displacement (cc)",
                "Importance": float(raw_importances["displacement_cc"]),
            },
            {
                "Feature": "Annual Sales (Units)",
                "Importance": float(raw_importances["annual_sales_units"]),
            },
            {
                "Feature": "Segment (Category)",
                "Importance": float(raw_importances[segment_cols].sum()),
            },
        ]
    ).sort_values("Importance", ascending=True)

    return accuracy, importance_df


def build_era_combo_chart(df: pd.DataFrame) -> go.Figure:
    """Build combo bar (sales) + line (fuel efficiency & safety score) chart across eras."""
    era_summary = (
        df.groupby("era_period", observed=True)
        .agg(
            total_sales=("annual_sales_units", "sum"),
            avg_efficiency=("fuel_efficiency_km_l", "mean"),
            avg_safety=("safety_score", "mean"),
            model_count=("model_id", "count"),
        )
        .reset_index()
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=era_summary["era_period"].astype(str),
            y=era_summary["total_sales"],
            name="Total Annual Sales (Units)",
            marker_color="#3B82F6",
            opacity=0.85,
            customdata=era_summary["model_count"],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Total Sales: %{y:,.0f} units<br>"
                "Models: %{customdata}<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=era_summary["era_period"].astype(str),
            y=era_summary["avg_efficiency"],
            name="Avg Fuel Efficiency (km/L)",
            mode="lines+markers",
            line=dict(color="#10B981", width=3),
            marker=dict(size=9),
            hovertemplate="<b>%{x}</b><br>Avg Efficiency: %{y:.1f} km/L<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=era_summary["era_period"].astype(str),
            y=era_summary["avg_safety"],
            name="Avg Safety Score",
            mode="lines+markers",
            line=dict(color="#F59E0B", width=3, dash="dot"),
            marker=dict(size=8, symbol="diamond"),
            hovertemplate="<b>%{x}</b><br>Avg Safety Score: %{y:.1f} / 100<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="แนวโน้มยอดขาย ประสิทธิภาพเชื้อเพลิง และความปลอดภัยรายยุค (Era Trend)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=80, b=40, l=20, r=20),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Era Period")
    fig.update_yaxes(title_text="Total Annual Sales (Units)", secondary_y=False)
    fig.update_yaxes(title_text="Avg Efficiency (km/L) / Safety Score", secondary_y=True)
    return fig


def build_engine_donut_chart(df: pd.DataFrame) -> go.Figure:
    """Build donut chart showing model proportion by engine_type."""
    engine_counts = (
        df.groupby("engine_type", as_index=False)
        .agg(models=("model_id", "count"), sales=("annual_sales_units", "sum"))
    )

    fig = px.pie(
        engine_counts,
        names="engine_type",
        values="models",
        hole=0.52,
        color="engine_type",
        color_discrete_map=ENGINE_COLORS,
        title="สัดส่วนประเภทเครื่องยนต์ (Engine Type Share)",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Models: %{value} (%{percent})<extra></extra>"
        ),
    )
    fig.update_layout(
        margin=dict(t=60, b=20, l=20, r=20),
        annotations=[
            dict(
                text=f"{len(df):,}<br>Models",
                x=0.5,
                y=0.5,
                font_size=16,
                showarrow=False,
            )
        ],
    )
    return fig


def build_segment_sales_chart(df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart of total annual sales by segment."""
    seg_sales = (
        df.groupby("segment", as_index=False)
        .agg(
            total_sales=("annual_sales_units", "sum"),
            avg_sales=("annual_sales_units", "mean"),
            models=("model_id", "count"),
        )
        .sort_values("total_sales", ascending=True)
    )

    fig = px.bar(
        seg_sales,
        x="total_sales",
        y="segment",
        orientation="h",
        text="total_sales",
        color="total_sales",
        color_continuous_scale="Tealgrn",
        title="ยอดขายรวมรายกลุ่มตลาด (Annual Sales by Segment)",
        custom_data=["avg_sales", "models"],
    )
    fig.update_traces(
        texttemplate="%{x:,.0f}",
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Total Sales: %{x:,.0f} units<br>"
            "Avg Sales/Model: %{customdata[0]:,.0f} units<br>"
            "Models: %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Total Annual Sales (Units)",
        yaxis_title="Segment",
        xaxis=dict(range=[0, max(seg_sales["total_sales"].max() * 1.18, 1)]),
        margin=dict(t=60, b=40, l=20, r=60),
    )
    return fig


def build_feature_importance_chart(accuracy: float, importance_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart for Random Forest feature importance with accuracy."""
    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        text="Importance",
        color="Importance",
        color_continuous_scale="Blues",
        title=f"Feature Importance (Random Forest Accuracy: {accuracy:.1%})",
    )
    fig.update_traces(
        texttemplate="%{x:.3f}",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Relative Importance Score",
        yaxis_title="Feature",
        xaxis=dict(range=[0, max(importance_df["Importance"].max() * 1.2, 0.1)]),
        margin=dict(t=60, b=40, l=20, r=40),
    )
    return fig


def main() -> None:
    df = load_data(DATA_PATH)
    rf_accuracy, importance_df = train_era_classifier(df)

    # Header
    st.title("Motorcycle Evolution & Market Dynamics Dashboard")
    st.caption("จัดทำโดย นายปรัชญา วงษ์ภา (056860405042-3)")

    # Sidebar Filters
    st.sidebar.header("ตัวกรองข้อมูล (Filters)")
    selected_eras = st.sidebar.multiselect(
        "ยุคสมัย (Era Period)",
        options=ERA_ORDER,
        default=ERA_ORDER,
    )
    all_segments = sorted(df["segment"].unique().tolist())
    selected_segments = st.sidebar.multiselect(
        "ประเภทรถ (Segment)",
        options=all_segments,
        default=all_segments,
    )

    st.sidebar.divider()
    st.sidebar.metric("Random Forest Accuracy", f"{rf_accuracy:.2%}")
    st.sidebar.caption("ประเมินด้วย RandomForestClassifier (80/20 stratified split จากข้อมูลทั้งหมด 600 รุ่น)")

    filtered_df = df[
        df["era_period"].isin(selected_eras) & df["segment"].isin(selected_segments)
    ].copy()

    if filtered_df.empty:
        st.warning("ไม่พบข้อมูลตามเงื่อนไขที่เลือก กรุณาเลือกอย่างน้อย 1 ยุคสมัย และ 1 ประเภทรถ")
        st.stop()

    # 4 KPI Cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    total_models = len(filtered_df)
    total_sales = int(filtered_df["annual_sales_units"].sum())
    avg_efficiency = float(filtered_df["fuel_efficiency_km_l"].mean())
    avg_safety = float(filtered_df["safety_score"].mean())

    with kpi1:
        st.metric(
            label="จำนวนรุ่นรถ (Total Models)",
            value=f"{total_models:,} รุ่น",
            delta=f"{total_models / len(df):.1%} of dataset",
            delta_color="off",
        )
    with kpi2:
        st.metric(
            label="ยอดขายรวมต่อปี (Annual Sales)",
            value=f"{total_sales:,} คัน",
            delta=f"เฉลี่ย {filtered_df['annual_sales_units'].mean():,.0f} คัน/รุ่น",
            delta_color="off",
        )
    with kpi3:
        eff_diff = avg_efficiency - float(df["fuel_efficiency_km_l"].mean())
        st.metric(
            label="อัตราประหยัดเฉลี่ย (Fuel Efficiency)",
            value=f"{avg_efficiency:.1f} km/L",
            delta=f"{eff_diff:+.1f} km/L vs overall",
        )
    with kpi4:
        safety_diff = avg_safety - float(df["safety_score"].mean())
        st.metric(
            label="คะแนนความปลอดภัยเฉลี่ย (Safety Score)",
            value=f"{avg_safety:.1f} / 100",
            delta=f"{safety_diff:+.1f} vs overall",
        )

    st.divider()

    # 4 Charts (2 x 2 grid)
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        with st.container(border=True):
            st.plotly_chart(build_era_combo_chart(filtered_df), width="stretch")

    with row1_col2:
        with st.container(border=True):
            st.plotly_chart(build_engine_donut_chart(filtered_df), width="stretch")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        with st.container(border=True):
            st.plotly_chart(build_segment_sales_chart(filtered_df), width="stretch")

    with row2_col2:
        with st.container(border=True):
            st.plotly_chart(
                build_feature_importance_chart(rf_accuracy, importance_df),
                width="stretch",
            )
            st.caption(
                f"โมเดล RandomForestClassifier (n_estimators=200) ทำนายยุคสมัย (era_period) "
                f"ได้ความแม่นยำ **{rf_accuracy:.2%}** บนชุดทดสอบ (120 รุ่น)"
            )

    # Data Explorer
    with st.expander("ดูตารางข้อมูลดิบ (Dataset Explorer)", expanded=False):
        st.dataframe(filtered_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
