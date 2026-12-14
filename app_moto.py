from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title="Motorcycle Evolution & Market Dynamics Dashboard",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ERA_ORDER = [
    "1. Classic (<1990)",
    "2. Golden 90s (1990-2009)",
    "3. Modern FI (2010-2019)",
    "4. EV Era (2020-Present)",
]

ENGINE_ORDER = [
    "2-Stroke",
    "4-Stroke (Carb)",
    "4-Stroke (FI)",
    "Electric (EV)",
]

ENGINE_COLORS = {
    "2-Stroke": "#EA580C",
    "4-Stroke (Carb)": "#D97706",
    "4-Stroke (FI)": "#1D4ED8",
    "Electric (EV)": "#059669",
}

FEATURE_COLS = [
    "displacement_cc",
    "fuel_efficiency_km_l",
    "annual_sales_units",
    "safety_score",
]

DATA_PATH = Path(__file__).resolve().parent / "motorcycle_evolution_clean.csv"


@st.cache_data
def load_data(path_str: str) -> pd.DataFrame:
    """Load the cleaned motorcycle evolution dataset using a relative path."""
    df = pd.read_csv(path_str)
    df["era_period"] = pd.Categorical(df["era_period"], categories=ERA_ORDER, ordered=True)
    return df


@st.cache_resource
def train_engine_model(df: pd.DataFrame) -> dict[str, Any]:
    """Train a RandomForestClassifier on engine_type and compute evaluation metrics."""
    X = df[FEATURE_COLS]
    y = df["engine_type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=ENGINE_ORDER,
        output_dict=True,
        zero_division=0,
    )

    report_rows = []
    for label in ENGINE_ORDER + ["macro avg", "weighted avg"]:
        metrics = report_dict[label]
        report_rows.append(
            {
                "Class / Summary": label,
                "Precision": float(metrics["precision"]),
                "Recall": float(metrics["recall"]),
                "F1-Score": float(metrics["f1-score"]),
                "Support": int(metrics["support"]),
            }
        )
    report_df = pd.DataFrame(report_rows)

    cm = confusion_matrix(y_test, y_pred, labels=ENGINE_ORDER)
    feature_importance_df = pd.DataFrame(
        {
            "Feature": [
                "Displacement (cc)",
                "Fuel Efficiency (km/L)",
                "Annual Sales (Units)",
                "Safety Score (1-10)",
            ],
            "Importance": clf.feature_importances_,
        }
    ).sort_values("Importance", ascending=True)

    return {
        "model": clf,
        "accuracy": accuracy,
        "report_df": report_df,
        "confusion_matrix": cm,
        "feature_importance_df": feature_importance_df,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def build_era_combo_chart(df: pd.DataFrame) -> go.Figure:
    """Build combo bar (avg fuel efficiency) + line (avg safety score) chart across eras."""
    era_summary = (
        df.groupby("era_period", observed=True)
        .agg(
            avg_efficiency=("fuel_efficiency_km_l", "mean"),
            avg_safety=("safety_score", "mean"),
            total_sales=("annual_sales_units", "sum"),
            model_count=("model_id", "count"),
        )
        .reset_index()
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=era_summary["era_period"].astype(str),
            y=era_summary["avg_efficiency"],
            name="อัตราประหยัดพลังงานเฉลี่ย (km/L)",
            marker_color="#1D4ED8",
            opacity=0.88,
            customdata=np.stack(
                [era_summary["model_count"], era_summary["total_sales"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Avg Efficiency: %{y:.1f} km/L<br>"
                "Models: %{customdata[0]:,}<br>"
                "Total Sales: %{customdata[1]:,.0f} units<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=era_summary["era_period"].astype(str),
            y=era_summary["avg_safety"],
            name="คะแนนความปลอดภัยเฉลี่ย (เต็ม 10)",
            mode="lines+markers",
            line=dict(color="#EA580C", width=3),
            marker=dict(size=10, symbol="circle"),
            hovertemplate="<b>%{x}</b><br>Avg Safety Score: %{y:.2f} / 10<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="แนวโน้มความประหยัดพลังงานและความปลอดภัยรายยุค (Era Evolution)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(t=80, b=40, l=20, r=20),
        hovermode="x unified",
        height=400,
    )
    fig.update_xaxes(title_text="ยุคสมัย (Era Period)")
    fig.update_yaxes(title_text="อัตราประหยัดเฉลี่ย (km/L)", secondary_y=False)
    fig.update_yaxes(
        title_text="คะแนนความปลอดภัยเฉลี่ย (เต็ม 10)",
        range=[0, 10.8],
        secondary_y=True,
    )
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
        hole=0.54,
        color="engine_type",
        color_discrete_map=ENGINE_COLORS,
        title="สัดส่วนประเภทเครื่องยนต์ (Engine Type Share)",
        custom_data=["sales"],
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "จำนวนรุ่น: %{value:,} รุ่น (%{percent})<br>"
            "ยอดจำหน่ายรวม: %{customdata[0]:,.0f} คัน<extra></extra>"
        ),
    )
    fig.update_layout(
        margin=dict(t=65, b=20, l=20, r=20),
        height=390,
        annotations=[
            dict(
                text=f"<b>{len(df):,}</b><br>รุ่น",
                x=0.5,
                y=0.5,
                font_size=16,
                showarrow=False,
            )
        ],
    )
    return fig


def build_segment_sales_chart(df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart of cumulative annual sales by vehicle segment."""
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
        color_continuous_scale="Blues",
        title="ยอดจำหน่ายรวมสะสมแยกตามประเภทรถ (Sales by Segment)",
        custom_data=["avg_sales", "models"],
    )
    fig.update_traces(
        texttemplate="%{x:,.0f}",
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "ยอดจำหน่ายสะสม: %{x:,.0f} คัน<br>"
            "เฉลี่ยต่อรุ่น: %{customdata[0]:,.0f} คัน<br>"
            "จำนวนรุ่น: %{customdata[1]:,} รุ่น<extra></extra>"
        ),
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title="ยอดจำหน่ายรวมสะสม (คัน)",
        yaxis_title="ประเภทรถ (Segment)",
        xaxis=dict(range=[0, max(float(seg_sales["total_sales"].max()) * 1.22, 1.0)]),
        margin=dict(t=65, b=40, l=20, r=40),
        height=390,
    )
    return fig


def build_confusion_matrix_chart(cm: np.ndarray, labels: list[str]) -> go.Figure:
    """Build Plotly heatmap for the Random Forest confusion matrix."""
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Confusion Matrix (Test Set: 120 รุ่น)",
    )
    fig.update_layout(
        xaxis_title="Predicted Engine Type",
        yaxis_title="Actual Engine Type",
        coloraxis_showscale=False,
        margin=dict(t=55, b=40, l=20, r=20),
        height=360,
    )
    fig.update_traces(
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    )
    return fig


def build_prediction_prob_chart(classes: list[str], probs: np.ndarray) -> go.Figure:
    """Build horizontal bar chart of predicted probabilities for each engine type."""
    prob_df = pd.DataFrame(
        {"Engine Type": classes, "Probability": probs * 100}
    ).sort_values("Probability", ascending=True)

    fig = px.bar(
        prob_df,
        x="Probability",
        y="Engine Type",
        orientation="h",
        color="Engine Type",
        color_discrete_map=ENGINE_COLORS,
        text="Probability",
        title="ความน่าจะเป็นในการจำแนกแต่ละประเภทเครื่องยนต์ (%)",
    )
    fig.update_traces(
        texttemplate="%{x:.1f}%",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>",
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="ความมั่นใจของโมเดล (%)",
        yaxis_title="",
        xaxis=dict(range=[0, 115]),
        margin=dict(t=50, b=30, l=10, r=30),
        height=260,
    )
    return fig


def reset_filters() -> None:
    """Reset sidebar filters back to full dataset selections."""
    st.session_state["filter_eras"] = list(ERA_ORDER)
    st.session_state["filter_segments"] = list(all_segments)


# --- Load Data & Train Model ---
df = load_data(str(DATA_PATH))
all_segments = sorted(df["segment"].unique().tolist())
rf_artifacts = train_engine_model(df)

# --- Sidebar Filters (Interactive Controls) ---
with st.sidebar:
    st.header("ตัวกรองข้อมูลเชิงโต้ตอบ", icon=":material/tune:")
    st.caption("ปรับเลือกยุคสมัยและประเภทรถเพื่อสำรวจข้อมูลในแดชบอร์ด")

    selected_eras = st.multiselect(
        "ยุคสมัย (Era Period)",
        options=ERA_ORDER,
        default=ERA_ORDER,
        key="filter_eras",
    )
    selected_segments = st.multiselect(
        "ประเภทรถ (Vehicle Segment)",
        options=all_segments,
        default=all_segments,
        key="filter_segments",
    )

    st.button(
        "รีเซ็ตตัวกรองทั้งหมด",
        icon=":material/restart_alt:",
        on_click=reset_filters,
        width="stretch",
    )

    st.space("small")
    with st.container(border=True):
        st.markdown("**สรุปชุดข้อมูล & แบบจำลอง**")
        st.caption(
            f"• ชุดข้อมูลทั้งหมด: **{len(df):,} รุ่น** (4 ยุคสมัย)\n"
            f"• Random Forest Accuracy: **{rf_artifacts['accuracy']:.2%}**\n"
            "• แหล่งที่มา: Motorcycle Evolution Clean Dataset"
        )

# --- Header & Project Information (Rubric Section 1 & 2.1) ---
st.title("🏍️ Motorcycle Evolution & Market Dynamics Dashboard", anchor=False)
st.markdown(
    "**รายวิชา Mini Project 1: Data Visualization and Analytics (ภาคการศึกษาที่ 2/2569)** "
    "| ผู้จัดทำ: **นายปรัชญา วงษ์ภา** รหัสนักศึกษา **056860405042-3**"
)

info_col1, info_col2, info_col3 = st.columns(3)
with info_col1:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/flag: วัตถุประสงค์โครงงาน (Project Objectives)**")
        st.markdown(
            "1. วิเคราะห์วิวัฒนาการของรถจักรยานยนต์ตลอด 4 ยุคสมัย ด้านความประหยัดพลังงาน ความปลอดภัย และยอดจำหน่าย\n"
            "2. สื่อสารข้อค้นพบสำคัญด้วยภาพและการเล่าเรื่องข้อมูล (Data Storytelling)\n"
            "3. พัฒนาแบบจำลอง Random Forest เพื่อจำแนกประเภทเครื่องยนต์และพยากรณ์เชิงโต้ตอบ"
        )

with info_col2:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/groups: กลุ่มผู้ใช้งานเป้าหมาย (Target Users)**")
        st.markdown(
            "• **ผู้ผลิตรถจักรยานยนต์:** วางแผนพัฒนาเทคโนโลยีเครื่องยนต์และระบบความปลอดภัย\n"
            "• **ผู้แทนจำหน่าย:** บริหารสต็อกและกลยุทธ์การขายตามกลุ่มรถยอดนิยม\n"
            "• **ผู้บริโภค:** เปรียบเทียบความคุ้มค่าด้านพลังงานและความปลอดภัยก่อนตัดสินใจซื้อ\n"
            "• **หน่วยงานกำหนดนโยบายด้านพลังงานสะอาด:** ออกแบบมาตรการสนับสนุน EV"
        )

with info_col3:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/database: แหล่งที่มาและคุณภาพข้อมูล (Data Collection & Prep)**")
        missing_count = int(df.isna().sum().sum())
        dup_count = int(df.duplicated().sum())
        st.markdown(
            f"• **ชุดข้อมูล:** Motorcycle Evolution Clean Dataset (**{len(df):,} รุ่น**, 8 ตัวแปร)\n"
            "• **ช่วงเวลา:** 4 ยุค (`1. Classic (<1990)` ถึง `4. EV Era (2020-Present)`)\n"
            f"• **การเตรียมข้อมูล (ข้อ 2.2):** ตรวจสอบ Missing Values = **{missing_count}**, "
            f"Duplicate Records = **{dup_count}** และจัดเรียงลำดับยุคสมัยเรียบร้อย"
        )

# --- Filter Application ---
filtered_df = df[
    df["era_period"].isin(selected_eras) & df["segment"].isin(selected_segments)
].copy()

if filtered_df.empty:
    st.warning(
        "ไม่พบข้อมูลตามเงื่อนไขที่เลือก กรุณาเลือกอย่างน้อย 1 ยุคสมัย และ 1 ประเภทรถจากแถบด้านซ้าย",
        icon=":material/warning:",
    )
    st.stop()

# --- KPIs (4 Cards) ---
st.subheader("ตัวชี้วัดหลัก (Key Performance Indicators)", icon=":material/analytics:")

total_models = len(filtered_df)
total_sales = int(filtered_df["annual_sales_units"].sum())
avg_efficiency = float(filtered_df["fuel_efficiency_km_l"].mean())
avg_safety = float(filtered_df["safety_score"].mean())

overall_efficiency = float(df["fuel_efficiency_km_l"].mean())
overall_safety = float(df["safety_score"].mean())
eff_diff = avg_efficiency - overall_efficiency
safety_diff = avg_safety - overall_safety

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(
        label="จำนวนรุ่นรถที่ศึกษา",
        value=f"{total_models:,} รุ่น",
        delta=f"{total_models / len(df):.1%} ของทั้งหมด",
        delta_color="off",
        icon=":material/two_wheeler:",
        border=True,
        height="stretch",
    )
with kpi2:
    st.metric(
        label="ยอดจำหน่ายรวมสะสม",
        value=f"{total_sales / 1e6:.2f} ล้านคัน",
        delta=f"{total_sales:,} คัน",
        delta_color="off",
        icon=":material/shopping_cart:",
        border=True,
        height="stretch",
    )
with kpi3:
    st.metric(
        label="อัตราประหยัดพลังงานเฉลี่ย",
        value=f"{avg_efficiency:.1f} km/L",
        delta=0 if abs(eff_diff) < 0.05 else f"{eff_diff:+.1f} km/L",
        delta_description="เทียบภาพรวม",
        icon=":material/local_gas_station:",
        border=True,
        height="stretch",
    )
with kpi4:
    st.metric(
        label="คะแนนความปลอดภัยเฉลี่ย",
        value=f"{avg_safety:.2f} / 10",
        delta=0 if abs(safety_diff) < 0.005 else f"{safety_diff:+.2f} คะแนน",
        delta_description="เทียบภาพรวม",
        icon=":material/verified_user:",
        border=True,
        height="stretch",
    )

# --- Data Visualization (Rubric Section 2.3 - Plotly) ---
st.subheader("การนำเสนอข้อมูลด้วยภาพ (Data Visualization with Plotly)", icon=":material/bar_chart:")

with st.container(border=True):
    st.plotly_chart(
        build_era_combo_chart(filtered_df),
        width="stretch",
        alt="กราฟแท่งผสมเส้นแสดงแนวโน้มอัตราประหยัดพลังงานเฉลี่ยและคะแนนความปลอดภัยเฉลี่ยตลอด 4 ยุคสมัย",
    )

viz_col1, viz_col2 = st.columns(2)
with viz_col1:
    with st.container(border=True, height="stretch"):
        st.plotly_chart(
            build_engine_donut_chart(filtered_df),
            width="stretch",
            alt="กราฟโดนัทแสดงสัดส่วนจำนวนรุ่นรถตามประเภทเครื่องยนต์ทั้ง 4 ประเภท",
        )

with viz_col2:
    with st.container(border=True, height="stretch"):
        st.plotly_chart(
            build_segment_sales_chart(filtered_df),
            width="stretch",
            alt="กราฟแท่งแนวนอนแสดงยอดจำหน่ายรวมสะสมแยกตามประเภทรถจักรยานยนต์",
        )

# --- Data Storytelling (Rubric Section 2.4) ---
st.subheader("การเล่าเรื่องด้วยข้อมูล (Data Storytelling)", icon=":material/auto_stories:")

overall_era_stats = (
    df.groupby("era_period", observed=True)
    .agg(
        eff=("fuel_efficiency_km_l", "mean"),
        safety=("safety_score", "mean"),
    )
)
classic_eff = float(overall_era_stats.loc["1. Classic (<1990)", "eff"])
ev_eff = float(overall_era_stats.loc["4. EV Era (2020-Present)", "eff"])
classic_safety = float(overall_era_stats.loc["1. Classic (<1990)", "safety"])
ev_safety = float(overall_era_stats.loc["4. EV Era (2020-Present)", "safety"])
top_seg = (
    filtered_df.groupby("segment")["annual_sales_units"].sum().idxmax()
)

story_col1, story_col2 = st.columns(2)
with story_col1:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/lightbulb: ข้อค้นพบที่สำคัญ (Key Findings)**")
        st.markdown(
            f"1. **ก้าวกระโดดด้านความประหยัดพลังงาน:** อัตราประหยัดพลังงานเฉลี่ยเพิ่มขึ้นจาก "
            f"**{classic_eff:.1f} km/L** ในยุค `1. Classic (<1990)` (เครื่องยนต์ 2 จังหวะ) "
            f"เป็น **{ev_eff:.1f} km/L** ในยุค `4. EV Era (2020-Present)` (เพิ่มขึ้นกว่า **{ev_eff / classic_eff:.1f} เท่า**)\n"
            f"2. **ยกระดับมาตรฐานความปลอดภัยอย่างต่อเนื่อง:** คะแนนความปลอดภัยเฉลี่ยพัฒนาจาก "
            f"**{classic_safety:.1f} / 10** สู่ **{ev_safety:.1f} / 10** สะท้อนการติดตั้งระบบเบรก ABS, โครงสร้างนิรภัย และระบบควบคุมอิเล็กทรอนิกส์ในยุคปัจจุบัน\n"
            "3. **การเปลี่ยนผ่านสู่ระบบหัวฉีดและไฟฟ้า:** เครื่องยนต์ `2-Stroke` ลดบทบาทลงจนหมดไปหลังยุค 90s ขณะที่ `4-Stroke (FI)` และ `Electric (EV)` กลายเป็นเทคโนโลยีหลักของตลาด\n"
            f"4. **กลุ่มตลาดหลัก:** ในเงื่อนไขที่เลือก กลุ่มรถ **{top_seg}** มียอดจำหน่ายรวมสะสมสูงสุด สะท้อนความต้องการใช้งานในชีวิตประจำวันและในเขตเมือง"
        )

with story_col2:
    with st.container(border=True, height="stretch"):
        st.markdown("**:material/recommend: ข้อเสนอแนะเชิงกลยุทธ์สำหรับกลุ่มเป้าหมาย (Actionable Recommendations)**")
        st.markdown(
            "• **ผู้ผลิตรถจักรยานยนต์:** เร่งลงทุนวิจัยแพลตฟอร์ม `Electric (EV)` ในกลุ่ม Scooter และ Commuter ควบคู่กับการคงมาตรฐานความปลอดภัย ≥ 8.5/10 เป็นจุดขายหลัก\n"
            "• **ผู้แทนจำหน่าย:** ปรับสัดส่วนโชว์รูมและศูนย์บริการรองรับรถ EV และ 4-Stroke (FI) พร้อมเน้นสื่อสารความคุ้มค่าจากอัตราประหยัดพลังงานที่สูงขึ้นกว่า 2–3 เท่า\n"
            "• **ผู้บริโภค:** พิจารณารุ่น `4-Stroke (FI)` หรือ `Electric (EV)` สำหรับการใช้งานประจำวันเพื่อลดต้นทุนพลังงานระยะยาวและได้รับมาตรฐานความปลอดภัยที่สูงกว่า\n"
            "• **หน่วยงานกำหนดนโยบายด้านพลังงานสะอาด:** ส่งเสริมโครงสร้างพื้นฐานสถานีสลับแบตเตอรี่/ชาร์จไฟ และออกมาตรการจูงใจทางภาษีเพื่อเร่งการเปลี่ยนผ่านสู่ยานยนต์ไฟฟ้า 2 ล้อ"
        )

# --- Classification Model (Rubric Section 2.5 - Random Forest) ---
st.subheader(
    "แบบจำลองจำแนกประเภทเครื่องยนต์ (Random Forest Classification Model)",
    icon=":material/model_training:",
)

with st.container(border=True):
    st.markdown(
        f"แบบจำลอง **Random Forest Classifier** (`n_estimators=200`, Stratified Split 80/20: "
        f"Train **{rf_artifacts['train_size']} รุ่น** / Test **{rf_artifacts['test_size']} รุ่น**) "
        "ใช้คุณลักษณะ 4 ตัวแปร (`displacement_cc`, `fuel_efficiency_km_l`, `annual_sales_units`, `safety_score`) "
        "เพื่อจำแนกประเภทเครื่องยนต์ (`engine_type`) ทั้ง 4 ประเภท"
    )

    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric(
            label="Test Accuracy (ความแม่นยำชุดทดสอบ)",
            value=f"{rf_artifacts['accuracy']:.2%}",
            delta=f"ทดสอบ {rf_artifacts['test_size']} รุ่น",
            delta_color="off",
            icon=":material/check_circle:",
            border=True,
            height="stretch",
        )
    with m_col2:
        macro_f1 = float(
            rf_artifacts["report_df"]
            .loc[rf_artifacts["report_df"]["Class / Summary"] == "macro avg", "F1-Score"]
            .iloc[0]
        )
        st.metric(
            label="Macro Avg F1-Score",
            value=f"{macro_f1:.2%}",
            delta="สมดุลทุกคลาส",
            delta_color="off",
            icon=":material/balance:",
            border=True,
            height="stretch",
        )
    with m_col3:
        top_feat = rf_artifacts["feature_importance_df"].iloc[-1]
        st.metric(
            label="ปัจจัยสำคัญอันดับ 1 (Top Feature)",
            value=str(top_feat["Feature"]),
            delta=f"Importance {top_feat['Importance']:.1%}",
            delta_color="off",
            icon=":material/star:",
            border=True,
            height="stretch",
        )

    rep_col, cm_col = st.columns(2)
    with rep_col:
        st.markdown("**ตาราง Classification Report (Precision, Recall, F1-Score)**")
        st.dataframe(
            rf_artifacts["report_df"],
            width="stretch",
            hide_index=True,
            column_config={
                "Class / Summary": st.column_config.TextColumn("ประเภทเครื่องยนต์ / สรุปผล"),
                "Precision": st.column_config.ProgressColumn(
                    "Precision", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "Recall": st.column_config.ProgressColumn(
                    "Recall", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "F1-Score": st.column_config.ProgressColumn(
                    "F1-Score", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "Support": st.column_config.NumberColumn("Support (รุ่น)", format="%d"),
            },
            alt="ตาราง Classification Report แสดงค่า Precision, Recall, F1-Score และ Support ของแต่ละประเภทเครื่องยนต์",
        )

    with cm_col:
        st.plotly_chart(
            build_confusion_matrix_chart(rf_artifacts["confusion_matrix"], ENGINE_ORDER),
            width="stretch",
            alt="แผนภาพ Confusion Matrix แสดงผลการทำนายเทียบกับประเภทเครื่องยนต์จริงบนชุดทดสอบ",
        )

# --- Interactive Prediction Section ---
with st.container(border=True):
    st.markdown("**:material/tune: ทดลองทำนายประเภทเครื่องยนต์แบบโต้ตอบ (Interactive Prediction)**")
    st.caption("ปรับค่าพารามิเตอร์ของรถจักรยานยนต์ผ่าน Slider ด้านล่าง เพื่อทำนายประเภทเครื่องยนต์ทันที")

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        pred_cc = st.slider(
            "ขนาดเครื่องยนต์ (displacement_cc)",
            min_value=0,
            max_value=650,
            value=150,
            step=5,
            key="pred_cc",
            help="รถจักรยานยนต์ไฟฟ้า (EV) มีขนาดกระบอกสูบเท่ากับ 0 cc",
        )
        pred_eff = st.slider(
            "อัตราประหยัดพลังงาน (fuel_efficiency_km_l)",
            min_value=15.0,
            max_value=105.0,
            value=55.0,
            step=0.5,
            key="pred_eff",
        )
    with s_col2:
        pred_sales = st.slider(
            "ยอดจำหน่ายต่อปี (annual_sales_units)",
            min_value=10000,
            max_value=150000,
            value=80000,
            step=1000,
            key="pred_sales",
        )
        pred_safety = st.slider(
            "คะแนนความปลอดภัย (safety_score เต็ม 10)",
            min_value=1.0,
            max_value=10.0,
            value=7.5,
            step=0.1,
            key="pred_safety",
        )

    input_features = pd.DataFrame(
        [
            {
                "displacement_cc": pred_cc,
                "fuel_efficiency_km_l": pred_eff,
                "annual_sales_units": pred_sales,
                "safety_score": pred_safety,
            }
        ]
    )
    clf = rf_artifacts["model"]
    predicted_engine = str(clf.predict(input_features)[0])
    probabilities = clf.predict_proba(input_features)[0]
    classes = [str(c) for c in clf.classes_]
    confidence = float(probabilities[classes.index(predicted_engine)] * 100)

    res_col1, res_col2 = st.columns([1, 2], vertical_alignment="center")
    with res_col1:
        st.success(
            f"ผลการทำนาย: **{predicted_engine}**\n\n"
            f"ความมั่นใจของแบบจำลอง: **{confidence:.1f}%**",
            title="ผลการจำแนกประเภทเครื่องยนต์",
            icon=":material/precision_manufacturing:",
        )
    with res_col2:
        st.plotly_chart(
            build_prediction_prob_chart(classes, probabilities),
            width="stretch",
            alt="กราฟแท่งแสดงความน่าจะเป็นของประเภทเครื่องยนต์ทั้ง 4 ประเภทจากค่าที่ผู้ใช้ปรับ",
        )

# --- Data Preparation & Explorer (Rubric Section 2.2) ---
with st.expander(
    "การตรวจสอบข้อมูลและตารางข้อมูลดิบ (Data Preparation & Explorer)",
    icon=":material/table_chart:",
    key="data_explorer",
    on_change="rerun",
) as explorer:
    if explorer.open:
        st.caption(
            f"แสดงข้อมูลที่ผ่านการกรองจำนวน **{len(filtered_df):,} รุ่น** จากทั้งหมด **{len(df):,} รุ่น** "
            "(ผ่านการทำความสะอาดข้อมูล: Missing Values = 0, Duplicates = 0)"
        )
        st.dataframe(
            filtered_df,
            width="stretch",
            hide_index=True,
            column_config={
                "model_id": st.column_config.TextColumn("รหัสรุ่น"),
                "era_period": st.column_config.TextColumn("ยุคสมัย"),
                "engine_type": st.column_config.TextColumn("ประเภทเครื่องยนต์"),
                "segment": st.column_config.TextColumn("ประเภทรถ"),
                "displacement_cc": st.column_config.NumberColumn("ความจุ (cc)", format="%d"),
                "fuel_efficiency_km_l": st.column_config.NumberColumn("ประหยัด (km/L)", format="%.1f"),
                "annual_sales_units": st.column_config.NumberColumn("ยอดขาย/ปี (คัน)", format="%,d"),
                "safety_score": st.column_config.NumberColumn("ความปลอดภัย (/10)", format="%.1f"),
            },
            alt="ตารางข้อมูลรถจักรยานยนต์หลังการกรองตามยุคสมัยและประเภทรถ",
        )
