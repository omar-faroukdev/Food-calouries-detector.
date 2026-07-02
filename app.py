import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
import torchvision.transforms as T
from PIL import Image
import json
import os
import pandas as pd
from datetime import datetime, date
from fpdf import FPDF

st.set_page_config(page_title="Food Calorie Estimator", page_icon="🍽️", layout="centered")

# ---------------------------------------------------------------------------
# جدول السعرات والماكروز (متوسطات تقريبية لكل حصة قياسية - USDA/عام)
# البروتين والكارب = 4 سعرة/جرام، الدهون = 9 سعرة/جرام
# ---------------------------------------------------------------------------
CALORIE_TABLE = {
    "pizza":        {"kcal": 285, "protein_g": 12, "carbs_g": 36, "fats_g": 10, "serving_label": "شريحة واحدة (~107 جم)"},
    "sushi":        {"kcal": 200, "protein_g": 8,  "carbs_g": 35, "fats_g": 3,  "serving_label": "6 قطع (~150 جم)"},
    "hamburger":    {"kcal": 295, "protein_g": 17, "carbs_g": 24, "fats_g": 14, "serving_label": "برجر واحد (~110 جم)"},
    "ice_cream":    {"kcal": 210, "protein_g": 4,  "carbs_g": 24, "fats_g": 11, "serving_label": "كوب واحد (~100 جم)"},
    "french_fries": {"kcal": 365, "protein_g": 4,  "carbs_g": 48, "fats_g": 17, "serving_label": "طبق متوسط (~117 جم)"},
    "fried_rice":   {"kcal": 330, "protein_g": 8,  "carbs_g": 45, "fats_g": 12, "serving_label": "طبق متوسط (~200 جم)"},
    "ramen":        {"kcal": 436, "protein_g": 18, "carbs_g": 60, "fats_g": 14, "serving_label": "طبق واحد (~400 جم)"},
    "steak":        {"kcal": 320, "protein_g": 32, "carbs_g": 0,  "fats_g": 22, "serving_label": "قطعة متوسطة (~150 جم)"},
    "caesar_salad": {"kcal": 180, "protein_g": 8,  "carbs_g": 8,  "fats_g": 14, "serving_label": "طبق متوسط (~150 جم)"},
    "pancakes":     {"kcal": 350, "protein_g": 8,  "carbs_g": 55, "fats_g": 10, "serving_label": "3 قطع (~150 جم)"},
}

MODEL_PATH = "food_classifier.pth"
CLASSES_PATH = "class_names.json"
DAILY_GOAL_DEFAULT = 2000


@st.cache_resource
def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)):
        return None, None
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, class_names


transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "log" not in st.session_state:
    st.session_state.log = []  # dicts: date, meal_type, food, kcal, protein_g, carbs_g, fats_g, time
if "daily_goal" not in st.session_state:
    st.session_state.daily_goal = DAILY_GOAL_DEFAULT
if "username" not in st.session_state:
    st.session_state.username = ""


def totals_for(day_str):
    items = [i for i in st.session_state.log if i["date"] == day_str]
    kcal = sum(i["kcal"] for i in items)
    protein = sum(i["protein_g"] for i in items)
    carbs = sum(i["carbs_g"] for i in items)
    fats = sum(i["fats_g"] for i in items)
    return items, kcal, protein, carbs, fats


def generate_pdf(log, username):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, f"Food Log Report - {username or 'Guest'}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 10)
    headers = ["Date", "Meal", "Food", "Kcal", "Protein", "Carbs", "Fats"]
    widths = [25, 22, 35, 22, 22, 22, 20]
    for h, w in zip(headers, widths):
        pdf.cell(w, 8, h, border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    for item in log:
        pdf.cell(widths[0], 8, str(item.get("date", "")), border=1)
        pdf.cell(widths[1], 8, item["meal_type"], border=1)
        pdf.cell(widths[2], 8, item["food"][:16], border=1)
        pdf.cell(widths[3], 8, f"{item['kcal']:.0f}", border=1)
        pdf.cell(widths[4], 8, f"{item['protein_g']:.0f}g", border=1)
        pdf.cell(widths[5], 8, f"{item['carbs_g']:.0f}g", border=1)
        pdf.cell(widths[6], 8, f"{item['fats_g']:.0f}g", border=1)
        pdf.ln()

    total_kcal = sum(i["kcal"] for i in log)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"Total logged: {total_kcal:.0f} kcal across {len(log)} meals", new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Header / Welcome banner
# ---------------------------------------------------------------------------
top_col1, top_col2 = st.columns([3, 1])
with top_col1:
    if not st.session_state.username:
        st.markdown("### 👋 أهلاً بيك")
    else:
        st.markdown(f"### 👋 أهلاً، {st.session_state.username}")
with top_col2:
    st.session_state.username = st.text_input("اسمك", value=st.session_state.username, placeholder="عمر", label_visibility="collapsed")

st.title("🍽️ Food Calorie Estimator")

model, class_names = load_model()
if model is None:
    st.error(
        "مش لاقي ملفات الموديل (food_classifier.pth و class_names.json). "
        "لازم تحطهم في نفس فولدر الملف ده (نزّلهم من نوت بوك التدريب على Colab)."
    )
    st.stop()

today_str = date.today().isoformat()

# ---------------------------------------------------------------------------
# Dashboard - اليوم
# ---------------------------------------------------------------------------
st.subheader("📊 ملخص اليوم")

st.session_state.daily_goal = st.number_input(
    "هدفك اليومي (سعرة)", min_value=500, max_value=6000,
    value=st.session_state.daily_goal, step=50,
)

today_items, kcal_today, protein_today, carbs_today, fats_today = totals_for(today_str)

st.markdown(f"### {kcal_today:.0f} / {st.session_state.daily_goal:.0f} kcal")
st.progress(min(kcal_today / st.session_state.daily_goal, 1.0))

m1, m2, m3 = st.columns(3)
m1.metric("بروتين", f"{protein_today:.0f} جم")
m2.metric("كاربس", f"{carbs_today:.0f} جم")
m3.metric("دهون", f"{fats_today:.0f} جم")

# ---- Bar chart: توزيع سعرات اليوم حسب الوجبة ------------------------------
if today_items:
    st.markdown("#### 🍴 توزيع سعرات اليوم حسب الوجبة")
    df_today = pd.DataFrame(today_items)
    meal_summary = df_today.groupby("meal_type")["kcal"].sum().reindex(
        ["Breakfast", "Lunch", "Dinner", "Snacks"]
    ).fillna(0)
    st.bar_chart(meal_summary)

# ---- Weekly history (داخل نفس الجلسة) --------------------------------------
if st.session_state.log:
    st.markdown("#### 📅 السعرات عبر الأيام (الجلسة الحالية)")
    df_all = pd.DataFrame(st.session_state.log)
    daily_summary = df_all.groupby("date")["kcal"].sum().sort_index()
    st.bar_chart(daily_summary)
    st.caption("ملحوظة: البيانات دي محفوظة في الجلسة الحالية بس (مفيش قاعدة بيانات دائمة).")

# ---- سجل اليوم + PDF export ------------------------------------------------
if st.session_state.log:
    with st.expander(f"سجل كل الوجبات ({len(st.session_state.log)})"):
        for i, item in enumerate(st.session_state.log):
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{item['date']} — {item['meal_type']}** — {item['food']} — {item['kcal']:.0f} kcal")
            if c2.button("حذف", key=f"del_{i}"):
                st.session_state.log.pop(i)
                st.rerun()

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ مسح السجل كله"):
            st.session_state.log = []
            st.rerun()
    with col_b:
        pdf_bytes = generate_pdf(st.session_state.log, st.session_state.username)
        st.download_button(
            "📄 تصدير PDF",
            data=pdf_bytes,
            file_name=f"food_log_{today_str}.pdf",
            mime="application/pdf",
        )

st.divider()

# ---------------------------------------------------------------------------
# تحليل صورة جديدة
# ---------------------------------------------------------------------------
st.subheader("📷 حلّل طبق جديد")

meal_col, date_col = st.columns(2)
with meal_col:
    meal_type = st.selectbox("نوع الوجبة", ["Breakfast", "Lunch", "Dinner", "Snacks"])
with date_col:
    log_date = st.date_input("التاريخ", value=date.today())

uploaded_file = st.file_uploader("اختار صورة (jpg / jpeg / png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("جاري التحليل..."):
        img_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)[0]
            top_prob, top_idx = torch.max(probs, dim=0)
            predicted_class = class_names[top_idx.item()]

    info = CALORIE_TABLE.get(predicted_class)

    st.markdown("### 🍽️ تفاصيل طبقك")
    card_col1, card_col2 = st.columns([1, 1])
    with card_col1:
        st.image(image, use_container_width=True)
    with card_col2:
        st.markdown(f"**النوع المتوقع:** {predicted_class}")
        st.caption(f"ثقة التصنيف: {top_prob.item() * 100:.1f}%")

        portion = st.slider(
            "حجم الحصة (نسبة للحصة القياسية)",
            min_value=0.25, max_value=3.0, value=1.0, step=0.25,
        )

        if info:
            est_kcal = info["kcal"] * portion
            est_protein = info["protein_g"] * portion
            est_carbs = info["carbs_g"] * portion
            est_fats = info["fats_g"] * portion

            st.markdown(f"## {est_kcal:.0f} kcal")
            st.write(f"**بروتين:** {est_protein:.0f} جم ({est_protein * 4:.0f} kcal)")
            st.write(f"**كاربس:** {est_carbs:.0f} جم ({est_carbs * 4:.0f} kcal)")
            st.write(f"**دهون:** {est_fats:.0f} جم ({est_fats * 9:.0f} kcal)")
            st.caption(f"مبني على حصة قياسية: {info['serving_label']}")

            if st.button("➕ إضافة لسجل اليوم"):
                st.session_state.log.append({
                    "date": log_date.isoformat(),
                    "meal_type": meal_type,
                    "food": predicted_class,
                    "kcal": est_kcal,
                    "protein_g": est_protein,
                    "carbs_g": est_carbs,
                    "fats_g": est_fats,
                    "time": datetime.now().strftime("%H:%M"),
                })
                st.success("تمت الإضافة ✅")
                st.rerun()
        else:
            st.warning("مفيش بيانات سعرات متاحة لهذا الصنف.")

    with st.expander("أعلى 3 احتمالات تصنيف"):
        top3 = torch.topk(probs, 3)
        for prob, idx in zip(top3.values, top3.indices):
            st.write(f"- {class_names[idx.item()]}: {prob.item() * 100:.1f}%")

st.divider()
st.caption(
    "⚠️ التقدير تقريبي، مبني على متوسطات غذائية عامة لحصة قياسية، ومش بديل عن استشارة تغذية متخصصة. "
    "كل البيانات محفوظة في الجلسة الحالية بس (مفيش تخزين دائم في النسخة دي) — صدّر PDF لو عايز تحتفظ بالسجل."
)
