"""
app.py - Streamlit demo: check a new student's predicted performance.
Run:  streamlit run app.py     (after running train_model.py once)
"""
import joblib
import pandas as pd
import streamlit as st

CREAM, SAGE_BG, WHITE = "#FAF8F1", "#E8EFE5", "#FFFFFF"
SOFT, SAGE, FOREST = "#B8C9B0", "#849B7B", "#344638"

st.set_page_config(page_title="Student Performance Predictor",
                   page_icon="🎓", layout="centered")

st.markdown(f"""
<style>
.stApp {{ background-color: {CREAM}; color: {FOREST}; }}
h1, h2, h3, h4, p, label, span, li {{ color: {FOREST}; }}
header[data-testid="stHeader"] {{ background: {CREAM}; }}

/* hero section */
.hero {{ background: {SAGE_BG}; border: 1px solid {SOFT};
        border-left: 8px solid {SAGE}; border-radius: 16px;
        padding: 24px 28px; margin-bottom: 20px; }}
.hero h1 {{ margin: 0 0 6px 0; font-size: 1.8rem; }}
.hero p {{ margin: 0; }}

/* form card */
[data-testid="stForm"] {{ background: {WHITE}; border: 1px solid {SOFT};
        border-radius: 16px; padding: 20px; }}

/* inputs */
div[data-baseweb="select"] > div, input {{
    background-color: {WHITE} !important; border-color: {SOFT} !important;
    color: {FOREST} !important; }}

/* primary button */
.stButton > button, [data-testid="stFormSubmitButton"] > button {{
    background-color: {FOREST}; color: {WHITE}; border: none;
    border-radius: 10px; padding: 0.6rem 1.4rem; font-weight: 600;
    width: 100%; }}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {{
    background-color: {SAGE}; color: {WHITE}; }}
/* the label sits inside p/span tags, which the global text color
   above turned green; force it white so it shows on the green button */
.stButton > button *, [data-testid="stFormSubmitButton"] > button *,
[data-testid="stFormSubmitButton"] button p {{
    color: {WHITE} !important; }}

/* result card */
.card {{ background: {WHITE}; border: 1px solid {SOFT}; border-radius: 16px;
        padding: 22px; margin-top: 18px; text-align: center; }}
.score {{ font-size: 3rem; font-weight: 700; color: {FOREST}; }}
.badge {{ display: inline-block; padding: 6px 16px; border-radius: 999px;
        background: {SAGE_BG}; border: 1px solid {SAGE}; font-weight: 600; }}
.tips {{ background: {SAGE_BG}; border-radius: 12px; padding: 14px 18px;
        margin-top: 14px; text-align: left; }}
.bar {{ background: {SAGE_BG}; border-radius: 999px; height: 12px;
        margin: 14px 0; overflow: hidden; border: 1px solid {SOFT}; }}
.bar > div {{ background: {SAGE}; height: 100%; }}
hr {{ border-color: {SOFT}; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load("student_model.joblib")


try:
    bundle = load()
except FileNotFoundError:
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

model, metrics = bundle["model"], bundle["metrics"]

st.markdown("""
<div class="hero">
  <h1>🎓 Student Performance Predictor</h1>
  <p>Enter a student's details to estimate their final marks and see
  whether they may need extra support.</p>
</div>
""", unsafe_allow_html=True)

with st.form("student_form"):
    c1, c2 = st.columns(2)
    study = c1.slider("Study hours per day", 0.0, 12.0, 4.0, 0.5)
    attendance = c2.slider("Attendance (%)", 0, 100, 80)
    previous = c1.number_input("Previous score (0-100)", 0.0, 100.0, 60.0)
    assignment = c2.number_input("Assignments score (0-100)", 0.0, 100.0, 65.0)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    parent = c2.selectbox("Parent education",
                          ["High School", "Bachelor", "Master"])
    submitted = st.form_submit_button("Predict performance")

if submitted:
    row = pd.DataFrame([{
        "Study Hours": study, "Attendance": attendance,
        "Previous Score": previous, "Assignments Score": assignment,
        "Gender": gender, "Parent Education": parent}])
    marks = float(max(0, min(100, model.predict(row)[0])))
    mae = metrics["MAE"]

    if marks < 50:
        level, msg = "⚠️ Needs Support", "Recommend extra support and mentoring."
    elif marks < 70:
        level, msg = "🙂 Average", "On track, but there is room to improve."
    else:
        level, msg = "🌟 Good", "Performing well. Keep it up!"

    tips = []
    if study < 3:
        tips.append("Increase daily study time (aim for 3+ hours).")
    if attendance < 75:
        tips.append("Improve attendance, ideally above 75%.")
    if assignment < 60:
        tips.append("Focus on completing assignments on time.")
    if not tips:
        tips.append("Maintain the current study habits.")
    tips_html = "".join(f"<li>{t}</li>" for t in tips)

    st.markdown(f"""
    <div class="card">
      <div>Predicted Final Marks</div>
      <div class="score">{marks:.1f}<span style="font-size:1.2rem"> / 100</span></div>
      <div class="bar"><div style="width:{marks}%"></div></div>
      <span class="badge">{level}</span>
      <p style="margin-top:10px">{msg}</p>
      <p style="font-size:0.85rem">Typical error: about ±{mae:.1f} marks
      (likely range {max(0, marks - mae):.0f}–{min(100, marks + mae):.0f})</p>
      <div class="tips"><b>Suggestions</b><ul>{tips_html}</ul></div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
with st.expander("Model performance on unseen data"):
    a, b, c = st.columns(3)
    a.metric("R² score", f"{metrics['R2']:.3f}")
    b.metric("MAE", f"{metrics['MAE']:.2f}")
    c.metric("MSE", f"{metrics['MSE']:.2f}")
    st.caption(f"5-fold cross-validated R²: {metrics['CV_R2']:.3f}")
