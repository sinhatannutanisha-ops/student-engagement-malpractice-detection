import streamlit as st
import cv2
import sys
import os
import pandas as pd
import time
import subprocess

# =========================
# FIX IMPORT PATH
# =========================
sys.path.append(os.path.abspath("."))

# =========================
# IMPORT
# =========================
from StudentEngagementAI.backend.main import run_camera_session

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="AI Monitoring System", layout="wide")

# =========================
# SESSION STATE
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "exam_running" not in st.session_state:
    st.session_state.exam_running = False

# =========================
# LOGIN PAGE
# =========================
if not st.session_state.logged_in:

    st.title("🔐 AI Monitoring System Login")

    username = st.text_input("Admin Username")
    password = st.text_input("Admin Password", type="password")
    subject = st.selectbox(
        "Select Subject",
        ["maths", "english", "data_science", "adc"]
    )

    if st.button("Login"):
        # Set APP_USERNAME and APP_PASSWORD before starting the app (see README).
        expected_user = os.environ.get("APP_USERNAME", "")
        expected_password = os.environ.get("APP_PASSWORD", "")
        if not expected_password:
            st.error("Set APP_USERNAME and APP_PASSWORD before starting the app.")
        elif username == expected_user and password == expected_password:
            st.session_state.logged_in = True
            st.session_state.subject = subject
            st.rerun()
        else:
            st.error("❌ Invalid Credentials")

# =========================
# MAIN DASHBOARD
# =========================
else:

    st.title("🎓 AI Classroom + Exam Monitoring System")
    st.success(f"Logged in | Subject: {st.session_state.subject}")

    mode = st.radio(
        "Choose Mode",
        ["📚 Classroom Mode", "🧪 Exam Mode"]
    )

    # =========================
    # CLASSROOM MODE
    # =========================
    if mode == "📚 Classroom Mode":

        st.subheader("📚 Classroom Monitoring")

        if st.button("▶ Start Classroom Session"):

            st.info("Press Esc in the camera window to stop")

            df, file_path = run_camera_session(
                camera_index=0,
                mode="class",
                subject=st.session_state.subject
            )

            if df is None or df.empty:
                st.warning("⚠ No data captured")
            else:
                st.dataframe(df)

                # ===== METRICS =====
                col1, col2, col3 = st.columns(3)

                students = int(df["Students Detected"].max())
                avg_focus = round(df["Class Focus %"].mean(), 1)
                avg_interaction = round(df["Class Interaction %"].mean(), 1)

                col1.metric("Students", students)
                col2.metric("Avg Focus", avg_focus)
                col3.metric("Avg Interaction", avg_interaction)

                st.subheader("📊 Classroom Dashboard")

                if file_path:
                    folder = os.path.dirname(file_path)

                    chart_files = [
                        "engagement_timeline.png",
                        "focus_pie.png",
                        "mobile_pie.png",
                        "focus_bar.png"
                    ]

                    found = False

                    for chart in chart_files:
                        chart_path = os.path.join(folder, chart)
                        if os.path.exists(chart_path):
                            found = True
                            st.image(chart_path)

                    if not found:
                        st.warning("⚠ Charts not found")

                st.success("✅ Session Completed")

                if file_path:
                    with open(file_path, "rb") as f:
                        st.download_button(
                            "📥 Download Report",
                            f,
                            file_name="classroom_report.xlsx"
                        )

    # =========================
    # EXAM MODE (UPDATED 🔥)
    # =========================
    elif mode == "🧪 Exam Mode":

        st.subheader("🧪 Exam Monitoring")

        col1, col2 = st.columns(2)

        # ▶ START BUTTON
        if col1.button("▶ Start Exam Monitoring"):

            st.session_state.exam_running = True

            # 🔥 CLEAR OLD ALERTS (FIX 1)
            log_file = "alerts/logs.csv"
            if os.path.exists(log_file):
                os.remove(log_file)

            subprocess.Popen([
                sys.executable,
                "AI_Class/app/live_exam_camera.py"
            ])

        # ⛔ STOP BUTTON
        if col2.button("⛔ Stop Dashboard Alerts"):
            st.session_state.exam_running = False

        st.markdown("---")
        st.subheader("🚨 Live Alerts (Dashboard)")

        alert_box = st.empty()

        log_file = "alerts/logs.csv"

        # 🔥 LIVE ALERT LOOP
        if st.session_state.exam_running:

            for _ in range(1000):

                if not st.session_state.exam_running:
                    break

                if os.path.exists(log_file):
                    try:
                        df = pd.read_csv(log_file)

                        if not df.empty:

                            # 🔥 REMOVE DUPLICATES (FIX 2)
                            latest = df.drop_duplicates(
                                subset=["Student ID"],
                                keep="last"
                            ).tail(5)

                            text = ""
                            for _, row in latest.iterrows():
                                text += f"""
🔴 Student {row['Student ID']} | {row['Seat']} | {row['Risk %']}% | Phone: {row['Phone']}  
"""

                            alert_box.error(text)

                    except:
                        pass

                time.sleep(2)
