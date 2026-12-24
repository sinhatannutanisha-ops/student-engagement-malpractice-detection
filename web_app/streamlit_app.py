"""Public demo of the exam malpractice detector. Visitor uploads are not stored."""
import os
import tempfile
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import detector as d

BLUE, RED = "#257de0", "#c0392b"
DATASET = d.ROOT / "AI_Class" / "ml" / "dataset"
MAX_SECONDS = 20

st.set_page_config(page_title="Exam Malpractice Detection", page_icon="🎓", layout="wide")


@st.cache_resource
def get_model():
    return d.load_model()


@st.cache_data
def sample_rows(label: int, count: int = 120) -> pd.DataFrame:
    """Take one continuous stretch of the project dataset for the chosen label."""
    for path in sorted(DATASET.glob("temporal_dataset_*.csv")):
        table = pd.read_csv(path)
        part = table[table["label"] == label]
        if len(part) >= count + 100:
            return part.iloc[100:100 + count].reset_index(drop=True)
    raise FileNotFoundError("Sample data not found.")


def line_chart(table, x, y, x_title, y_title, limit=None, color=None):
    base = alt.Chart(table).mark_line(strokeWidth=2).encode(
        x=alt.X(x, title=x_title), y=alt.Y(y, title=y_title, scale=alt.Scale(domain=[0, 100])),
        color=color or alt.value(BLUE), tooltip=list(table.columns))
    if limit is None:
        return base.properties(height=300)
    rule = alt.Chart(pd.DataFrame({"y": [limit]})).mark_rule(strokeDash=[5, 4], color=RED).encode(y="y")
    return (base + rule).properties(height=300)


def direction(face) -> str:
    if face["yaw"] > 20 or face["yaw"] < -20:
        return "Turned sideways"
    return "Facing roughly forward"


st.title("Exam Malpractice Detection")
st.write("Finds behaviour that an invigilator may want to check, such as looking away for long, "
         "sudden movement or a visible phone. It gives prompts for a person to review, never proof of cheating.")

sample_tab, video_tab, photo_tab, about_tab = st.tabs(
    ["Try a sample", "Analyse a video", "Check a photo", "How it works"])

with sample_tab:
    st.write("No video needed. These are measurements from our recordings, with no images of anyone.")
    choice = st.radio("Recording type", d.CLASSES, horizontal=True)
    rows = sample_rows(d.CLASSES.index(choice))
    chances = d.predict(get_model(), rows[d.FEATURES])
    guesses = pd.Series(chances.argmax(axis=1)).map(dict(enumerate(d.CLASSES)))
    a, b, c = st.columns(3)
    a.metric("Recorded as", choice)
    b.metric("Model's most common answer", guesses.mode()[0])
    c.metric("Samples where they agree", f"{(guesses == choice).mean():.0%}")
    chart = pd.DataFrame({"Sample": range(1, len(rows) + 1), "Probability": (chances[:, d.CLASSES.index(choice)] * 100).round(1)})
    st.altair_chart(line_chart(chart, "Sample", "Probability", "Sample number", f"Probability of '{choice}' (%)"), use_container_width=True)
    st.caption("The model was trained on data like this, so it does better here than on a new video.")

with video_tab:
    st.write(f"Upload a short clip of someone at a desk, facing the camera. The first {MAX_SECONDS} seconds are analysed.")
    agreed = st.checkbox("Everyone in this video has agreed to it being analysed.")
    upload = st.file_uploader("Video (MP4, MOV, AVI or WEBM, up to 50 MB)", ["mp4", "mov", "avi", "webm"], disabled=not agreed)
    if upload and agreed and st.button("Analyse video", type="primary"):
        handle, path = tempfile.mkstemp(suffix=Path(upload.name).suffix)
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(upload.getbuffer())
            bar = st.progress(0.0, "Analysing. This can take a minute or two...")
            table, shots = d.analyse_video(path, get_model(), MAX_SECONDS, lambda v: bar.progress(v, "Analysing..."))
            bar.empty()
            st.session_state.result = (upload.name, table, shots)
        except Exception as error:
            st.session_state.pop("result", None)
            st.error(f"This video could not be analysed: {error}")
        finally:
            os.remove(path)  # the uploaded video is deleted straight away

    if agreed and upload and st.session_state.get("result", ("",))[0] == upload.name:
        _, table, shots = st.session_state.result
        if table.empty:
            st.warning("No face was found. Use a brighter video with the face clearly visible.")
        else:
            peak = table["risk"].max()
            a, b, c = st.columns(3)
            a.metric("Students found", table["student"].nunique())
            b.metric("Highest risk", f"{peak:.0f}%")
            c.metric("Result", "Needs review" if peak >= d.ALERT_RISK else "Nothing flagged")
            view = table[["time", "student", "risk", "reasons"]].round(1)
            st.altair_chart(line_chart(view, "time", "risk", "Time (seconds)", "Risk (%)", d.ALERT_RISK,
                                       alt.Color("student", title="Student")), use_container_width=True)
            st.caption(f"The dashed line marks {d.ALERT_RISK}%, where the app asks for a review.")
            for number, (risk, when, picture) in shots.items():
                why = table[(table["student"] == f"Student {number}") & (table["risk"] >= d.ALERT_RISK)]["reasons"]
                causes = sorted({r for text in why for r in text.split(", ") if r != "None"})
                st.image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), width=560,
                         caption=f"Student {number} at {when:.0f} s. Reasons: {', '.join(causes) or 'steady pattern'}")
            st.download_button("Download results (CSV)", table.round(2).to_csv(index=False), "results.csv", "text/csv")

with photo_tab:
    st.write("Take a photo to see face and phone detection. One photo can't show behaviour over time, so there is no risk score.")
    if st.toggle("Turn on camera"):
        photo = st.camera_input("Take a photo of yourself")
        if photo:
            image = cv2.imdecode(np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            with st.spinner("Checking..."):
                picture, faces, phones = d.analyse_photo(image)
            st.image(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), width=560)
            st.write(f"**Faces:** {len(faces)}  |  **Phones:** {len(phones)}")
            for index, face in enumerate(faces, 1):
                st.write(f"Student {index}: {direction(face)}")

with about_tab:
    st.markdown("""
1. **Find people and phones** with YOLOv8.
2. **Read the face** with MediaPipe: head angles, movement and mouth opening.
3. **Track time:** how long the student looks down, looks sideways, moves or talks.
4. **Score it** with an XGBoost model and simple rules. An alert needs a steady risk for about 2 seconds.

**How accurate is it?**
""")
    st.dataframe(pd.DataFrame({
        "Test": ["Random split", "Last 20% of each recording (fairer)"],
        "Accuracy": ["97.28%", "90.21%"],
        "Cheating samples caught": ["53 of 95", "1 of 95"]}), hide_index=True, width="stretch")
    st.markdown("""
The fairer test shows the main weakness: all our cheating examples came from one recording, so the model does not
yet detect cheating reliably in new videos. It needs more recordings.

**Privacy:** the working copy of a video is deleted right after analysis. Photos and results are not stored, and are
cleared when you close the page.

This is a student project by a team of three at SRM Institute of Science and Technology.
""")
