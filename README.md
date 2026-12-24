# AI-Based Student Engagement and Malpractice Detection

A computer vision app that estimates classroom focus and flags possible exam malpractice from a webcam.

## Live demo

**[Open the live app](https://exam-malpractice-detection.streamlit.app)**. It may take a minute to wake up if nobody has used it recently.

The web version (`web_app/`) lets anyone try sample data, upload a short video or take a photo. It uses the same model and rules, but needs no webcam window or login. An alert there needs a steady risk for about 2 seconds, which removes one-frame false alarms.

## What it does

- **Classroom mode:** scores each student's focus from head position, eye closure, mouth activity and movement, then creates charts and an Excel report
- **Exam mode:** combines an XGBoost model with rules (looking down or sideways for long, movement, a visible phone) into a risk score, and shows alerts with seat position
- **Dashboard:** Streamlit app with login, live alerts and report download

In classroom mode, a student is only scored when a blue ID card is visible below the face.

## Tech stack

Python, OpenCV, MediaPipe Face Mesh, YOLOv8, XGBoost, scikit-learn, Pandas, Matplotlib, Streamlit

## Run the web version

```bash
pip install -r web_app/requirements.txt
streamlit run web_app/streamlit_app.py
```

To host it on Streamlit Community Cloud, set the main file path to `web_app/streamlit_app.py` and Python to 3.12.

## Run the full app with a live webcam

Needs **Python 3.10 to 3.12** and a webcam. Run it on your own computer, because it opens camera windows.

```bash
pip install -r requirements.txt
```

Set a login, then start the app. In Windows Command Prompt:

```bat
set APP_USERNAME=admin
set APP_PASSWORD=choose-a-password
streamlit run app.py
```

On Mac or Linux, use `export` instead of `set`. The YOLOv8 model downloads automatically on first run.

## Dataset

Recorded videos were turned into numbers with MediaPipe Face Mesh. The repository holds only those numbers, never the videos. Labels: `0` Normal, `1` Suspicious, `2` Cheating.

| Folder | Rows | Contents |
|---|---|---|
| `AI_Class/ml/dataset/frame_level/` | 68,690 | One row per detected face: pitch, yaw, roll, movement, mouth activity, phone detected |
| `AI_Class/ml/dataset/temporal_dataset_*.csv` | 13,529 | Adds how long each behaviour lasted and how much movement varied |

To add your own recording (with consent):

```bash
python -m AI_Class.data_collection.extract_features VIDEO.mp4 LABEL
```

## Results

**Version 1, Random Forest on single frames: 66.3% accuracy.** One frame cannot show how long a student has been looking away, so version 2 added time-based features.

**Version 2, XGBoost with time-based features.** The two versions use different recordings, so their scores are not directly comparable.

Version 2 labels each face as Normal, Suspicious or Cheating from 10 features, such as head angles, movement, and how long a student looks down or sideways.

| Test method | Accuracy | Cheating samples caught |
|---|---|---|
| Random split, original data (includes repeated recordings) | 97.28% | 53 of 95 |
| Random split, repeated recordings removed | 96.97% | 57 of 95 |
| Last 20% of each recording, duplicate rows removed | 90.21% | 1 of 95 |

**The last row is the fairest test.** Neighbouring video frames look almost the same, so a random split puts near-copies in both training and test data. The time-based result shows that the model separates normal and suspicious behaviour well, but does not yet detect cheating reliably. All cheating samples come from one recording.

Both training scripts overwrite their saved model.

```bash
python AI_Class/ml/train_random_forest.py    # version 1
python AI_Class/ml/train.py                  # version 2, random split
python -m AI_Class.ml.evaluate_by_time       # version 2, stricter test
```

## Project structure

```
web_app/                                 Web version for hosting online
app.py                                   Dashboard for a live webcam
StudentEngagementAI/backend/             Classroom focus scoring, session log and charts
AI_Class/app/live_exam_camera.py         Exam monitoring window
AI_Class/core/                           Head pose, movement and time-based features
AI_Class/data_collection/                Turns labelled videos into training data
AI_Class/ml/                             Dataset, training, evaluation and saved model
```

## Limitations and responsible use

- Trained on a small set of recordings; it needs more people, rooms and cheating examples
- The live exam monitor passes raw head tilt on every frame, while training used the change from a starting position on every 5th frame. The web version matches training; the live monitor still needs this fix
- Alerts are prompts for a human to check, never proof of cheating
- Get consent before recording anyone. No videos or face images are included in this repository
- Exam alerts save face snapshots in `alerts/`, which is excluded from Git

## Team

ECE project (semester 6) at SRM Institute of Science and Technology by a team of three. My work covered behavioural analysis, including gaze tracking and head movement detection.

## Credits

Object detection uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.
