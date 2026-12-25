# AI-Based Student Engagement and Malpractice Detection

A computer vision app that estimates classroom focus and flags possible exam malpractice from a webcam.

## Live demo

**[Open the live app](https://exam-malpractice-detection.streamlit.app)**. It may take a minute to wake up if nobody has used it recently.

The web version (`web_app/`) needs no installation or login:

- **Live camera:** classroom and exam modes, with a box, score and behaviour for each student. Only students wearing a light blue ID card are scored. Video is processed in the browser and never uploaded
- **Student list:** upload a CSV with `ID` and `Name`, check students in one by one, and get a separate report for each ID
- **Exam video, photo and sample data:** try the XGBoost model without a camera

## What it does

- **Classroom mode:** scores each student's focus from head position, eye closure, mouth activity and movement, then creates charts and an Excel report
- **Exam mode:** combines an XGBoost model with rules (looking down or sideways for long, movement, a visible phone) into a risk score, and shows alerts with seat position
- **Dashboard:** Streamlit app with login, live alerts and report download

In classroom mode, a student is only scored when a blue ID card is visible below the face.

## Tech stack

Python, JavaScript, OpenCV, MediaPipe Face Mesh, YOLOv8, XGBoost, scikit-learn, Pandas, Matplotlib, Streamlit

## Run the web version

```bash
pip install -r web_app/requirements.txt
streamlit run web_app/streamlit_app.py
```

To host it on Streamlit Community Cloud, set the main file path to `web_app/streamlit_app.py` and Python to 3.12.

### How the live camera scores students

| Mode | Score |
|---|---|
| Classroom | `0.6 x (100 - face offset) + 0.25 x (100 - interaction) + 0.15 x (100 - movement)`, minus penalties for closed eyes, talking, yawning and looking away |
| Exam | Risk points for talking, looking down or sideways, movement, closed eyes, and a visible phone or book. An alert needs a steady risk for about 2 seconds |

These are scoring rules, not the XGBoost model, so the accuracy figures below do not apply to the live camera. It has been checked with simulated video, but not yet measured on real students.

The card shows that someone is wearing an ID, not who they are. With a student list, a teacher links each ID to a face on screen and the app follows that position. There is no face recognition, so a student who leaves the picture for a few seconds must be checked in again.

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
web_app/live/                            Live camera, which runs in the browser
app.py                                   Dashboard for a live webcam
StudentEngagementAI/backend/             Classroom focus scoring, session log and charts
AI_Class/app/live_exam_camera.py         Exam monitoring window
AI_Class/core/                           Head pose, movement and time-based features
AI_Class/data_collection/                Turns labelled videos into training data
AI_Class/ml/                             Dataset, training, evaluation and saved model
```

## Limitations and responsible use

- The live camera follows up to 6 faces, works best within about 2 metres, and can miss a card on a light blue shirt or in poor light
- Trained on a small set of recordings; it needs more people, rooms and cheating examples
- The live exam monitor passes raw head tilt on every frame, while training used the change from a starting position on every 5th frame. The web version matches training; the live monitor still needs this fix
- Alerts are prompts for a human to check, never proof of cheating
- Get consent before recording anyone. No videos or face images are included in this repository
- Exam alerts save face snapshots in `alerts/`, which is excluded from Git

## Team

ECE project (semester 6) at SRM Institute of Science and Technology by a team of three. My work covered behavioural analysis, including gaze tracking and head movement detection.

## Credits

Object detection uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. The live camera uses [MediaPipe Face Mesh](https://www.npmjs.com/package/@mediapipe/face_mesh) (Apache-2.0) and [ONNX Runtime Web](https://www.npmjs.com/package/onnxruntime-web) (MIT).
