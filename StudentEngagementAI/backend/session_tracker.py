import pandas as pd
from datetime import datetime
import os

timeline = []

# ======================
# START SESSION
# ======================
def start_new_session():
    global timeline
    timeline = []

# ======================
# LOG SNAPSHOT
# ======================
def log_class_snapshot(detections, mode):

    timestamp = datetime.now()

    # ======================
    # IF NO DETECTIONS → STILL LOG
    # ======================
    if not detections:
        timeline.append({
            "Time": timestamp,
            "Class Focus %": 0,
            "Class Interaction %": 0,
            "Students Detected": 0,
            "Malpractice Risk": 0
        })
        return

    # ======================
    # CLASS MODE
    # ======================
    if mode == "class":

        avg_focus = sum(d[4] for d in detections) / len(detections)
        avg_interaction = sum(d[5] for d in detections) / len(detections)

        timeline.append({
            "Time": timestamp,
            "Class Focus %": round(avg_focus, 2),
            "Class Interaction %": round(avg_interaction, 2),
            "Students Detected": len(detections),
            
        })

    
# ======================
# EXPORT
# ======================
def export_summary(folder):

    os.makedirs(folder, exist_ok=True)

    df = pd.DataFrame(timeline)

    if df.empty:
        return df, None

    # 🔥 GENERATE CHARTS (FIXED POSITION)
    from StudentEngagementAI.backend.chart_generator import generate_charts
    generate_charts(df, folder)

    file_path = os.path.join(folder, "analysis.xlsx")

    df.to_excel(file_path, index=False)

    print("✅ Excel saved:", file_path)

    return df, file_path