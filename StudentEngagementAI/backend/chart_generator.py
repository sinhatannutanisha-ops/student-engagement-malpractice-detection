import matplotlib.pyplot as plt
import numpy as np

# 🔥 DARK THEME
plt.style.use("dark_background")

def generate_charts(timeline_df, folder):
    time = range(len(timeline_df))

    # ===== LINE =====
    plt.figure(figsize=(10, 4))
    plt.plot(time, timeline_df["Class Focus %"], color="#66c2ff", linewidth=2, label="Class Focus %")
    plt.plot(time, timeline_df["Class Interaction %"], color="#00ffcc", linewidth=2, label="Class Interaction %")
    plt.grid(color='gray', linestyle='--', linewidth=0.3, alpha=0.5)
    plt.legend()
    plt.title("Class Engagement Over Time")
    plt.xlabel("Time (Seconds)")
    plt.ylabel("Percentage")
    plt.tight_layout()
    plt.savefig(f"{folder}/engagement_timeline.png")
    plt.close()

    # ===== PIE: FOCUS =====
    focused = (timeline_df["Class Focus %"] > 50).sum()
    not_focused = max(1, len(timeline_df) - focused)

    plt.figure()
    plt.pie([focused, not_focused],
            labels=["Focused", "Not Focused"],
            autopct="%1.1f%%")
    plt.title("Focus Distribution (Time-Based)")
    plt.savefig(f"{folder}/focus_pie.png")
    plt.close()

   
    # ===== 🔥 NEW: BAR GRAPH (TIME SEGMENTS) =====
    focus_values = timeline_df["Class Focus %"].values

    chunks = np.array_split(focus_values, 5)
    avg_focus = [np.mean(chunk) if len(chunk) > 0 else 0 for chunk in chunks]

    labels = [f"T{i+1}" for i in range(len(avg_focus))]

    plt.figure(figsize=(8,4))
    plt.bar(labels, avg_focus,color="#66c2ff")
    plt.title("Focus Distribution Over Time Segments")
    plt.xlabel("Time Segments")
    plt.ylabel("Average Focus %")
    plt.tight_layout()
    plt.savefig(f"{folder}/focus_bar.png")
    plt.close()


# ===== EXISTING FUNCTION (FIXED ONLY) =====
def plot_focus_graph(focus_history):
    plt.figure(figsize=(6,4))
    plt.plot(focus_history, color='blue')
    plt.title("Focus Score Over Time")
    plt.xlabel("Frame")
    plt.ylabel("Focus")
    plt.ylim(0,100)   # 🔥 FIXED (was tlim)
    plt.grid()
    plt.tight_layout()
    plt.savefig("focus_graph.png")
    plt.close()