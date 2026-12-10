"""
Generate all 5 IEEE 300-DPI publication figures (PDF vector + PNG preview)
strictly from verified results inside C:\\Users\\Rehman\\Desktop\\FYP-Research-Paper.
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ROOT = r"C:\Users\Rehman\Desktop\FYP-Research-Paper"
RAW_DIR = os.path.join(ROOT, "source", "raw_results")
APP_SS_DIR = os.path.join(ROOT, "code", "APP SS")
OUT_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Global IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-friendly IEEE palette
C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#148F77"
C_ORANGE = "#D35400"
C_RED = "#A93226"
C_PURPLE = "#6C3483"
C_GRAY = "#5D6D7E"
C_LIGHT_BLUE = "#EBF5FB"
C_LIGHT_TEAL = "#E8F8F5"
C_LIGHT_ORANGE = "#FEF5E7"
C_LIGHT_PURPLE = "#F5EEF8"

with open(os.path.join(RAW_DIR, "paper_eval_results.json"), "r", encoding="utf-8") as f:
    EVAL = json.load(f)

df_rand = pd.read_csv(os.path.join(RAW_DIR, "paper_predictions_random.csv"))


def save_fig(fig, basename):
    pdf_path = os.path.join(OUT_DIR, f"{basename}.pdf")
    png_path = os.path.join(OUT_DIR, f"{basename}.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {basename}.pdf & {basename}.png")


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#1B4F72",
             title_color="#1B4F72", lw=1.1, title_fs=7.6, body_fs=6.4,
             title_y_frac=0.76, body_y_frac=0.33, radius=0.014):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * title_y_frac, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * body_y_frac, body, ha="center", va="center",
                fontsize=body_fs, color="#2C3E50", linespacing=1.24, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.2, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.15, style="-|>", rad=0.0,
               label=None, lx=None, ly=None, fs=6.4):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arrow)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2
        my = ly if ly is not None else (y1 + y2) / 2
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=6)


# ==============================================================================
# FIGURE 1: Dual-Role Mobile & Cloud System Architecture (Zero Overlap)
# ==============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(8.8, 4.05))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Zone containers with wide gutters for labeled arrows
    zones = [
        (0.012, 0.035, 0.395, 0.925, "Patient Client (Flutter 3.9.2 / Android)", C_LIGHT_BLUE, C_NAVY),
        (0.452, 0.035, 0.218, 0.925, "Firebase Cloud Backend", C_LIGHT_ORANGE, C_ORANGE),
        (0.715, 0.035, 0.273, 0.925, "Therapist Client (Flutter)", C_LIGHT_TEAL, C_TEAL),
    ]
    for zx, zy, zw, zh, ztitle, zfc, zec in zones:
        bg = FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor=zfc, edgecolor=zec, linewidth=1.35, zorder=1)
        ax.add_patch(bg)
        ax.text(zx + zw / 2, zy + zh - 0.038, ztitle, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=zec, zorder=2)

    # Patient zone boxes (generous internal padding)
    draw_box(ax, 0.028, 0.72, 0.363, 0.165,
             "Therapy UI & Gamification",
             "7 Categories (56 Phrases), Word Repeat & Picture Naming\nEasy / Medium (5 s) / Hard Tiers, TTS (0.4x), Streaks & 7 Badges",
             fc="white", ec=C_BLUE, title_color=C_NAVY, title_fs=7.6, body_fs=6.3, title_y_frac=0.76, body_y_frac=0.33)

    draw_box(ax, 0.028, 0.455, 0.172, 0.20,
             "Branch 1: ASR + LCS",
             "OEM-Hardened STT\nDP Fuzzy LCS + Penalty\nWeight: 0.60",
             fc="white", ec=C_BLUE, title_color=C_NAVY, title_fs=7.2, body_fs=6.2, title_y_frac=0.79, body_y_frac=0.35)

    draw_box(ax, 0.219, 0.455, 0.172, 0.20,
             "Branch 2: Edge ML",
             "16 kHz WAV + Dart MFCC\nPure TFLite Bi-GRU (16 ms)\nWeight: 0.40 (Fallback)",
             fc="white", ec=C_PURPLE, title_color=C_PURPLE, title_fs=7.2, body_fs=6.2, title_y_frac=0.79, body_y_frac=0.35)

    draw_box(ax, 0.028, 0.235, 0.363, 0.155,
             "Dual-Branch Score Fusion & Feedback",
             "Clarity = 0.6*Acc + 0.4*Fluency (or Acc fallback)\n5-Band Actionable Feedback & Local Session State",
             fc="#FFFDF7", ec=C_NAVY, title_color=C_NAVY, title_fs=7.5, body_fs=6.3, title_y_frac=0.76, body_y_frac=0.33)

    draw_box(ax, 0.028, 0.062, 0.363, 0.125,
             "Patient Progress & Custom Sessions",
             "7-Day fl_chart Analytics, Daily Practice Report,\nSaved Custom Sessions (1x / 2x / 3x / 5x Reps)",
             fc="white", ec=C_GRAY, title_color=C_NAVY, title_fs=7.4, body_fs=6.2, title_y_frac=0.75, body_y_frac=0.32)

    # Firebase zone boxes
    draw_box(ax, 0.468, 0.72, 0.186, 0.165,
             "Firebase Auth",
             "Email/Password &\nGoogle Sign-In\nRole-Based Routing",
             fc="white", ec=C_ORANGE, title_color=C_ORANGE, title_fs=7.5, body_fs=6.3, title_y_frac=0.79, body_y_frac=0.34)

    draw_box(ax, 0.468, 0.355, 0.186, 0.30,
             "Cloud Firestore",
             "4 NoSQL Collections:\n• users (roles, streaks)\n• exercise_results\n• assignments\n• saved_sessions",
             fc="white", ec=C_ORANGE, title_color=C_ORANGE, title_fs=7.5, body_fs=6.3, title_y_frac=0.84, body_y_frac=0.38)

    draw_box(ax, 0.468, 0.075, 0.186, 0.20,
             "Real-Time Streams",
             "Live Bidirectional Sync\nSnapshots & Date-Range\nScore Aggregations",
             fc="#FFF9F0", ec=C_ORANGE, title_color=C_ORANGE, title_fs=7.4, body_fs=6.2, title_y_frac=0.78, body_y_frac=0.34)

    # Therapist zone boxes
    draw_box(ax, 0.731, 0.72, 0.241, 0.165,
             "Patient Roster & Linking",
             "Email-Based Patient Linking\nActive-Today Status & Streaks",
             fc="white", ec=C_TEAL, title_color=C_TEAL, title_fs=7.5, body_fs=6.3, title_y_frac=0.75, body_y_frac=0.33)

    draw_box(ax, 0.731, 0.455, 0.241, 0.20,
             "Remote Assignment Studio",
             "Select Phrases by Category,\nAdd Custom Phrases & Clinical\nNotes (Pending -> Completed)",
             fc="white", ec=C_TEAL, title_color=C_TEAL, title_fs=7.5, body_fs=6.3, title_y_frac=0.80, body_y_frac=0.35)

    draw_box(ax, 0.731, 0.075, 0.241, 0.31,
             "Analytics & Alert Engine",
             "Patient Detail History & Charts\nAutomated Attention Flagging:\nMean Clarity < 60% (Last 5)\nCompletion Reports",
             fc="#F0FBF8", ec=C_TEAL, title_color=C_TEAL, title_fs=7.5, body_fs=6.3, title_y_frac=0.84, body_y_frac=0.40)

    # Internal patient arrows
    draw_arrow(ax, 0.114, 0.713, 0.114, 0.663, color=C_NAVY)
    draw_arrow(ax, 0.305, 0.713, 0.305, 0.663, color=C_PURPLE)
    draw_arrow(ax, 0.114, 0.448, 0.175, 0.398, color=C_NAVY)
    draw_arrow(ax, 0.305, 0.448, 0.245, 0.398, color=C_PURPLE)
    draw_arrow(ax, 0.209, 0.228, 0.209, 0.195, color=C_GRAY)

    # Internal Firebase arrow (clean gap between 0.355 and 0.275)
    draw_arrow(ax, 0.561, 0.348, 0.561, 0.282, color=C_ORANGE, style="<->")

    # Cross-zone arrows in wide gutters
    draw_arrow(ax, 0.399, 0.802, 0.461, 0.802, color=C_ORANGE, style="<->", label="Auth", lx=0.430, ly=0.838, fs=6.4)
    draw_arrow(ax, 0.661, 0.802, 0.724, 0.802, color=C_ORANGE, style="<->", label="Auth", lx=0.692, ly=0.838, fs=6.4)

    draw_arrow(ax, 0.399, 0.325, 0.461, 0.465, color=C_NAVY, style="->", label="Scores", lx=0.430, ly=0.425, fs=6.3)
    draw_arrow(ax, 0.461, 0.165, 0.399, 0.125, color=C_TEAL, style="->", label="Tasks", lx=0.430, ly=0.105, fs=6.3)

    draw_arrow(ax, 0.724, 0.555, 0.661, 0.555, color=C_TEAL, style="->", label="Assign", lx=0.692, ly=0.592, fs=6.3)
    draw_arrow(ax, 0.661, 0.195, 0.724, 0.195, color=C_ORANGE, style="->", label="Alerts", lx=0.692, ly=0.232, fs=6.3)

    save_fig(fig, "fig1_system_architecture")


# ==============================================================================
# FIGURE 2: Hybrid Dual-Branch Grading & Zero-Flex TFLite Export (ZERO Crossings!)
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(8.6, 4.05))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage A (Top): Offline Training & Pure-Builtin TFLite Export
    top_bg = FancyBboxPatch((0.012, 0.59), 0.976, 0.375, boxstyle="round,pad=0.008,rounding_size=0.016",
                            facecolor=C_LIGHT_PURPLE, edgecolor=C_PURPLE, linewidth=1.25, zorder=1)
    ax.add_patch(top_bg)
    ax.text(0.50, 0.935, "Stage A: Offline Training & Zero-Flex Pure-Builtin TFLite Export Pipeline",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_PURPLE, zorder=2)

    draw_box(ax, 0.028, 0.625, 0.162, 0.255,
             "LibriTTS dev-clean",
             "5,716 Utterances\n39 Speakers (8.96 h)\n16 kHz Mono Audio",
             fc="white", ec=C_PURPLE, title_color=C_PURPLE, title_fs=7.3, body_fs=6.3)

    draw_box(ax, 0.218, 0.625, 0.172, 0.255,
             "39-Dim Features",
             "13 MFCC + 13 Delta\n+ 13 Delta-Delta\nPad/Trim T = 200",
             fc="white", ec=C_PURPLE, title_color=C_PURPLE, title_fs=7.3, body_fs=6.3)

    draw_box(ax, 0.418, 0.625, 0.195, 0.255,
             "Dynamic Training",
             "Bi-GRU(128), unroll=False\n145,537 Params, Huber\nZ-Norm + EarlyStopping",
             fc="white", ec=C_NAVY, title_color=C_NAVY, title_fs=7.3, body_fs=6.3)

    draw_box(ax, 0.641, 0.625, 0.155, 0.255,
             "Weight Transfer",
             "Clone unroll=True\nBatch = [1, 200, 39]\nset_weights()",
             fc="#FFF9F0", ec=C_ORANGE, title_color=C_ORANGE, title_fs=7.2, body_fs=6.3)

    draw_box(ax, 0.824, 0.625, 0.148, 0.255,
             "Pure TFLite",
             "TFLITE_BUILTINS\n0 Flex Ops, 16.1 ms\nParity: 1.34e-5",
             fc=C_LIGHT_TEAL, ec=C_TEAL, title_color=C_TEAL, title_fs=7.3, body_fs=6.2)

    draw_arrow(ax, 0.197, 0.752, 0.211, 0.752, color=C_PURPLE)
    draw_arrow(ax, 0.397, 0.752, 0.411, 0.752, color=C_PURPLE)
    draw_arrow(ax, 0.620, 0.752, 0.634, 0.752, color=C_ORANGE)
    draw_arrow(ax, 0.803, 0.752, 0.817, 0.752, color=C_TEAL)

    # Stage B (Bottom): Acoustic branch on TOP row -> zero crossing from Pure TFLite!
    bot_bg = FancyBboxPatch((0.012, 0.035), 0.976, 0.465, boxstyle="round,pad=0.008,rounding_size=0.016",
                            facecolor=C_LIGHT_BLUE, edgecolor=C_NAVY, linewidth=1.25, zorder=1)
    ax.add_patch(bot_bg)
    ax.text(0.032, 0.472, "Stage B: Real-Time On-Device Dual-Branch Grading",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_NAVY, zorder=2)

    draw_box(ax, 0.028, 0.16, 0.130, 0.20,
             "Patient Speech",
             "Target Phrase\n+ Live Mic Input",
             fc="white", ec=C_NAVY, title_color=C_NAVY, title_fs=7.3, body_fs=6.3)

    # TOP ROW of Stage B: Branch 2 (Acoustic Edge ML) -> directly receives Pure TFLite asset!
    draw_box(ax, 0.192, 0.285, 0.192, 0.145,
             "Pure-Dart MFCC",
             "16 kHz WAV (200 ms delay)\nFFT(2048), 128 Mel, DCT",
             fc="white", ec=C_TEAL, title_color=C_TEAL, title_fs=7.2, body_fs=6.2)

    draw_box(ax, 0.415, 0.285, 0.205, 0.145,
             "On-Device Bi-GRU",
             "tflite_flutter Interpreter\nFluency S_flu (or -1.0)",
             fc="white", ec=C_TEAL, title_color=C_TEAL, title_fs=7.2, body_fs=6.2)

    # BOTTOM ROW of Stage B: Branch 1 (Lexical ASR + LCS)
    draw_box(ax, 0.192, 0.068, 0.192, 0.150,
             "OEM-Hardened ASR",
             "3x Retry + 1.5 s Guard\nTranscript (en_US)",
             fc="white", ec=C_BLUE, title_color=C_NAVY, title_fs=7.2, body_fs=6.2)

    draw_box(ax, 0.415, 0.068, 0.205, 0.150,
             "DP Fuzzy LCS Grader",
             "Prefix + Edit<=1 + p_len\nAccuracy S_acc in [0, 100]",
             fc="white", ec=C_BLUE, title_color=C_NAVY, title_fs=7.2, body_fs=6.2)

    # Hybrid Fusion & Feedback
    draw_box(ax, 0.680, 0.125, 0.160, 0.255,
             "Hybrid Fusion",
             "If S_flu >= 0:\n0.6 S_acc + 0.4 S_flu\nElse Fallback:\nS_clarity = S_acc",
             fc="#FFFDF7", ec=C_ORANGE, title_color=C_ORANGE, title_fs=7.3, body_fs=6.2, title_y_frac=0.82, body_y_frac=0.38)

    draw_box(ax, 0.868, 0.125, 0.104, 0.255,
             "Feedback\n& Sync",
             "5-Tier Hint\nFirestore\nStreak",
             fc="white", ec=C_NAVY, title_color=C_NAVY, title_fs=7.1, body_fs=6.2, title_y_frac=0.76, body_y_frac=0.31)

    # Clean orthogonal stepped routing from Pure TFLite -> On-Device Bi-GRU via right-of-title entry
    corridor_y = 0.545
    ax.plot([0.898, 0.898, 0.595], [0.618, corridor_y, corridor_y], color=C_TEAL, lw=1.35, zorder=5)
    draw_arrow(ax, 0.595, corridor_y, 0.595, 0.438, color=C_TEAL, lw=1.35)
    ax.text(0.755, corridor_y, "Bundled Pure-Builtin .tflite Asset",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_TEAL, lw=0.7), zorder=6)

    # Stage B flow arrows
    draw_arrow(ax, 0.165, 0.305, 0.186, 0.352, color=C_TEAL)
    draw_arrow(ax, 0.165, 0.215, 0.186, 0.145, color=C_BLUE)
    draw_arrow(ax, 0.391, 0.357, 0.409, 0.357, color=C_TEAL)
    draw_arrow(ax, 0.391, 0.143, 0.409, 0.143, color=C_BLUE)

    # Clean labeled weight arrows into Fusion (wide 0.060 horizontal gap!)
    draw_arrow(ax, 0.627, 0.345, 0.673, 0.295, color=C_TEAL, label="0.40", lx=0.650, ly=0.358, fs=6.3)
    draw_arrow(ax, 0.627, 0.155, 0.673, 0.205, color=C_BLUE, label="0.60", lx=0.650, ly=0.142, fs=6.3)
    draw_arrow(ax, 0.847, 0.252, 0.861, 0.252, color=C_NAVY)

    save_fig(fig, "fig2_grading_pipeline")


# ==============================================================================
# FIGURE 3: Convergence Curves + Predicted vs Actual Scatter Plot (Zero Overlap)
# ==============================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel (a): Validation Huber Loss Convergence
    h_lstm = EVAL["history"]["Competing_BiLSTM128"]["val_loss"]
    h_gru_r = EVAL["history"]["Proposed_BiGRU128_RandomSplit"]["val_loss"]
    h_gru_s = EVAL["history"]["Proposed_BiGRU128_SpeakerDisjoint"]["val_loss"]

    ep_lstm = np.arange(1, len(h_lstm) + 1)
    ep_gru_r = np.arange(1, len(h_gru_r) + 1)
    ep_gru_s = np.arange(1, len(h_gru_s) + 1)

    ax1.plot(ep_lstm, h_lstm, marker="s", markersize=4.0, lw=1.5, color=C_ORANGE,
             label="Competing Bi-LSTM(128) [Random]")
    ax1.plot(ep_gru_r, h_gru_r, marker="o", markersize=4.2, lw=1.7, color=C_NAVY,
             label="Proposed Bi-GRU(128) [Random]")
    ax1.plot(ep_gru_s, h_gru_s, marker="^", markersize=4.0, lw=1.5, ls="--", color=C_TEAL,
             label="Proposed Bi-GRU(128) [Spk-Disjoint]")

    b_lstm = int(np.argmin(h_lstm))
    b_gru_r = int(np.argmin(h_gru_r))
    b_gru_s = int(np.argmin(h_gru_s))

    ax1.scatter([ep_lstm[b_lstm]], [h_lstm[b_lstm]], s=85, marker="*", color=C_ORANGE, edgecolor="black", lw=0.6, zorder=6)
    ax1.scatter([ep_gru_r[b_gru_r]], [h_gru_r[b_gru_r]], s=95, marker="*", color=C_NAVY, edgecolor="black", lw=0.6, zorder=6)
    ax1.scatter([ep_gru_s[b_gru_s]], [h_gru_s[b_gru_s]], s=85, marker="*", color=C_TEAL, edgecolor="black", lw=0.6, zorder=6)

    ax1.annotate(f"Best: {h_gru_r[b_gru_r]:.4f} (Ep. {ep_gru_r[b_gru_r]})",
                 xy=(ep_gru_r[b_gru_r], h_gru_r[b_gru_r]), xytext=(5.5, 0.160),
                 fontsize=6.7, color=C_NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax1.annotate(f"Best: {h_gru_s[b_gru_s]:.4f}\n(Ep. {ep_gru_s[b_gru_s]})",
                 xy=(ep_gru_s[b_gru_s], h_gru_s[b_gru_s]), xytext=(7.2, 0.246),
                 fontsize=6.6, color=C_TEAL, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))

    ax1.set_title("(a) Validation Huber Loss Convergence (EarlyStopping)", fontweight="bold", pad=6)
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Validation Huber Loss (Normalized)")
    ax1.set_xlim(0.5, 17.5)
    ax1.set_ylim(0.150, 0.348)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel (b): Predicted vs Actual Scatter Plot (Pure TFLite Bi-GRU-128)
    y_true = df_rand["y_true_random"].values
    y_pred = df_rand["pred_bigru128_tflite"].values
    abs_err = np.abs(y_pred - y_true)

    sc = ax2.scatter(y_true, y_pred, c=abs_err, cmap="viridis_r", s=11, alpha=0.62,
                     edgecolors="none", vmin=0, vmax=20, zorder=3)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, fraction=0.046)
    cbar.set_label("|Error| (words)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)

    lim_max = 68
    ax2.plot([0, lim_max], [0, lim_max], ls="--", lw=1.1, color="#2C3E50", label="Ideal ($y = x$)", zorder=4)

    slope, intercept = np.polyfit(y_true, y_pred, 1)
    xs = np.linspace(0, lim_max, 100)
    ax2.plot(xs, slope * xs + intercept, lw=1.3, color=C_RED, label=f"Fit ($y={slope:.2f}x+{intercept:.1f}$)", zorder=5)

    # Shaded therapy operating regime (1-10 words) — label placed cleanly BELOW legend!
    ax2.axvspan(1, 10, color=C_LIGHT_TEAL, alpha=0.48, zorder=1)
    ax2.text(5.5, 44.5, "Therapy\nRegime\n(1-10 w)", ha="center", va="top", fontsize=6.4, color=C_TEAL, fontweight="bold")

    m = EVAL["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["tflite_metrics"]
    diff_val = EVAL["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["keras_tflite_max_abs_diff"]
    stats_txt = (
        f"Pure TFLite (N = {len(y_true)})\n"
        f"MAE  = {m['mae']:.2f} words\n"
        f"RMSE = {m['rmse']:.2f} words\n"
        f"$R^2$ = {m['r2']:.3f}, $r$ = {m['pearson_r']:.3f}\n"
        f"Max Keras-TFLite $\\Delta$: {diff_val:.1e}"
    )
    ax2.text(0.97, 0.04, stats_txt, transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=6.5, family="monospace",
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=C_NAVY, alpha=0.92, lw=0.8), zorder=6)

    ax2.set_title("(b) Predicted vs. Actual Word Count (Pure TFLite)", fontweight="bold", pad=6)
    ax2.set_xlabel("Ground-Truth Utterance Word Count")
    ax2.set_ylabel("Predicted Word Count")
    ax2.set_xlim(0, lim_max)
    ax2.set_ylim(0, 62)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.8)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig3_convergence_and_scatter")


# ==============================================================================
# FIGURE 4: Model & Feature-Skew Ablation + Per-Length-Bin Breakdown (Zero Overlap)
# ==============================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    models = EVAL["models"]
    labels = [
        "Mean Baseline\n(Zero-R)",
        "Uni-GRU(64)\n13-MFCC, T=120",
        "Bi-GRU(128)\n13-MFCC Pad*",
        "Bi-GRU(128)\nSpk-Disjoint",
        "Bi-LSTM(128)\n39-dim, T=200",
        "Bi-GRU(128)\nProposed",
    ]
    maes = [
        models["Mean_Baseline_RandomSplit"]["keras_metrics"]["mae"],
        models["Baseline_UniGRU64_13MFCC_RandomSplit"]["tflite_metrics"]["mae"],
        models["Proposed_BiGRU128_39Feat_RandomSplit"]["ablation_13mfcc_zeropadded_metrics"]["mae"],
        models["Proposed_BiGRU128_39Feat_SpeakerDisjoint"]["keras_metrics"]["mae"],
        models["Competing_BiLSTM128_39Feat_RandomSplit"]["tflite_metrics"]["mae"],
        models["Proposed_BiGRU128_39Feat_RandomSplit"]["tflite_metrics"]["mae"],
    ]
    rmses = [
        models["Mean_Baseline_RandomSplit"]["keras_metrics"]["rmse"],
        models["Baseline_UniGRU64_13MFCC_RandomSplit"]["tflite_metrics"]["rmse"],
        models["Proposed_BiGRU128_39Feat_RandomSplit"]["ablation_13mfcc_zeropadded_metrics"]["rmse"],
        models["Proposed_BiGRU128_39Feat_SpeakerDisjoint"]["keras_metrics"]["rmse"],
        models["Competing_BiLSTM128_39Feat_RandomSplit"]["tflite_metrics"]["rmse"],
        models["Proposed_BiGRU128_39Feat_RandomSplit"]["tflite_metrics"]["rmse"],
    ]

    y_pos = np.arange(len(labels))
    bar_h = 0.36

    b1 = ax1.barh(y_pos + bar_h / 2, maes, height=bar_h, color=C_NAVY, alpha=0.92, label="MAE (words)")
    b2 = ax1.barh(y_pos - bar_h / 2, rmses, height=bar_h, color=C_BLUE, alpha=0.55, edgecolor=C_NAVY, lw=0.6, label="RMSE (words)")

    b1[-1].set_color(C_TEAL)
    b1[2].set_color(C_RED)

    for rect, val in zip(b1, maes):
        ax1.text(val + 0.16, rect.get_y() + rect.get_height() / 2, f"{val:.2f}",
                 va="center", ha="left", fontsize=6.7, fontweight="bold", color="#1B2631")
    for rect, val in zip(b2, rmses):
        ax1.text(val + 0.16, rect.get_y() + rect.get_height() / 2, f"{val:.2f}",
                 va="center", ha="left", fontsize=6.4, color="#566573")

    # Clean non-overlapping callout pointing just right of "7.06"
    ax1.annotate("+22.5% MAE\n(no $\\Delta$/$\\Delta\\Delta$)",
                 xy=(8.55, 2 + bar_h / 2), xytext=(12.25, 2.25),
                 fontsize=6.4, color=C_RED, fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlim(0, 14.9)
    ax1.set_xlabel("Prediction Error (Words, Lower is Better)")
    ax1.set_title("(a) Model Benchmark & Feature-Skew Ablation", fontweight="bold", pad=6)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.45)
    # Legend in wide-open UPPER RIGHT corner (zero bar overlap!)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.8)

    # Panel (b): Per-Utterance-Length MAE Breakdown
    bin_names = ["Short\n(1-10 words)", "Medium\n(11-20 words)", "Long\n(>20 words)"]
    x = np.arange(len(bin_names))
    w = 0.20

    def get_bins(model_key):
        lb = models[model_key]["length_bins"]
        return [lb["short_1_to_10"]["mae"], lb["medium_11_to_20"]["mae"], lb["long_over_20"]["mae"]]

    v_unigru = get_bins("Baseline_UniGRU64_13MFCC_RandomSplit")
    v_bilstm = get_bins("Competing_BiLSTM128_39Feat_RandomSplit")
    v_bigru_r = get_bins("Proposed_BiGRU128_39Feat_RandomSplit")
    v_bigru_s = get_bins("Proposed_BiGRU128_39Feat_SpeakerDisjoint")

    ax2.axvspan(-0.46, 0.46, color=C_LIGHT_TEAL, alpha=0.55, zorder=0)
    ax2.text(0.0, 12.95, "App Phrase Regime\n(2-8 words)", ha="center", va="top",
             fontsize=6.3, color=C_TEAL, fontweight="bold")

    r1 = ax2.bar(x - 1.5 * w, v_unigru, width=w, color=C_GRAY, label="Uni-GRU(64)")
    r2 = ax2.bar(x - 0.5 * w, v_bilstm, width=w, color=C_ORANGE, label="Bi-LSTM(128)")
    r3 = ax2.bar(x + 0.5 * w, v_bigru_r, width=w, color=C_NAVY, label="Bi-GRU(128) [Rand]")
    r4 = ax2.bar(x + 1.5 * w, v_bigru_s, width=w, color=C_TEAL, alpha=0.85, hatch="//", edgecolor="white", label="Bi-GRU(128) [Spk-Disj]")

    for bars in (r1, r2, r3, r4):
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.16, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=5.8, rotation=90, color="#1B2631")

    # Clean callout arcing high over 10.47 to point cleanly at the Long (>20) cluster
    ax2.annotate("34.1% truncated\nat T=200 frames",
                 xy=(2 + 0.5 * w, 10.25), xytext=(1.22, 12.65),
                 fontsize=6.3, color=C_NAVY, fontweight="bold", ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.85, connectionstyle="arc3,rad=-0.22"))

    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_names, fontsize=7.5)
    ax2.set_ylabel("Mean Absolute Error (Words)")
    ax2.set_ylim(0, 13.8)
    ax2.set_title("(b) Error Breakdown by Utterance Length", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84), frameon=True, framealpha=0.94,
               edgecolor="#CCCCCC", fontsize=6.2)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_ablation_and_bins")


# ==============================================================================
# FIGURE 5: 4-Panel Implemented Mobile Application Workflow (Real Screenshots)
# ==============================================================================
def make_fig5():
    panels = [
        ("Patient Dashboard.jpeg", "(a) Patient Dashboard"),
        ("Phrase Practice -Correct Speech.jpeg", "(b) Phrase Practice & Grading"),
        ("Picture Naming.jpeg", "(c) Picture Naming Game"),
        ("Therapist Dashboard.jpeg", "(d) Therapist Dashboard"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.15))

    for ax, (fname, caption) in zip(axes, panels):
        img = Image.open(os.path.join(APP_SS_DIR, fname)).convert("RGB")
        w, h = img.size
        crop_top = int(h * 0.038)
        crop_bot = int(h * 0.985)
        img_cropped = img.crop((0, crop_top, w, crop_bot))

        ax.imshow(img_cropped)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#7F8C8D")
            spine.set_linewidth(0.9)
        ax.set_xlabel(caption, fontsize=7.5, fontweight="bold", labelpad=5, color="#1B2631")

    fig.tight_layout(w_pad=0.7)
    save_fig(fig, "fig5_app_workflow")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 polished IEEE figures generated successfully!")
