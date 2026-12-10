# 🧠 Post-Stroke Speech Therapy (*Vocal Therapy*)

### A Hybrid Edge-AI Mobile Telerehabilitation Framework for Post-Stroke Speech Therapy Combining Fuzzy LCS Grading and On-Device Bidirectional GRU Inference

![Flutter](https://img.shields.io/badge/Flutter-3.9.2-02569B?logo=flutter&logoColor=white)
![Dart](https://img.shields.io/badge/Dart-3.9.2-0175C2?logo=dart&logoColor=white)
![Firebase](https://img.shields.io/badge/Firebase-Auth_%26_Firestore-FFCA28?logo=firebase&logoColor=black)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow_Lite-On--Device_Edge_AI-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Benchmark-LibriTTS_dev--clean_(5%2C716_Clips)-6A1B9A)
![Platform](https://img.shields.io/badge/Android-7.0%2B_(minSdk_24)-3DDC84?logo=android&logoColor=white)
![Institution](https://img.shields.io/badge/NUML_Rawalpindi-BSCS_FYP_%26_IEEE_Paper-00695C)

An open-source, dual-role (**Patient** & **Therapist**) mobile telerehabilitation application built with **Flutter**, **Firebase**, and **TensorFlow Lite** to help adults recovering from post-stroke speech impairments (*aphasia*, *dysarthria*, and *apraxia of speech*) practice daily at home with instant on-phone pronunciation feedback while keeping their speech therapist connected remotely.

---

## 📌 Table of Contents

1. [The Problem & Our Solution (In Simple English)](#-1-the-problem--our-solution-in-simple-english)
2. [Key Features (Patient, Therapist, & Edge-AI)](#-2-key-features-patient-therapist--edge-ai)
3. [System Architecture](#-3-system-architecture)
4. [How the Hybrid On-Device Speech Grading Works (Simple Math + Example)](#-4-how-the-hybrid-on-device-speech-grading-works-simple-math--example)
5. [Research Paper Experiments, Tables & Figures](#-5-research-paper-experiments-tables--figures)
6. [Mobile App Screenshots](#-6-mobile-app-screenshots)
7. [Tech Stack & Cloud Firestore Database Design](#-7-tech-stack--cloud-firestore-database-design)
8. [Complete Repository Structure (App + Evaluation Scripts)](#-8-complete-repository-structure-app--evaluation-scripts)
9. [Getting Started (Run the App & Reproduce All Paper Results)](#-9-getting-started-run-the-app--reproduce-all-paper-results)
10. [Honest Limitations & Future Roadmap](#-10-honest-limitations--future-roadmap)
11. [Authors, Academic Supervision & Citation](#-11-authors-academic-supervision--citation)

---

## 💡 1. The Problem & Our Solution (In Simple English)

### Why is this needed?
When an adult experiences a stroke, the brain regions that control speech muscles or language formation are frequently affected. Recovering clear speech requires **frequent, repetitive daily practice**, yet large healthcare studies show that **only ~44.1% of stroke patients receive outpatient speech-language therapy after leaving the hospital**. In resource-constrained regions such as Pakistan, daily clinic visits are expensive and difficult, while practicing alone at home gives the patient **zero feedback** on whether they pronounced words clearly.

### How does our app solve it?
- **Two Connected Roles in One App:**
  - **Patients** practice structured phrases and interactive speech games at home, listen to slowed-down (`0.4x`) voice examples, earn streaks and badges, and receive an instant **Clarity Score (`0–100%`)** after every attempt.
  - **Therapists** link to their patients by email, send customized phrase homework remotely, inspect weekly progress charts, and receive an **automatic low-score warning alert** whenever any patient's last 5 attempts average below **`60%`**.
- **100% On-Phone ("Edge-AI") Speech Grading — No Python Server Needed:**
  - Unlike systems that upload voice recordings to an external server, **all speech recognition, word matching, MFCC audio extraction, and TensorFlow Lite neural network inference run directly on the smartphone**. Only lightweight numeric scores and session progress sync to Cloud Firestore.

---

## ✨ 2. Key Features (Patient, Therapist, & Edge-AI)

### 🧑‍🦱 Patient Module
- **56 Functional Therapy Phrases Across 7 Categories (8 Phrases Each):**
  1. *Common* (`"Good morning"`, `"Hello, how are you?"`)
  2. *Food & Drink* (`"I would like water"`)
  3. *Feelings* (`"I feel much better"`)
  4. *Medical* (`"I need my medicine"`, `"Please call the doctor"`)
  5. *Sentence Builder* (6-word structured sentences)
  6. *Sentence Chain* (4–5 word memory/articulation sequences)
  7. *Tongue Twisters* (`"Red lorry yellow lorry"`, `"She sells seashells..."`)
- **Slowed Therapy Voice Model (`0.4x` TTS):** One-tap **Listen** button speaks any target phrase slowly and clearly before the patient speaks.
- **2 Interactive Speech Games $\times$ 3 Difficulty Tiers:**
  - **Word Repeat Game** & **Picture Naming Game** (visual emoji prompts):
    - *Easy:* 12 single words, untimed.
    - *Medium:* 12 single words under a **5-second response timer**.
    - *Hard:* 12 multi-word chains (**3 to 5 words** in sequence).
- **Custom Saved Sessions:** Patients can build personal phrase playlists and practice them at **`1x`, `2x`, `3x`, or `5x` repetitions**.
- **Gamification & Analytics:** Daily practice streaks, total words counter, 7-day bar charts (`fl_chart`), daily practice summary, and **7 achievement badges** (*First Word*, *3-Day Streak*, *7-Day Streak*, *50 Words*, *100 Words*, *Sharp Speaker 80%+*, *Explorer*).

### 👨‍⚕️ Therapist Module
- **Email-Based Patient Linking:** Link multiple patients and see who practiced today, current streaks, and total words spoken.
- **Remote Assignment Studio:** Pick phrases by category, type custom therapy phrases, attach clinical instructions, and track status automatically (`pending` $\rightarrow$ `in_progress` $\rightarrow$ `completed`).
- **Automated Clinical Attention Alerts:** Automatically flags any linked patient whose mean Clarity Score across their **5 most recent exercises drops below `60%`**.

### 🛡️ Android OEM-Hardened Speech & Audio Engine
Budget Android phones (such as Xiaomi/MIUI and Huawei EMUI) often kill speech recognizers early. Our `SpeechGradingService` includes:
- **3-attempt progressive backoff initialization** (`500 ms`, `1000 ms`).
- **Extended pause tolerance** (`30 s` max listen window, `5 s` pause window on Android / `3 s` on iOS).
- **`1,500 ms` minimum-listen guard** that silently restarts listening if the OS fires a premature `done` callback.
- **`200 ms` staggered 16-kHz mono WAV recording** so the speech recognizer claims the microphone cleanly before background WAV capture begins, plus **graceful fallback** if hardware mic contention occurs.

---

## 🏗️ 3. System Architecture

<p align="center">
  <img src="figures/fig1_system_architecture.png" alt="Dual-Role Mobile and Cloud System Architecture" width="95%"/>
</p>

```mermaid
flowchart LR
    subgraph Patient["Patient Client (Flutter / Android)"]
        UI["56 Phrases + 2 Games (3 Tiers) + 0.4x TTS"]
        B1["Branch 1: Hardened STT + Fuzzy LCS (60%)"]
        B2["Branch 2: 16 kHz WAV + Dart MFCC + TFLite Bi-GRU (40%)"]
        FUSE["Hybrid Score Fusion & 5-Tier Feedback"]
        UI --> B1
        UI --> B2
        B1 --> FUSE
        B2 --> FUSE
    end

    subgraph Cloud["Firebase Cloud Backend"]
        AUTH["Firebase Auth (Email & Google)"]
        DB["Cloud Firestore (4 Collections + Live Streams)"]
    end

    subgraph Therapist["Therapist Client (Flutter)"]
        ROSTER["Linked Patient Roster & Charts"]
        ASSIGN["Remote Phrase Assignment Studio"]
        ALERT["Low-Score Alert Engine (Last-5 Mean < 60%)"]
    end

    Patient <-->|"Auth"| AUTH
    Therapist <-->|"Auth"| AUTH
    FUSE -->|"Scores & Streaks"| DB
    ASSIGN -->|"Homework"| DB
    DB -->|"Assigned Tasks"| UI
    DB -->|"Live Sync & Alerts"| ROSTER
    DB -->|"Mean < 60%"| ALERT
```

---

## 🧮 4. How the Hybrid On-Device Speech Grading Works (Simple Math + Example)

<p align="center">
  <img src="figures/fig2_grading_pipeline.png" alt="Two-Stage Offline Pure-Builtin TFLite Export and On-Device Hybrid Grading Pipeline" width="95%"/>
</p>

Every spoken attempt is evaluated on the phone by **two parallel branches** and combined into a single **Clarity Score (`0–100%`)**:

### Branch 1: Fuzzy Word-Level LCS Lexical Grader (`60%` Weight)
Stroke survivors frequently add filler words (`"um"`), pause, or slightly miss word endings. Standard Word Error Rate punishes these harshly, so we use **Dynamic Programming Longest Common Subsequence (LCS)** with **3 forgiving word-match rules**:
1. **Exact Match:** `"water"` = `"water"`
2. **Prefix Match (both words $> 2$ letters):** `"need"` matches `"needed"`, `"apple"` matches `"apples"` (forgives plural and tense variations).
3. **1-Character Edit Tolerance (both words $> 3$ letters):** Levenshtein edit distance $\le 1$ (e.g., `"peck"` matches `"pack"`).

To prevent someone from speaking dozens of random extra words, a **gentle excess-length penalty ($p_{\text{len}}$)** reduces the score slightly when spoken words ($n$) exceed target words ($m$), capped at a maximum `20%` reduction:

$$p_{\text{len}} = \begin{cases} 1 - \min\!\left(0.2,\ \dfrac{n - m}{4m}\right), & n > m \\ 1, & n \le m \end{cases} \qquad S_{\text{acc}} = 100 \times \operatorname{clip}\!\left(\frac{\text{LCS}(E, S)}{m} \cdot p_{\text{len}},\ 0,\ 1\right)$$

> **Quick Worked Example:**  
> - **Target phrase ($E$):** `"I need my medicine"` ($m = 4$ words)  
> - **Spoken transcript ($S$):** `"um I really needed medicine please"` ($n = 6$ words)  
> - **Matched words in order:** `"I"`, `"need"` (prefix of `"needed"`), `"medicine"` $\rightarrow \text{LCS} = 3 / 4 = 0.75$  
> - **Length penalty:** $p_{\text{len}} = 1 - \min(0.2,\ (6 - 4)/(4 \times 4)) = 1 - 0.125 = 0.875$  
> - **Lexical Accuracy ($S_{\text{acc}}$):** $100 \times 0.75 \times 0.875 = \mathbf{65.6\%}$

---

### Branch 2: On-Device Bidirectional GRU Acoustic Estimator (`40%` Weight)
- **Why a Proxy Task?** No public dataset pairs short therapy phrases spoken by stroke patients with clinician clarity scores. We therefore trained our acoustic neural network on an honest, measurable proxy task: **predicting the spoken word count directly from raw audio features without a transcript** on **`LibriTTS dev-clean` (5,716 utterances, 39 speakers, 8.955 hours at 16 kHz)**. Tracking word density from audio requires resolving syllable transitions and speaking rate—cues directly affected by slurred or halting speech.
- **39-Dimensional Audio Features:** Each 16-kHz clip is sliced into 32-ms frames (`n_fft = 2048`, `hop_length = 512`, `128` Mel bands) up to $T = 200$ frames ($\approx 6.4\text{ s}$), extracting **13 static MFCCs + 13 $\Delta$ (velocity) + 13 $\Delta\Delta$ (acceleration) = 39 features per frame**.
- **Architecture (`145,537` Parameters):** `Masking(0.0)` $\rightarrow$ `Bidirectional GRU(128, reset_after=False)` $\rightarrow$ `Dense(64, ReLU)` $\rightarrow$ `Dense(1)`, trained with **Huber loss** ($\delta = 1$), **Adam**, **Z-score target normalization**, and **EarlyStopping** (`patience = 5`).
- **Solving the TensorFlow Lite "Flex Ops" Mobile Problem:**
  - Exporting a standard dynamic Keras RNN (`unroll=False`) in TensorFlow 2.21 produces `FlexTensorListReserve` operators that fail on the standard mobile TFLite interpreter unless a bulky native Select-TF-Ops (Flex) library is bundled.
  - **Our Solution (Stage A in Fig. 2):** We train fast with `unroll=False`, transfer the exact learned weights (`set_weights`) into a statically unrolled clone (`unroll=True`, fixed input `[1, 200, 39]`), and export with **100% pure `TFLITE_BUILTINS` (zero Flex operators)** and **$1.34 \times 10^{-5}$ word numerical parity** between Keras and TFLite!

---

### Score Fusion & Safe Fallback
$$S_{\text{clarity}} = \begin{cases} 0.6\,S_{\text{acc}} + 0.4\,S_{\text{flu}}, & \text{if } S_{\text{flu}} \ge 0 \\ S_{\text{acc}}, & \text{otherwise (graceful fallback)} \end{cases}$$

The score maps to **5 encouraging feedback tiers** ($\ge 90$, $\ge 75$, $\ge 60$, $\ge 40$, $\ge 10$, plus a no-speech prompt $< 10$) and adds a smoothness hint (*"Try to speak more smoothly without pauses between words"*) whenever $0 \le S_{\text{flu}} < 50$.

---

## 📊 5. Research Paper Experiments, Tables & Figures

All raw scripts, JSON outputs, prediction CSVs, and statistical tests behind these tables are openly included in [`source/raw_results/`](source/raw_results/).

> **How to Read the Metrics Simply:**
> - **MAE (Mean Absolute Error $\downarrow$):** On average, how many words off the AI's prediction is (*lower is better*).
> - **RMSE (Root-Mean-Square Error $\downarrow$):** Similar to MAE, but penalizes big errors more heavily (*lower is better*).
> - **$R^2$ ($\uparrow$):** Fraction of variation explained by the model (`1.0` = perfect, `0.0` = no better than guessing the average; *higher is better*).
> - **Pearson $r$ ($\uparrow$):** Correlation between predicted and true word counts from `0` to `1` (*higher is better*).
> - **95% Bootstrap CI & Wilcoxon $p$-value:** Computed over `10,000` bootstrap resamples (`seed = 42`) to test whether model differences are statistically real ($p < 0.05$) or a tie.

---

### Table 1: `LibriTTS dev-clean` Dataset & Split Statistics

| Property | Measured Value |
| :--- | ---: |
| **Total Utterances / Unique Speakers** | `5,716` / `39` |
| **Total Audio Duration (at 16 kHz)** | `8.955 hours` |
| **Clip Duration (Mean $\pm$ SD; Range)** | `5.640 ± 4.305 s` (`0.31 – 30.08 s`) |
| **Words per Utterance (Mean $\pm$ SD; Median; Range)** | `16.991 ± 12.789` (Median `14`; Range `1 – 71`) |
| **Clips Truncated at $T = 120$ vs. $T = 200$ Frames** | `56.35%` vs. `34.10%` |
| **Random Split (80/20):** Train / Test Clips (Speakers) | `4,572` (`39` spk) / `1,144` (`38` spk) |
| **Speaker-Disjoint Split (`GroupShuffleSplit`):** Train / Test Clips | `4,205` (`31` spk) / `1,511` (**`8` unseen spk, `0` overlap**) |

---

### Table 2: Controlled 4-Model Benchmark & Pure-Builtin TFLite Edge Cost (`N = 1,144` Test Clips)

| Model | Input Features | Params | MAE $\downarrow$ [95% CI] | RMSE $\downarrow$ | $R^2$ $\uparrow$ | Pearson $r$ $\uparrow$ | Pure TFLite Size | CPU Latency (Mean / p95) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **Mean Baseline (Zero-R)** | — | `0` | `9.9915` [9.532, 10.480] | `12.8255` | `-0.0019` | `0.0000` | — | — |
| **Baseline Uni-GRU(64)** | 13 MFCC, $T=120$ | `17,089` | `6.9996` [6.596, 7.439] | `10.1208` | `0.3761` | `0.6151` | `523.57 KB` | `1.047 / 1.411 ms` |
| **Competing Bi-LSTM(128)** | 39-dim, $T=200$ | `188,545` | `5.9877` [5.642, 6.358] | `8.5811` | `0.5515` | `0.7459` | `2,278.53 KB` | `20.241 / 23.777 ms` |
| **Proposed Bi-GRU(128)** | **39-dim, $T=200$** | **`145,537`** | **`5.7662` [5.437, 6.111]** | **`8.1743`** | **`0.5930`** | **`0.7794`** | **`2,252.29 KB`** | **`16.079 / 18.619 ms`** |

**Key Takeaways from Table 2 & Fig. 3:**
- **42.3% lower MAE** than the Mean Baseline ($p = 2.5 \times 10^{-71}$) and **17.6% lower MAE** than Iteration-1 `Uni-GRU(64)` ($p = 5.1 \times 10^{-10}$).
- **Statistical Accuracy Parity at Lower Edge Cost vs. Bi-LSTM(128):** The 3.7% MAE advantage over `Bi-LSTM(128)` has $p = 0.067$ (not statistically significant), meaning **Bi-GRU matches Bi-LSTM's accuracy while cutting parameters by `22.8%` and CPU inference time by `20.6%` (`16.08 ms`)** because GRU cells use 3 gates instead of LSTM's 4 gates.
- **Exact Keras-to-TFLite Parity:** Maximum difference across all 1,144 test clips is **`0.0000134` words** (`1.34e-5`).

<p align="center">
  <img src="figures/fig3_convergence_and_scatter.png" alt="Validation Huber Loss Convergence and Pure TFLite Predicted vs Actual Word Count" width="95%"/>
</p>

---

### Table 3: Unseen-Speaker Generalization, Sentence Length & Feature-Skew Ablation

| Evaluation Condition / Split | MAE $\downarrow$ | RMSE $\downarrow$ | $R^2$ $\uparrow$ | Pearson $r$ $\uparrow$ | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bi-GRU(128) — Random Split (Full 39-dim)** | **`5.7662`** | **`8.1743`** | **`0.5930`** | **`0.7794`** | Best overall accuracy |
| **Bi-GRU(128) — $\Delta/\Delta\Delta$ Zeroed (Channels 13..38 = 0)** | `7.0641` | `9.3235` | `0.4706` | `0.7019` | **`+22.5%` MAE worse** ($p = 5.1 \times 10^{-19}$); proves mobile DSP must include $\Delta/\Delta\Delta$ |
| **Mean Baseline — Speaker-Disjoint Split** | `9.5498` | `11.5748` | `-0.0729` | `0.0000` | Zero-R reference on 8 unseen speakers |
| **Bi-GRU(128) — Speaker-Disjoint (8 Unseen Speakers)** | **`6.2081`** | **`8.5963`** | **`0.4082`** | **`0.6760`** | **`-35.0%` MAE vs. baseline** on brand-new voices (95% CI `[5.916, 6.507]`) |

| Model / Split | Short (`1–10` words) | Medium (`11–20` words) | Long (`>20` words) |
| :--- | :---: | :---: | :---: |
| **Uni-GRU(64) — Random** | `4.9299` ($n=414$) | `5.6110` ($n=345$) | `10.4693` ($n=385$) |
| **Bi-LSTM(128) — Random** | `4.4875` ($n=414$) | **`4.3993`** ($n=345$) | `9.0243` ($n=385$) |
| **Proposed Bi-GRU(128) — Random** | **`3.9704`** ($n=414$) | `4.6069` ($n=345$) | **`8.7361`** ($n=385$) |
| **Proposed Bi-GRU(128) — Speaker-Disjoint** | `4.8472` ($n=656$) | `5.5202` ($n=486$) | `9.5333` ($n=369$) |

> *Note:* Every built-in therapy phrase (`2–8` words) and game prompt (`1–5` words) sits inside the **Short (`1–10` words)** regime where error is lowest (`3.97` words), while errors on `>20`-word audiobook sentences are driven by `34.10%` frame truncation at $T = 200$.

<p align="center">
  <img src="figures/fig4_ablation_and_bins.png" alt="Model Benchmark, Feature-Skew Ablation, and Utterance-Length Error Breakdown" width="95%"/>
</p>

---

### Table 4: Real Android 12 Mobile Device Performance, Phrase Grading & Usability

Tested on a physical mid-range **Android 12 smartphone (4 GB RAM)** and Pixel 6 (API 33) emulator:

| Test Category | Metric | Measured Result |
| :--- | :--- | ---: |
| **Functional & Cloud Verification** | Auth (6/6), Patient UI (8/8), Exercises (9/9), Therapist UI (7/7), Firestore CRUD & Streams (12/12) | **`100% Pass`** |
| **Lexical Phrase Grading (30 Attempts)** | *Common* & *Feelings* Phrases | **`85 – 87%`** |
| | *Sentence Builder* Phrases | **`81.7%`** |
| | *Tongue Twisters* Phrases | **`79.4%`** |
| | **Overall Mean Across All 30 Attempts** *(incl. Medical, Food & Drink, Sentence Chain)* | **`76.3%`** |
| | Noisy Room vs. Quiet Room Impact | `-10 to -15%` |
| **Mobile Runtime Performance** | Cold App Startup / Dashboard Load / Screen Transition | `2.8 s` / `1.2 s` / `0.3 s` |
| | Speech Recognizer Start Delay / Processing per Phrase | `0.5 s` / `1.5 s` |
| | Cloud Firestore Read / Write Latency | `0.8 s` / `0.6 s` |
| | Compiled Android APK Size | `~28 MB` |
| | RAM Usage (Idle / Active Speech Recognition) | `~120 MB` / `~160 MB` |
| | Battery Drain per 15-Minute Practice Session | `~3 – 4%` |
| **Formative Usability Pilot ($n = 5$)** | 3 Patients + 2 Therapists (Ages 20–45, 30-min task session) | **`4.2 / 5.0`** |

---

### Table 5: Comparison with Existing Post-Stroke Speech Therapy Systems

| System / Study | Platform & Study | Automated Speech Scoring | On-Device Edge AI | Therapist Alert Loop | Gamification | Key Limitation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Constant Therapy** *(Braley et al., 2021)* | Commercial app; virtual RCT ($n=32$) | Partial (task correctness) | No (cloud) | Yes (monitoring) | Moderate | Paid subscription; scoring unpublished |
| **Mobile VR App** *(Bu et al., 2022)* | Mobile VR; pilot ($n=17$) | Limited | No | Partial | High (VR) | VR headset barrier; small pilot |
| **VerbalizAPP** *(Ruiz Ares et al., 2025)* | Web/phone; cohort ($n=40$) | Rule / task based | No | Yes | Moderate | Single-center; no acoustic neural model |
| **Korean Dysarthria App** *(Kim et al., 2024)* | Mobile RCT protocol ($n=76$) | Guided exercises | No | Yes | Moderate | Korean only; protocol stage |
| **1D ResNet–BiLSTM** *(Ye et al., 2026)* | Offline server deep learning | Offline recognition | No (server) | No | No | No mobile app, therapist loop, or latency test |
| **This Work (Ours)** | **Open-source Flutter + Firebase** | **Yes (Fuzzy LCS + Bi-GRU)** | **Yes (Pure TFLite, `16.08 ms`)** | **Yes (Assignments + `<60%` Alerts)** | **Yes (3-tier games, streaks, 7 badges)** | Healthy `LibriTTS` acoustic proxy; `en_US` only; clinical trial pending |

---

## 📱 6. Mobile App Screenshots

### Core 4-Screen Patient & Therapist Workflow (Paper Fig. 5)

<p align="center">
  <img src="figures/fig5_app_workflow.png" alt="Implemented Mobile Application Workflow: Patient Dashboard, Phrase Practice, Picture Naming, Therapist Dashboard" width="95%"/>
</p>

### Full Application Screen Gallery (`APP SS/`)

<table>
  <tr>
    <td align="center"><b>1. Login</b><br><img src="APP%20SS/Correct%20Id%20Pass.jpeg" width="230"/></td>
    <td align="center"><b>2. Create Account</b><br><img src="APP%20SS/Create%20Account.jpeg" width="230"/></td>
    <td align="center"><b>3. Role Selection</b><br><img src="APP%20SS/Role%20Selection.jpeg" width="230"/></td>
  </tr>
  <tr>
    <td align="center"><b>4. Patient Dashboard</b><br><img src="APP%20SS/Patient%20Dashboard.jpeg" width="230"/></td>
    <td align="center"><b>5. Create Custom Session</b><br><img src="APP%20SS/Create%20Session.jpeg" width="230"/></td>
    <td align="center"><b>6. Phrase Practice (Graded)</b><br><img src="APP%20SS/Phrase%20Practice%20-Correct%20Speech.jpeg" width="230"/></td>
  </tr>
  <tr>
    <td align="center"><b>7. Word Repeat Game</b><br><img src="APP%20SS/Word%20Repeat.jpeg" width="230"/></td>
    <td align="center"><b>8. Picture Naming Game</b><br><img src="APP%20SS/Picture%20Naming.jpeg" width="230"/></td>
    <td align="center"><b>9. Multi-Phrase Session</b><br><img src="APP%20SS/Session%20Practice%20-Multiple%20Phrases%20%26%20Multiple%20Repetitions.jpeg" width="230"/></td>
  </tr>
  <tr>
    <td align="center"><b>10. Therapist Dashboard</b><br><img src="APP%20SS/Therapist%20Dashboard.jpeg" width="230"/></td>
    <td align="center"><b>11. Therapist Assignment Studio</b><br><img src="APP%20SS/Assignment.jpeg" width="230"/></td>
    <td align="center"><b>12. Assigned Exercises View</b><br><img src="APP%20SS/Assigned.jpeg" width="230"/></td>
  </tr>
</table>

> *21 additional screenshots (onboarding goals, invalid login validation, incorrect/no-speech grading states, tongue-twister grading, saved-session management, and patient detail charts) are available inside the [`APP SS/`](APP%20SS/) folder.*

---

## 🛠️ 7. Tech Stack & Cloud Firestore Database Design

### Software Stack (`pubspec.yaml`)
| Layer | Packages & Versions |
| :--- | :--- |
| **Mobile UI & Framework** | Flutter & Dart SDK `^3.9.2`, Material Design 3, `google_fonts ^6.2.1` (*Lexend*), `fl_chart ^0.70.2` |
| **Authentication & Cloud DB** | `firebase_core ^4.5.0`, `firebase_auth ^6.2.0`, `google_sign_in ^6.2.2`, `cloud_firestore ^6.1.3`, `firebase_storage ^13.1.0` |
| **Speech & Audio DSP** | `speech_to_text ^7.0.0` (`en_US`), `record ^6.2.0` (16 kHz mono WAV + live waveform), `flutter_tts ^4.2.0` (`0.4x` rate), `wav ^1.0.2` |
| **On-Device Edge AI** | `tflite_flutter ^0.12.1`, custom pure-Dart radix-2 Cooley–Tukey FFT + 128-Mel + DCT-II extractor (`lib/services/mfcc_extractor.dart`) |
| **Deep Learning Benchmark** | Python `3.12+`, TensorFlow `2.21.0`, `librosa`, `scikit-learn`, `scipy`, `pandas`, `matplotlib` |

### Cloud Firestore Collections (4 NoSQL Collections)
1. **`users`** — `uid`, `email`, `role` (`patient` | `therapist`), `firstName`, `lastName`, `age`, `specialization`, `clinic`, `primaryGoal`, `practiceFrequency`, `linkedTherapistId`, `linkedPatientIds`, `streakDays`, `totalWordsSpoken`.
2. **`exercise_results`** — `id`, `userId`, `sessionId`, `phraseExpected`, `phraseSpoken`, `clarityScore`, `accuracyScore`, `fluencyScore` (`-1.0` on fallback), `feedback`, `exerciseType`, `createdAt`.
3. **`assignments`** — `id`, `therapistId`, `patientId`, `category`, `phrases`, `notes`, `status` (`pending` $\rightarrow$ `in_progress` $\rightarrow$ `completed`), `createdAt`, `completedAt`.
4. **`saved_sessions`** — `id`, `userId`, `name`, `phrases`, `repetitions` (`1x` / `2x` / `3x` / `5x`), `createdAt`.

---

## 📂 8. Complete Repository Structure (App + Evaluation Scripts)

```text
Post-Stroke-Speech-Therapy/
├── lib/
│   ├── main.dart                                # App entry point, Firebase init & role routing
│   ├── models/                                  # Firestore data models (user, result, assignment, session)
│   ├── screens/
│   │   ├── auth_screen.dart                     # Email/Password & Google Sign-In
│   │   ├── role_selection_screen.dart           # Patient vs. Therapist role picker
│   │   ├── patient_dashboard.dart               # Streaks, 7-day chart, games & badges
│   │   ├── therapist_dashboard.dart             # Linked patients, <60% alerts & assignment studio
│   │   ├── exercises/                           # Phrase Practice, Word Repeat, Picture Naming, Custom Sessions
│   │   └── progress/                            # Daily report & historical progress tracker
│   ├── services/
│   │   ├── speech_grading_service.dart          # OEM-hardened STT + Fuzzy DP LCS + 60/40 Hybrid Fusion
│   │   ├── mfcc_extractor.dart                  # Pure-Dart 16 kHz FFT, 128-Mel filterbank & DCT-II
│   │   ├── fluency_model_service.dart           # On-device TFLite interpreter wrapper & fallback logic
│   │   ├── audio_service.dart                   # 16 kHz WAV recorder, live amplitude stream & 0.4x TTS
│   │   ├── firestore_service.dart               # Real-time streams, streaks & <60% therapist alert query
│   │   └── auth_service.dart                    # Firebase Auth & Google Sign-In service
│   └── utils/
│       ├── constants.dart                       # 56 phrases (7 categories), game items, 7 badges & feedback
│       └── app_theme.dart                       # Accessible Material 3 Lexend theme
├── assets/
│   ├── images/                                  # App icon & visual assets
│   └── models/final_wordcount_model.tflite      # Bundled TFLite acoustic model
├── figures/                                     # 300-DPI IEEE research paper figures (Fig. 1 – Fig. 5)
├── APP SS/                                      # 33 real Android application screenshots
├── Document/                                    # BSCS Final Year Project thesis documentation
├── source/raw_results/                          # Reproducible Research Paper Benchmark & Scripts
│   ├── colab_paper_eval.py                      # Cell 1: LibriTTS dev-clean 39-dim extraction & baseline training
│   ├── colab_cell2_continue.py                  # Cell 2: Zero-Flex pure-builtin TFLite export & 6-condition eval
│   ├── paper_eval_results.json                  # Complete verified metrics, latency & epoch histories
│   ├── paper_predictions_random.csv             # Per-utterance test predictions (N = 1,144, random split)
│   ├── paper_predictions_speaker_disjoint.csv   # Per-utterance test predictions (N = 1,511, 8 unseen speakers)
│   ├── statistical_tests.py                     # 10,000-resample 95% bootstrap CIs & paired Wilcoxon tests
│   ├── statistical_tests.json                   # Exact statistical significance & confidence interval outputs
│   ├── generate_figures.py                      # Generates all 5 publication-grade 300-DPI figures
│   └── check_latex.py                           # Automated LaTeX citation/equation consistency checker
├── firestore.rules                              # Cloud Firestore security rules
└── pubspec.yaml                                 # Flutter dependencies & asset declarations
```

---

## 🚀 9. Getting Started (Run the App & Reproduce All Paper Results)

### A. Run the Flutter Mobile App
1. **Prerequisites:** Flutter SDK (`^3.9.2`), Android Studio or VS Code, and an Android device (`Android 7.0+`, physical phone recommended for microphone & STT testing).
2. **Clone & Install:**
   ```bash
   git clone https://github.com/CodeWith-AR/Post-Stroke-Speech-Therapy.git
   cd Post-Stroke-Speech-Therapy
   flutter pub get
   ```
3. **Firebase Configuration:** Ensure your Firebase project has **Email/Password + Google Sign-In** and **Cloud Firestore** enabled (`google-services.json` inside `android/app/`).
4. **Launch on Device:**
   ```bash
   flutter run
   ```

### B. Reproduce the Deep Learning Benchmark & Statistical Tests
1. **Google Colab Training & Pure-Builtin TFLite Benchmark:**
   - Open Google Colab and run [`source/raw_results/colab_paper_eval.py`](source/raw_results/colab_paper_eval.py) followed by [`source/raw_results/colab_cell2_continue.py`](source/raw_results/colab_cell2_continue.py) (automatically downloads `LibriTTS dev-clean`, extracts 39-dim MFCC+$\Delta$+$\Delta\Delta$ features, trains all models with `SEED = 42`, exports zero-Flex `TFLITE_BUILTINS` flatbuffers, and outputs `paper_eval_results.json` + prediction CSVs).
2. **Re-run Bootstrap Confidence Intervals, Wilcoxon Tests & Figures Locally:**
   ```bash
   cd source/raw_results
   pip install numpy pandas scipy matplotlib pillow
   python statistical_tests.py
   python generate_figures.py
   ```

---

## ⚠️ 10. Honest Limitations & Future Roadmap

In the spirit of transparent, reproducible engineering research, we document every current limitation clearly alongside our roadmap:

| Current Limitation | Planned Next Step (Future Work) |
| :--- | :--- |
| **Healthy-Speech Proxy Dataset:** The Bi-GRU is trained on `LibriTTS dev-clean` (healthy read English) predicting word count as an utterance-density proxy, not clinician-scored stroke speech. | Fine-tune and validate against Speech-Language Pathologist ratings on pathological corpora (**TORGO**, **UASpeech**, and **AphasiaBank**). |
| **Mobile Train–Serve Feature Skew:** The current Dart `MfccExtractor` computes 13 static MFCCs (zero-padding channels `13..38`, which raises MAE by `+22.5%`), uses heuristic output scaling instead of $\mu_y, \sigma_y$, and `assets/models/` bundles the earlier Flex export (triggering graceful lexical fallback when Flex is absent). | Upgrade `mfcc_extractor.dart` to full **39-dim `librosa`-matched MFCC + $\Delta$ + $\Delta\Delta$**, embed exact $\mu_y, \sigma_y$ de-normalization, and bundle the **Pure-Builtin (`0` Flex ops) TFLite model**. |
| **English-Only (`en_US`) ASR:** Limits accessibility for non-English speakers in Pakistan and noisy rooms (`10–15%` drop). | Add **Urdu and regional-language** speech recognition and front-end noise suppression. |
| **Prototype Firestore Rules & Small Pilot ($n = 5$):** `firestore.rules` currently checks `request.auth != null`, and audio is not uploaded for therapist playback. | Enforce role- and document-ownership-scoped Firestore rules, add consented therapist audio playback, and run a **multi-week clinical trial** with post-stroke patients. |

---

## 👨‍💻 11. Authors, Academic Supervision & Citation

- **Muhammad Abdur Rehman** — `mailrehman90527300@gmail.com`
- **Muhammad Bilal** — `muhammadbilal999898@gmail.com`
- **Ahmad Waseem Paracha** — `ahmadparacha725@gmail.com`
- **Mr. Imran Javed** *(Supervisor)* — `imran.javed@numl.edu.pk`

**Department of Computer Science**  
**National University of Modern Languages (NUML), Rawalpindi, Pakistan**

### Citation (`BibTeX`)
If you use this codebase, hybrid grading pipeline, or benchmark scripts in your research, please cite:

```bibtex
@misc{rehman2026poststroke,
  author       = {Rehman, Muhammad Abdur and Bilal, Muhammad and Paracha, Ahmad Waseem and Javed, Imran},
  title        = {A Hybrid Edge-AI Mobile Telerehabilitation Framework for Post-Stroke Speech Therapy Combining Fuzzy {LCS} Grading and On-Device Bidirectional {GRU} Inference},
  institution  = {Department of Computer Science, National University of Modern Languages (NUML), Rawalpindi, Pakistan},
  year         = {2026},
  howpublished = {\url{https://github.com/CodeWith-AR/Post-Stroke-Speech-Therapy}}
}
```

---

## 📄 License

Developed for **academic, educational, and open research purposes** at the National University of Modern Languages (NUML), Rawalpindi.  
© 2026 Muhammad Abdur Rehman, Muhammad Bilal, Ahmad Waseem Paracha, and Imran Javed.
