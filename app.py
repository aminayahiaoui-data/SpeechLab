import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import librosa

from pathlib import Path
from io import BytesIO
from textwrap import dedent
from transformers import pipeline


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SpeechLab | Interactive ASR Workshop",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def render_html(content):
    st.html(dedent(content).strip())


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "page": "home",

    # Activity 1
    "a1_answers": [],
    "a1_submitted": False,
    "a1_attempt": 0,
    "a1_celebration_shown": False,
    "activity1_unlocked": False,

    # Activity 2
    "a2_answers": [],
    "a2_submitted": False,
    "a2_attempt": 0,
    "a2_celebration_shown": False,

    # Spectrogram parameters
    "a2_n_fft": 1024,
    "a2_hop_length": 256,
    "a2_win_length": 1024,

    # Activity 3
    "a3_architecture_checked": False,
    "a3_architecture_score": 0,
    "a3_architecture_attempt": 0,
    "a3_answers": [],
    "a3_submitted": False,
    "a3_attempt": 0,
    "a3_celebration_shown": False,

    # Activity 4
    "a4_human_transcript_1": "",
    "a4_human_transcript_2": "",
    "a4_whisper_transcript_1": "",
    "a4_whisper_transcript_2": "",
    "a4_completed": False,
    "a4_references_revealed": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# AUDIO FILES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

AUDIO_DIR = BASE_DIR / "audio_files"

# Activities 1 and 2
AUDIO_A_PATH = AUDIO_DIR / "audio_A.wav"
AUDIO_B_PATH = AUDIO_DIR / "audio_B.wav"

# Activity 4
ACTIVITY4_AUDIO_1 = AUDIO_DIR / "audio_noise.mp3"
ACTIVITY4_AUDIO_2 = AUDIO_DIR / "audio_clean.wav"

# Reference transcripts
REFERENCE_TEXT_1 = "You have completed the first ASR workshop lab. Great job!"
REFERENCE_TEXT_2 = "This is an amazing result."


@st.cache_data
def load_audio(file_path):

    audio, sr = sf.read(file_path)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    return audio, int(sr)


# Check Activity 1 and Activity 2 audio files
if not AUDIO_A_PATH.exists() or not AUDIO_B_PATH.exists():

    st.error(
        "Audio files not found. Please check that "
        "audio_A.wav and audio_B.wav are inside "
        "audio_files/prepared."
    )

    st.stop()


audio_a, sr_a = load_audio(str(AUDIO_A_PATH))
audio_b, sr_b = load_audio(str(AUDIO_B_PATH))

duration_a = len(audio_a) / sr_a
duration_b = len(audio_b) / sr_b

samples_a = len(audio_a)
samples_b = len(audio_b)


# ==================================================
# WHISPER MODEL
# ==================================================

@st.cache_resource
def load_whisper_model():

    model = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        device=-1
    )

    return model


def transcribe_audio(file_path):

    # Load and resample audio to 16 kHz
    audio, sr = librosa.load(
        str(file_path),
        sr=16000,
        mono=True
    )

    whisper_model = load_whisper_model()

    # Real Whisper inference
    result = whisper_model({
        "raw": audio.astype(np.float32),
        "sampling_rate": sr
    })

    return result["text"].strip()


# ==================================================
# AUDIO PLAYER
# ==================================================

def audio_wav_bytes(audio, sr):

    buffer = BytesIO()

    sf.write(
        buffer,
        audio,
        sr,
        format="WAV"
    )

    buffer.seek(0)

    return buffer.read()


# ==================================================
# WAVEFORM
# ==================================================

def create_waveform(audio, sr, title, color="#2563EB"):

    fig, ax = plt.subplots(figsize=(8, 2.7))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    step = max(1, len(audio) // 4000)

    time_axis = np.arange(
        0,
        len(audio),
        step
    ) / sr

    ax.plot(
        time_axis,
        audio[::step],
        linewidth=0.8,
        color=color
    )

    ax.set_title(
        title,
        color="#17324f",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel(
        "Time (seconds)",
        color="#52677d"
    )

    ax.set_ylabel(
        "Amplitude",
        color="#52677d"
    )

    ax.tick_params(colors="#52677d")

    ax.grid(
        True,
        alpha=0.2,
        linestyle="--"
    )

    for spine in ax.spines.values():
        spine.set_color("#d7e1ec")

    fig.tight_layout()

    return fig


# ==================================================
# SPECTROGRAM
# ==================================================

def create_spectrogram(
    audio,
    sr,
    n_fft=1024,
    hop_length=256,
    win_length=1024
):

    stft_result = librosa.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length
    )

    magnitude = np.abs(stft_result)

    spectrogram_db = librosa.amplitude_to_db(
        magnitude,
        ref=np.max
    )

    fig, ax = plt.subplots(figsize=(8, 3.5))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    duration = len(audio) / sr

    img = ax.imshow(
        spectrogram_db,
        origin="lower",
        aspect="auto",
        extent=[
            0,
            duration,
            0,
            sr / 2
        ],
        cmap="magma",
        vmin=-60,
        vmax=0
    )

    ax.set_title(
        "AUDIO B — SPECTROGRAM",
        color="#17324f",
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    ax.set_xlabel(
        "Time (seconds)",
        color="#52677d"
    )

    ax.set_ylabel(
        "Frequency (Hz)",
        color="#52677d"
    )

    ax.tick_params(colors="#52677d")

    for spine in ax.spines.values():
        spine.set_color("#d7e1ec")

    colorbar = fig.colorbar(
        img,
        ax=ax,
        pad=0.02
    )

    colorbar.set_label(
        "Energy (dB)",
        color="#52677d"
    )

    colorbar.ax.tick_params(
        colors="#52677d"
    )

    fig.tight_layout()

    return fig


# ==================================================
# CSS DESIGN
# ==================================================

render_html("""
<style>

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

.stApp {
    background:
        radial-gradient(circle at 15% 20%, #183b60 0%, transparent 35%),
        radial-gradient(circle at 85% 80%, #15375a 0%, transparent 35%),
        linear-gradient(135deg, #0b1d33, #102944 60%, #0b1d33);
    color: white;
}

.stMainBlockContainer,
.block-container,
section.main > div {
    max-width: 1500px !important;
    width: 94vw !important;
    padding-top: 2.5rem !important;
    padding-bottom: 3rem !important;
}

/* HEADER */

.header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 15px 10px 28px 10px;
    border-bottom: 1px solid rgba(255,255,255,0.13);
    margin-bottom: 65px;
}

.logo {
    color: white;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 3px;
}

.logo span { color: #55a6ff; }

.header-label {
    color: #8bbcff;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 600;
}

/* HOME */

.hero-card {
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.10),
        rgba(255,255,255,0.035)
    );
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 30px;
    padding: 75px 65px;
    min-height: 440px;
    box-shadow: 0 25px 70px rgba(0,0,0,0.18);
    backdrop-filter: blur(15px);
}

.badge {
    display: inline-block;
    background: rgba(55,145,255,0.13);
    border: 1px solid rgba(83,165,255,0.4);
    border-radius: 30px;
    padding: 12px 22px;
    color: #70b5ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 30px;
}

.main-title {
    font-size: 76px;
    font-weight: 900;
    letter-spacing: -3px;
    line-height: 1.1;
    color: #ffffff;
    margin: 0;
}

.main-title span { color: #55a6ff; }

.subtitle {
    color: #83baff;
    font-size: 22px;
    font-weight: 500;
    margin-top: 18px;
}

.accent-line {
    width: 65px;
    height: 5px;
    background: linear-gradient(90deg, #398bff, #75c5ff);
    border-radius: 10px;
    margin: 32px 0;
}

.description {
    color: #d4e2f2;
    font-size: 21px;
    line-height: 1.9;
}

.description strong {
    color: white;
    font-weight: 700;
}

.visual-card {
    height: 380px;
    width: 100%;
    border-radius: 28px;
    background: linear-gradient(
        145deg,
        rgba(58,137,220,0.20),
        rgba(255,255,255,0.045)
    );
    border: 1px solid rgba(115,180,255,0.25);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    box-shadow: 0 15px 40px rgba(0,0,0,0.12);
}

.mic-circle {
    width: 135px;
    height: 135px;
    border-radius: 50%;
    background: radial-gradient(circle, #367fc5, #173e69);
    border: 1px solid rgba(140,195,255,0.5);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 62px;
    box-shadow: 0 0 45px rgba(55,145,255,0.25);
}

.waveform {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 7px;
    height: 80px;
    margin-top: 25px;
}

.waveform span {
    display: block;
    width: 5px;
    border-radius: 5px;
    background: linear-gradient(#8bd1ff, #398bff);
    animation: wave 1s ease-in-out infinite alternate;
}

.waveform span:nth-child(1),
.waveform span:nth-child(13) { height: 15px; }

.waveform span:nth-child(2),
.waveform span:nth-child(12) { height: 28px; }

.waveform span:nth-child(3),
.waveform span:nth-child(11) { height: 42px; }

.waveform span:nth-child(4),
.waveform span:nth-child(10) { height: 25px; }

.waveform span:nth-child(5),
.waveform span:nth-child(9) { height: 55px; }

.waveform span:nth-child(6),
.waveform span:nth-child(8) { height: 38px; }

.waveform span:nth-child(7) { height: 65px; }

@keyframes wave {
    from { transform: scaleY(0.65); }
    to { transform: scaleY(1.15); }
}

.visual-caption {
    color: #91bde9;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 700;
    margin-top: 22px;
}

.footer-text {
    text-align: center;
    color: #77a7d8;
    font-size: 12px;
    letter-spacing: 2px;
    margin-top: 35px;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #2478df, #4da2f5);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 20px 35px;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 1px;
    min-height: 58px;
    box-shadow: 0 10px 25px rgba(30,120,230,0.25);
    transition: all 0.25s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(100deg, #398ff2, #66b4ff);
    transform: translateY(-3px);
    color: white;
    border: none;
}

/* ACTIVITIES */

.activity-top {
    text-align: center;
    margin-bottom: 25px;
}

.activity-number {
    color: #55a6ff;
    font-size: 13px;
    letter-spacing: 4px;
    font-weight: 800;
    margin-bottom: 12px;
}

.activity-heading {
    color: white;
    font-size: 45px;
    font-weight: 900;
    margin: 0;
}

.activity-description {
    color: #a9c9ed;
    font-size: 17px;
    margin-top: 10px;
}

.section-label {
    color: #67b5ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-top: 30px;
    margin-bottom: 15px;
}

.challenge-card {
    background: linear-gradient(
        135deg,
        rgba(40,120,210,0.17),
        rgba(255,255,255,0.045)
    );
    border: 1px solid rgba(100,170,255,0.25);
    border-radius: 24px;
    padding: 30px;
    margin-top: 20px;
}

.challenge-title {
    font-size: 25px;
    color: white;
    font-weight: 850;
}

.challenge-description {
    color: #a9c9ed;
    font-size: 15px;
    margin-top: 8px;
    line-height: 1.7;
}

.audio-card {
    background: linear-gradient(
        145deg,
        rgba(255,255,255,0.10),
        rgba(255,255,255,0.035)
    );
    border: 1px solid rgba(120,180,255,0.25);
    border-radius: 22px;
    padding: 24px;
    min-height: 115px;
}

.audio-card-title {
    color: white;
    font-size: 23px;
    font-weight: 850;
}

.audio-card-subtitle {
    color: #91bde9;
    font-size: 13px;
    margin-top: 5px;
}

.result-card {
    background: rgba(55,145,255,0.12);
    border: 1px solid rgba(100,180,255,0.35);
    border-radius: 22px;
    padding: 35px;
    text-align: center;
    margin-top: 25px;
}

.result-score {
    color: #67b5ff;
    font-size: 65px;
    font-weight: 900;
}

.result-message {
    color: white;
    font-size: 23px;
    font-weight: 800;
    margin-top: 10px;
}

.result-emoji {
    font-size: 42px;
    margin-bottom: 10px;
}

.stRadio label {
    color: #e3efff !important;
}

.stMarkdown p {
    color: #d4e2f2;
}

/* TEXT AREA — ACTIVITY 4 */

div[data-testid="stTextArea"] textarea {
    background-color: #ffffff !important;
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
    caret-color: #111827 !important;
    border: 1px solid #9bbce0 !important;
    border-radius: 10px !important;
}

div[data-testid="stTextArea"] textarea::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}

/* ARCHITECTURE BLOCKS */

.architecture-card {
    background: linear-gradient(
        145deg,
        rgba(255,255,255,0.10),
        rgba(255,255,255,0.035)
    );
    border: 1px solid rgba(120,180,255,0.25);
    border-radius: 22px;
    padding: 25px;
    text-align: center;
    margin-top: 15px;
}

.architecture-name {
    color: #70b5ff;
    font-size: 20px;
    font-weight: 900;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

.architecture-block {
    background: rgba(40,120,210,0.20);
    border: 1px solid rgba(100,170,255,0.40);
    border-radius: 12px;
    color: white;
    font-size: 15px;
    font-weight: 800;
    padding: 13px 10px;
    margin: 8px auto;
    max-width: 280px;
}

.architecture-arrow {
    color: #70b5ff;
    font-size: 23px;
    font-weight: 900;
    line-height: 1.1;
}

.missing-block {
    background: rgba(255,190,80,0.10);
    border: 2px dashed #eab75d;
    border-radius: 12px;
    color: #ffd58b;
    font-size: 15px;
    font-weight: 900;
    padding: 13px 10px;
    margin: 8px auto;
    max-width: 280px;
}

@media (max-width: 900px) {
    .main-title { font-size: 52px; }
    .hero-card { padding: 40px 30px; }
    .header { margin-bottom: 35px; }
    .visual-card { height: 300px; }
    .activity-heading { font-size: 35px; }
}

@media (max-width: 600px) {
    .main-title { font-size: 42px; }
    .subtitle { font-size: 17px; }
    .description { font-size: 17px; }
    .header-label { font-size: 8px; }
    .hero-card { padding: 30px 22px; }
}

</style>
""")


# ==================================================
# HEADER
# ==================================================

render_html("""
<div class="header">
    <div class="logo">🎙️ SPEECH<span>LAB</span></div>
    <div class="header-label">INTERACTIVE ASR WORKSHOP</div>
</div>
""")


# ==================================================
# HOME PAGE
# ==================================================

if st.session_state.page == "home":

    left, right = st.columns([1.2, 1], gap="large")

    with left:

        render_html("""
        <div class="hero-card">

            <div class="badge">
                ✦ &nbsp; WELCOME TO YOUR LEARNING EXPERIENCE
            </div>

            <h1 class="main-title">
                SPEECH<span>LAB</span>
            </h1>

            <div class="subtitle">
                Interactive Speech Recognition Workshop
            </div>

            <div class="accent-line"></div>

            <div class="description">
                Discover the world of
                <strong>Automatic Speech Recognition.</strong>
                <br><br>
                Listen. Explore. Understand.
            </div>

        </div>
        """)

    with right:

        render_html("""
        <div style="
            height: 440px;
            display:flex;
            align-items:center;
            justify-content:center;
        ">

            <div class="visual-card">

                <div class="mic-circle">🎙️</div>

                <div class="waveform">
                    <span></span><span></span><span></span>
                    <span></span><span></span><span></span>
                    <span></span><span></span><span></span>
                    <span></span><span></span><span></span>
                    <span></span>
                </div>

                <div class="visual-caption">
                    SOUND • SIGNAL • INTELLIGENCE
                </div>

            </div>

        </div>
        """)

    render_html("""
    <div class="footer-text">
        04 INTERACTIVE ACTIVITIES • ONE LEARNING JOURNEY
    </div>
    """)

    st.write("")
    st.write("")

    col1, col2, col3 = st.columns([1, 1, 1])

    with col2:

        if st.button(
            "START WORKSHOP  →",
            use_container_width=True
        ):

            st.session_state.page = "activity1"
            st.rerun()


# ==================================================
# ACTIVITY 1 — GUESS THE WAVEFORM
# ==================================================

elif st.session_state.page == "activity1":

    render_html("""
    <div class="activity-top">

        <div class="activity-number">ACTIVITY 01 / 04</div>

        <h1 class="activity-heading">
            Guess the Waveform
        </h1>

        <div class="activity-description">
            Listen carefully. Observe the signal.
            Discover how audio is represented.
        </div>

    </div>
    """)

    st.progress(25)

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🎧 PART 1 — LISTEN &amp; OBSERVE
        </div>

        <div class="challenge-description">
            Listen to the two voice recordings and compare their waveforms.
            Both recordings use the same sampling rate.
        </div>

    </div>
    """)

    col_a, col_b = st.columns(2, gap="large")

    with col_a:

        render_html("""
        <div class="audio-card">
            <div class="audio-card-title">AUDIO A</div>
            <div class="audio-card-subtitle">
                Voice recording · English
            </div>
        </div>
        """)

        st.audio(
            audio_wav_bytes(audio_a, sr_a),
            format="audio/wav"
        )

        fig = create_waveform(
            audio_a,
            sr_a,
            "AUDIO A — WAVEFORM"
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        render_html(f"""
        <div style="
            color:white;
            font-size:15px;
            margin:4px 0 22px 4px;
        ">
            <b>Duration:</b> {duration_a:.0f} seconds
        </div>
        """)

    with col_b:

        render_html("""
        <div class="audio-card">
            <div class="audio-card-title">AUDIO B</div>
            <div class="audio-card-subtitle">
                Voice recording · English
            </div>
        </div>
        """)

        st.audio(
            audio_wav_bytes(audio_b, sr_b),
            format="audio/wav"
        )

        fig = create_waveform(
            audio_b,
            sr_b,
            "AUDIO B — WAVEFORM",
            color="#159bb7"
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        render_html(f"""
        <div style="
            color:white;
            font-size:15px;
            margin:4px 0 22px 4px;
        ">
            <b>Duration:</b> {duration_b:.0f} seconds
        </div>
        """)

    st.info(
        "Remember: N = T × fs. "
        "The number of samples depends on duration and sampling rate."
    )

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🔍 PART 2 — THE INVESTIGATION
        </div>

        <div class="challenge-description">
            Answer all three questions, then submit your answers
            once to see your final score.
        </div>

    </div>
    """)

    questions = [

        {
            "question": (
                "1. Both recordings use the same sampling rate. "
                "Which audio contains more samples?"
            ),
            "options": [
                "Audio A",
                "Audio B",
                "Both contain the same number of samples"
            ],
            "answer": "Audio B"
        },

        {
            "question": (
                "2. Audio A lasts 2 seconds and uses a sampling "
                "rate of 16,000 Hz. How many samples does it contain?"
            ),
            "options": [
                "32,000 samples",
                "16,000 samples",
                "64,000 samples",
                "8,000 samples"
            ],
            "answer": "32,000 samples"
        },

        {
            "question": (
                "3. If the duration remains constant but the "
                "sampling rate doubles from 16 kHz to 32 kHz, "
                "what happens to the number of samples?"
            ),
            "options": [
                "The number of samples remains unchanged",
                "The number of samples doubles",
                "The number of samples is divided by two",
                "The number of samples becomes four times larger"
            ],
            "answer": "The number of samples doubles"
        }

    ]

    if not st.session_state.a1_submitted:

        with st.form(
            f"waveform_quiz_{st.session_state.a1_attempt}"
        ):

            answers = []

            for i, q in enumerate(questions):

                st.markdown(f"**{q['question']}**")

                choice = st.radio(
                    "Choose your answer:",
                    q["options"],
                    index=None,
                    key=(
                        f"a1_answer_"
                        f"{st.session_state.a1_attempt}_{i}"
                    )
                )

                answers.append(choice)

                if i < 2:
                    st.divider()

            submitted = st.form_submit_button(
                "SUBMIT ALL ANSWERS",
                use_container_width=True
            )

        if submitted:

            if any(answer is None for answer in answers):

                st.warning(
                    "Please answer all three questions before submitting."
                )

            else:

                st.session_state.a1_answers = answers
                st.session_state.a1_submitted = True
                st.session_state.a1_celebration_shown = False

                st.rerun()

    if st.session_state.a1_submitted:

        score = sum(
            answer == q["answer"]
            for answer, q in zip(
                st.session_state.a1_answers,
                questions
            )
        )

        if score == 3:

            emoji = "🏆🎉✨"
            message = "PERFECT SCORE! Outstanding work!"
            reaction = "balloons"

        elif score == 2:

            emoji = "👏🎉"
            message = "Great job! Well done!"
            reaction = "snow"

        elif score == 1:

            emoji = "💪🙂"
            message = "Good effort! Keep learning!"
            reaction = "none"

        else:

            emoji = "💙🌱"
            message = "Don't give up! You can do better!"
            reaction = "none"

        if not st.session_state.a1_celebration_shown:

            if reaction == "balloons":
                st.balloons()

            elif reaction == "snow":
                st.snow()

            st.session_state.a1_celebration_shown = True

        render_html(f"""
        <div class="result-card">

            <div class="result-emoji">
                {emoji}
            </div>

            <div class="result-score">
                {score}/3
            </div>

            <div class="result-message">
                {message}
            </div>

        </div>
        """)

        if score >= 2:

            st.session_state.activity1_unlocked = True

            if st.button(
                "NEXT ACTIVITY →",
                use_container_width=True
            ):

                st.session_state.page = "activity2"
                st.rerun()

        else:

            if st.button(
                "TRY AGAIN ↻",
                use_container_width=True
            ):

                st.session_state.a1_answers = []
                st.session_state.a1_submitted = False
                st.session_state.a1_celebration_shown = False
                st.session_state.a1_attempt += 1

                st.rerun()

    st.write("")

    if st.button("← BACK TO HOME"):

        st.session_state.page = "home"
        st.rerun()


# ==================================================
# ACTIVITY 2 — READ THE SPECTROGRAM
# ==================================================

elif st.session_state.page == "activity2":

    render_html("""
    <div class="activity-top">

        <div class="activity-number">ACTIVITY 02 / 04</div>

        <h1 class="activity-heading">
            Read the Spectrogram
        </h1>

        <div class="activity-description">
            Discover how sound becomes a visual representation
            of frequency over time.
        </div>

    </div>
    """)

    st.progress(50)

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🎧 PART 1 — LISTEN &amp; VISUALIZE
        </div>

        <div class="challenge-description">
            Listen to Audio B and explore two different ways
            to represent the same sound.
        </div>

    </div>
    """)

    render_html("""
    <div class="audio-card">
        <div class="audio-card-title">AUDIO B</div>
        <div class="audio-card-subtitle">
            Voice recording · 5 seconds · 16,000 Hz
        </div>
    </div>
    """)

    st.audio(
        audio_wav_bytes(audio_b, sr_b),
        format="audio/wav"
    )

    col_wave, col_spec = st.columns(2, gap="large")

    with col_wave:

        fig = create_waveform(
            audio_b,
            sr_b,
            "WAVEFORM",
            color="#2563EB"
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_spec:

        fig = create_spectrogram(
            audio_b,
            sr_b,
            n_fft=st.session_state.a2_n_fft,
            hop_length=st.session_state.a2_hop_length,
            win_length=st.session_state.a2_win_length
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            💡 HOW TO READ IT
        </div>

        <div class="challenge-description">
            <b>Horizontal axis:</b> Time<br>
            <b>Vertical axis:</b> Frequency<br>
            <b>Colors:</b> Signal energy — brighter regions indicate
            stronger energy.
        </div>

    </div>
    """)

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🔬 PART 2 — EXPLORE THE SPECTROGRAM
        </div>

        <div class="challenge-description">
            Change the analysis parameters and observe how
            the spectrogram representation changes.
        </div>

    </div>
    """)

    with st.form("spectrogram_parameters_form"):

        st.markdown("**1. N_FFT — Frequency analysis size**")

        n_fft_options = [256, 512, 1024, 2048]

        selected_n_fft = st.selectbox(
            "Select N_FFT:",
            n_fft_options,
            index=n_fft_options.index(
                st.session_state.a2_n_fft
            )
        )

        st.markdown("**2. Hop Length — Distance between frames**")

        selected_hop = st.select_slider(
            "Select Hop Length:",
            options=[64, 128, 256, 512],
            value=st.session_state.a2_hop_length
        )

        st.markdown("**3. Window Length — Analysis window size**")

        available_win_lengths = [
            value
            for value in [256, 512, 1024, 2048]
            if value <= selected_n_fft
        ]

        current_win_length = st.session_state.a2_win_length

        if current_win_length not in available_win_lengths:
            current_win_length = selected_n_fft

        selected_win_length = st.selectbox(
            "Select Window Length:",
            available_win_lengths,
            index=available_win_lengths.index(
                current_win_length
            )
        )

        update_spectrogram = st.form_submit_button(
            "UPDATE SPECTROGRAM",
            use_container_width=True
        )

    if update_spectrogram:

        st.session_state.a2_n_fft = selected_n_fft
        st.session_state.a2_hop_length = selected_hop
        st.session_state.a2_win_length = selected_win_length

        st.rerun()

    st.info(
        "Try changing one parameter at a time. "
        "Observe how the visual representation changes."
    )

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🧠 PART 3 — QUICK CHALLENGE
        </div>

        <div class="challenge-description">
            Test your understanding of spectrograms.
            Answer all three questions and submit your answers.
        </div>

    </div>
    """)

    a2_questions = [

        {
            "question": (
                "1. A spectrogram shows a sound moving "
                "from low to high frequencies. What is happening?"
            ),
            "options": [
                "The pitch is increasing.",
                "The volume is increasing.",
                "The duration is increasing."
            ],
            "answer": "The pitch is increasing."
        },

        {
            "question": (
                "2. What happens when we decrease the hop length?"
            ),
            "options": [
                "More time frames are displayed.",
                "The audio becomes louder.",
                "The frequency range increases."
            ],
            "answer": "More time frames are displayed."
        },

        {
            "question": (
                "3. What does a brighter region generally indicate?"
            ),
            "options": [
                "Higher signal energy.",
                "Lower sampling rate.",
                "Longer audio duration."
            ],
            "answer": "Higher signal energy."
        }

    ]

    if not st.session_state.a2_submitted:

        with st.form(
            f"spectrogram_quiz_{st.session_state.a2_attempt}"
        ):

            a2_answers = []

            for i, q in enumerate(a2_questions):

                st.markdown(f"**{q['question']}**")

                choice = st.radio(
                    "Choose your answer:",
                    q["options"],
                    index=None,
                    key=(
                        f"a2_answer_"
                        f"{st.session_state.a2_attempt}_{i}"
                    )
                )

                a2_answers.append(choice)

                if i < 2:
                    st.divider()

            a2_submitted = st.form_submit_button(
                "SUBMIT ALL ANSWERS",
                use_container_width=True
            )

        if a2_submitted:

            if any(answer is None for answer in a2_answers):

                st.warning(
                    "Please answer all three questions before submitting."
                )

            else:

                st.session_state.a2_answers = a2_answers
                st.session_state.a2_submitted = True
                st.session_state.a2_celebration_shown = False

                st.rerun()

    if st.session_state.a2_submitted:

        score_a2 = sum(
            answer == q["answer"]
            for answer, q in zip(
                st.session_state.a2_answers,
                a2_questions
            )
        )

        if score_a2 == 3:

            emoji_a2 = "🏆🎉✨"
            message_a2 = "PERFECT SCORE! Spectrogram expert!"
            reaction_a2 = "balloons"

        elif score_a2 == 2:

            emoji_a2 = "👏🎉"
            message_a2 = "Great job! Well done!"
            reaction_a2 = "snow"

        elif score_a2 == 1:

            emoji_a2 = "💪🙂"
            message_a2 = "Good effort! Keep learning!"
            reaction_a2 = "none"

        else:

            emoji_a2 = "💙🌱"
            message_a2 = "Don't give up! You can do better!"
            reaction_a2 = "none"

        if not st.session_state.a2_celebration_shown:

            if reaction_a2 == "balloons":
                st.balloons()

            elif reaction_a2 == "snow":
                st.snow()

            st.session_state.a2_celebration_shown = True

        render_html(f"""
        <div class="result-card">

            <div class="result-emoji">
                {emoji_a2}
            </div>

            <div class="result-score">
                {score_a2}/3
            </div>

            <div class="result-message">
                {message_a2}
            </div>

        </div>
        """)

        if score_a2 < 2:

            if st.button(
                "TRY AGAIN ↻",
                use_container_width=True
            ):

                st.session_state.a2_answers = []
                st.session_state.a2_submitted = False
                st.session_state.a2_celebration_shown = False
                st.session_state.a2_attempt += 1

                st.rerun()

        else:

            st.success("Activity 2 completed! 🎉")

            if st.button(
                "NEXT ACTIVITY →",
                use_container_width=True
            ):

                st.session_state.page = "activity3"
                st.rerun()

    st.write("")

    if st.button("← BACK TO ACTIVITY 1"):

        st.session_state.page = "activity1"
        st.rerun()


# ==================================================
# ACTIVITY 3 — ASR ARCHITECTURE EXPLORER
# ==================================================

elif st.session_state.page == "activity3":

    render_html("""
    <div class="activity-top">

        <div class="activity-number">ACTIVITY 03 / 04</div>

        <h1 class="activity-heading">
            ASR Architecture Explorer
        </h1>

        <div class="activity-description">
            Discover how Whisper and Wav2Vec2 process audio
            through their architectures.
        </div>

    </div>
    """)

    st.progress(75)

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🧩 PART 1 — COMPLETE THE ARCHITECTURES
        </div>

        <div class="challenge-description">
            Two ASR architectures are presented below.
            Each one has one missing component.
            Observe the blocks and write the missing component.
        </div>

    </div>
    """)

    col_whisper, col_wav2vec = st.columns(2, gap="large")

    with col_whisper:

        render_html("""
        <div class="architecture-card">

            <div class="architecture-name">
                ARCHITECTURE A — WHISPER
            </div>

            <div class="architecture-block">AUDIO</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">LOG-MEL SPECTROGRAM</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">ENCODER</div>
            <div class="architecture-arrow">↓</div>
            <div class="missing-block">? MISSING COMPONENT ?</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">RECOGNIZED TEXT</div>

        </div>
        """)

        whisper_answer = st.text_input(
            "Write the missing component:",
            placeholder="Your answer...",
            key=(
                f"a3_whisper_"
                f"{st.session_state.a3_architecture_attempt}"
            )
        )

    with col_wav2vec:

        render_html("""
        <div class="architecture-card">

            <div class="architecture-name">
                ARCHITECTURE B — WAV2VEC2
            </div>

            <div class="architecture-block">RAW AUDIO</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">CNN FEATURE ENCODER</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">TRANSFORMER</div>
            <div class="architecture-arrow">↓</div>
            <div class="missing-block">? MISSING COMPONENT ?</div>
            <div class="architecture-arrow">↓</div>
            <div class="architecture-block">RECOGNIZED TEXT</div>

        </div>
        """)

        wav2vec_answer = st.text_input(
            "Write the missing component:",
            placeholder="Your answer...",
            key=(
                f"a3_wav2vec_"
                f"{st.session_state.a3_architecture_attempt}"
            )
        )

    st.write("")

    if not st.session_state.a3_architecture_checked:

        if st.button(
            "CHECK ARCHITECTURES",
            use_container_width=True
        ):

            if not whisper_answer.strip() or not wav2vec_answer.strip():

                st.warning(
                    "Please complete both architectures before checking."
                )

            else:

                normalized_whisper = (
                    whisper_answer.strip().lower().replace(" ", "")
                )

                normalized_wav2vec = (
                    wav2vec_answer.strip().lower().replace(" ", "")
                )

                score_architecture = 0

                if normalized_whisper == "decoder":
                    score_architecture += 1

                if normalized_wav2vec == "ctc":
                    score_architecture += 1

                st.session_state.a3_architecture_score = (
                    score_architecture
                )

                st.session_state.a3_architecture_checked = True

                st.rerun()

    if st.session_state.a3_architecture_checked:

        architecture_score = st.session_state.a3_architecture_score

        if architecture_score == 2:

            arch_emoji = "🏆🎉"
            arch_message = "Excellent! Both architectures are correct!"

        elif architecture_score == 1:

            arch_emoji = "👏"
            arch_message = "Good effort! One architecture is correct."

        else:

            arch_emoji = "💪"
            arch_message = "Keep trying! You can do it!"

        render_html(f"""
        <div class="result-card">

            <div class="result-emoji">
                {arch_emoji}
            </div>

            <div class="result-score">
                {architecture_score}/2
            </div>

            <div class="result-message">
                {arch_message}
            </div>

        </div>
        """)

        st.success(
            "Architecture challenge completed! "
            "Continue to the Quick Challenge."
        )

        render_html("""
        <div class="challenge-card">

            <div class="challenge-title">
                🧠 PART 2 — QUICK CHALLENGE
            </div>

            <div class="challenge-description">
                Now compare Whisper and Wav2Vec2.
                Answer these three questions to test your understanding.
            </div>

        </div>
        """)

        a3_questions = [

            {
                "question": (
                    "1. Which architecture uses an Encoder and a Decoder?"
                ),
                "options": [
                    "Whisper",
                    "Wav2Vec2",
                    "Both",
                    "Neither"
                ],
                "answer": "Whisper"
            },

            {
                "question": (
                    "2. Which model uses CTC in its classical "
                    "ASR architecture?"
                ),
                "options": [
                    "Whisper",
                    "Wav2Vec2",
                    "Both",
                    "Neither"
                ],
                "answer": "Wav2Vec2"
            },

            {
                "question": (
                    "3. Which model processes a Log-Mel Spectrogram "
                    "as its input representation?"
                ),
                "options": [
                    "Whisper",
                    "Wav2Vec2",
                    "Both",
                    "Neither"
                ],
                "answer": "Whisper"
            }

        ]

        if not st.session_state.a3_submitted:

            with st.form(
                f"architecture_quiz_{st.session_state.a3_attempt}"
            ):

                a3_answers = []

                for i, q in enumerate(a3_questions):

                    st.markdown(f"**{q['question']}**")

                    choice = st.radio(
                        "Choose your answer:",
                        q["options"],
                        index=None,
                        key=(
                            f"a3_answer_"
                            f"{st.session_state.a3_attempt}_{i}"
                        )
                    )

                    a3_answers.append(choice)

                    if i < 2:
                        st.divider()

                a3_submitted = st.form_submit_button(
                    "SUBMIT ALL ANSWERS",
                    use_container_width=True
                )

            if a3_submitted:

                if any(answer is None for answer in a3_answers):

                    st.warning(
                        "Please answer all three questions before submitting."
                    )

                else:

                    st.session_state.a3_answers = a3_answers
                    st.session_state.a3_submitted = True
                    st.session_state.a3_celebration_shown = False

                    st.rerun()

        if st.session_state.a3_submitted:

            quiz_score = sum(
                answer == q["answer"]
                for answer, q in zip(
                    st.session_state.a3_answers,
                    a3_questions
                )
            )

            total_score = architecture_score + quiz_score

            if total_score == 5:

                final_emoji = "🏆🎉✨"
                final_message = "PERFECT SCORE! ASR Architecture Expert!"
                reaction = "balloons"

            elif total_score >= 4:

                final_emoji = "👏🎉"
                final_message = (
                    "Excellent work! You understand the architectures!"
                )

                reaction = "snow"

            elif total_score >= 3:

                final_emoji = "💪🙂"
                final_message = "Good job! Keep exploring ASR!"

                reaction = "none"

            else:

                final_emoji = "💙🌱"
                final_message = "Keep learning! You are making progress!"

                reaction = "none"

            if not st.session_state.a3_celebration_shown:

                if reaction == "balloons":
                    st.balloons()

                elif reaction == "snow":
                    st.snow()

                st.session_state.a3_celebration_shown = True

            render_html(f"""
            <div class="result-card">

                <div class="result-emoji">
                    {final_emoji}
                </div>

                <div class="result-score">
                    {total_score}/5
                </div>

                <div class="result-message">
                    {final_message}
                </div>

            </div>
            """)

            st.success(
                f"Architecture challenge: {architecture_score}/2 "
                f"· Quick Challenge: {quiz_score}/3"
            )

            if total_score >= 3:

                st.success("Activity 3 completed! 🎉")

                if st.button(
                    "NEXT ACTIVITY →",
                    use_container_width=True
                ):

                    st.session_state.page = "activity4"
                    st.rerun()

            if st.button(
                "TRY ACTIVITY AGAIN ↻",
                use_container_width=True
            ):

                st.session_state.a3_architecture_checked = False
                st.session_state.a3_architecture_score = 0
                st.session_state.a3_architecture_attempt += 1

                st.session_state.a3_answers = []
                st.session_state.a3_submitted = False
                st.session_state.a3_attempt += 1
                st.session_state.a3_celebration_shown = False

                st.rerun()

    st.write("")

    if st.button("← BACK TO ACTIVITY 2"):

        st.session_state.page = "activity2"
        st.rerun()


# ==================================================
# ACTIVITY 4 — HUMAN VS AI
# ==================================================

elif st.session_state.page == "activity4":

    render_html("""
    <div class="activity-top">

        <div class="activity-number">ACTIVITY 04 / 04</div>

        <h1 class="activity-heading">
            Human vs AI
        </h1>

        <div class="activity-description">
            Listen to two recordings, write your own transcriptions,
            and compare them with Whisper.
        </div>

    </div>
    """)

    st.progress(100)

    # Check that both Activity 4 audio files exist
    if not ACTIVITY4_AUDIO_1.exists():

        st.error(
            "Audio 1 was not found. Please check that "
            "audio_noise.mp3 is inside audio_files."
        )

        st.stop()

    if not ACTIVITY4_AUDIO_2.exists():

        st.error(
            "Audio 2 was not found. Please check that "
            "audio_clean.wav is inside audio_files."
        )

        st.stop()

    # --------------------------------------------------
    # PART 1 — LISTEN AND WRITE
    # --------------------------------------------------

    render_html("""
    <div class="challenge-card">

        <div class="challenge-title">
            🎧 PART 1 — LISTEN &amp; TRANSCRIBE
        </div>

        <div class="challenge-description">
            Listen carefully to each recording.
            Write exactly what you hear in the corresponding text area.
            Try to do it without using an automatic transcription tool.
        </div>

    </div>
    """)

    col_audio_1, col_audio_2 = st.columns(2, gap="large")

    with col_audio_1:

        render_html("""
        <div class="audio-card">
            <div class="audio-card-title">AUDIO 1</div>
            <div class="audio-card-subtitle">
                English voice recording
            </div>
        </div>
        """)

        # Audio 1 is MP3
        st.audio(
            str(ACTIVITY4_AUDIO_1),
            format="audio/mp3"
        )

    with col_audio_2:

        render_html("""
        <div class="audio-card">
            <div class="audio-card-title">AUDIO 2</div>
            <div class="audio-card-subtitle">
                English voice recording
            </div>
        </div>
        """)

        # Audio 2 is WAV
        st.audio(
            str(ACTIVITY4_AUDIO_2),
            format="audio/wav"
        )

    st.write("")

    if not st.session_state.a4_completed:

        with st.form("activity4_human_transcriptions"):

            st.markdown("### ✍️ Your transcription — Audio 1")

            human_text_1 = st.text_area(
                "Write what you hear in Audio 1:",
                value=st.session_state.a4_human_transcript_1,
                placeholder="Type your transcription here...",
                height=100,
                key="a4_input_text_1"
            )

            st.divider()

            st.markdown("### ✍️ Your transcription — Audio 2")

            human_text_2 = st.text_area(
                "Write what you hear in Audio 2:",
                value=st.session_state.a4_human_transcript_2,
                placeholder="Type your transcription here...",
                height=100,
                key="a4_input_text_2"
            )

            run_whisper = st.form_submit_button(
                "🤖 RUN WHISPER ON BOTH AUDIOS",
                use_container_width=True
            )

        if run_whisper:

            if not human_text_1.strip() or not human_text_2.strip():

                st.warning(
                    "Please write a transcription for both audios first."
                )

            else:

                st.session_state.a4_human_transcript_1 = (
                    human_text_1.strip()
                )

                st.session_state.a4_human_transcript_2 = (
                    human_text_2.strip()
                )

                with st.spinner(
                    "Whisper is processing both recordings... "
                    "This may take a moment."
                ):

                    try:

                        # Transcribe Audio 1 independently
                        whisper_text_1 = transcribe_audio(
                            ACTIVITY4_AUDIO_1
                        )

                        # Transcribe Audio 2 independently
                        whisper_text_2 = transcribe_audio(
                            ACTIVITY4_AUDIO_2
                        )

                        # Save Whisper results
                        st.session_state.a4_whisper_transcript_1 = (
                            whisper_text_1
                        )

                        st.session_state.a4_whisper_transcript_2 = (
                            whisper_text_2
                        )

                        st.session_state.a4_completed = True
                        st.session_state.a4_references_revealed = False

                        st.rerun()

                    except Exception as error:

                        st.error(
                            "An error occurred while running Whisper."
                        )

                        st.exception(error)

    # --------------------------------------------------
    # PART 2 — HUMAN VS WHISPER
    # --------------------------------------------------

    if st.session_state.a4_completed:

        render_html("""
        <div class="challenge-card">

            <div class="challenge-title">
                🤖 PART 2 — HUMAN VS WHISPER
            </div>

            <div class="challenge-description">
                Compare your transcriptions with the automatic
                transcriptions generated by Whisper.
            </div>

        </div>
        """)

        # ----------------------------------------------
        # AUDIO 1 COMPARISON
        # ----------------------------------------------

        st.markdown("### 🎧 AUDIO 1")

        col_human_1, col_ai_1 = st.columns(2, gap="large")

        with col_human_1:

            render_html("""
            <div class="audio-card">
                <div class="audio-card-title">👤 HUMAN</div>
                <div class="audio-card-subtitle">
                    Your transcription
                </div>
            </div>
            """)

            st.info(
                st.session_state.a4_human_transcript_1
            )

        with col_ai_1:

            render_html("""
            <div class="audio-card">
                <div class="audio-card-title">🤖 WHISPER AI</div>
                <div class="audio-card-subtitle">
                    Automatic transcription
                </div>
            </div>
            """)

            st.info(
                st.session_state.a4_whisper_transcript_1
            )

        st.divider()

        # ----------------------------------------------
        # AUDIO 2 COMPARISON
        # ----------------------------------------------

        st.markdown("### 🎧 AUDIO 2")

        col_human_2, col_ai_2 = st.columns(2, gap="large")

        with col_human_2:

            render_html("""
            <div class="audio-card">
                <div class="audio-card-title">👤 HUMAN</div>
                <div class="audio-card-subtitle">
                    Your transcription
                </div>
            </div>
            """)

            st.info(
                st.session_state.a4_human_transcript_2
            )

        with col_ai_2:

            render_html("""
            <div class="audio-card">
                <div class="audio-card-title">🤖 WHISPER AI</div>
                <div class="audio-card-subtitle">
                    Automatic transcription
                </div>
            </div>
            """)

            st.info(
                st.session_state.a4_whisper_transcript_2
            )

        # --------------------------------------------------
        # PART 3 — REVEAL CORRECT TRANSCRIPTS
        # --------------------------------------------------

        render_html("""
        <div class="challenge-card">

            <div class="challenge-title">
                🔎 PART 3 — REVEAL THE CORRECT TRANSCRIPTS
            </div>

            <div class="challenge-description">
                Reveal the reference sentences and discover
                the correct transcription for each recording.
            </div>

        </div>
        """)

        if not st.session_state.a4_references_revealed:

            if st.button(
                "REVEAL CORRECT TRANSCRIPTS",
                use_container_width=True
            ):

                st.session_state.a4_references_revealed = True
                st.rerun()

        if st.session_state.a4_references_revealed:

            col_ref_1, col_ref_2 = st.columns(2, gap="large")

            with col_ref_1:

                render_html("""
                <div class="audio-card">
                    <div class="audio-card-title">AUDIO 1</div>
                    <div class="audio-card-subtitle">
                        Correct reference transcription
                    </div>
                </div>
                """)

                st.success(REFERENCE_TEXT_1)

            with col_ref_2:

                render_html("""
                <div class="audio-card">
                    <div class="audio-card-title">AUDIO 2</div>
                    <div class="audio-card-subtitle">
                        Correct reference transcription
                    </div>
                </div>
                """)

                st.success(REFERENCE_TEXT_2)

            # --------------------------------------------------
            # COMPLETION
            # --------------------------------------------------

            st.success(
                "You have completed all four SpeechLab activities! "
                "Congratulations! 🎉"
            )

            if st.button(
                "START ACTIVITY AGAIN ↻",
                use_container_width=True
            ):

                # Reset human transcriptions
                st.session_state.a4_human_transcript_1 = ""
                st.session_state.a4_human_transcript_2 = ""

                # Reset Whisper transcriptions
                st.session_state.a4_whisper_transcript_1 = ""
                st.session_state.a4_whisper_transcript_2 = ""

                # Reset completion and reference states
                st.session_state.a4_completed = False
                st.session_state.a4_references_revealed = False

                # Clear text-area widget values
                st.session_state.pop("a4_input_text_1", None)
                st.session_state.pop("a4_input_text_2", None)

                st.rerun()

    st.write("")

    if st.button("← BACK TO ACTIVITY 3"):

        st.session_state.page = "activity3"
        st.rerun()