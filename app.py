import streamlit as st
import torch
import soundfile as sf
import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from transformers import MusicgenForConditionalGeneration, AutoProcessor

# =========================
# PAGE CONFIG
# =========================
st.set_page_config("🎶 AI Music Studio", "🎧", layout="centered")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small",
        torch_dtype=torch.float32
    )
    model.eval()
    return processor, model

processor, model = load_model()

# =========================
# DATA
# =========================
GENRES = {
    "Pop": "catchy pop music",
    "EDM": "electronic dance music",
    "Rock": "electric guitar rock",
    "Jazz": "smooth jazz with saxophone",
    "Lo-fi": "chill lofi beats",    
    "Ambient": "calm ambient music"   
}

MOODS = {
    "Happy": "uplifting and cheerful music",
    "Sad": "emotional and slow music",
    "Energetic": "high energy fast-paced music",
    "Relaxed": "calm relaxing background music",
    "Dark": "dark cinematic moody music"
}

# =========================
# AUDIO EFFECTS
# =========================
def bass_boost(audio, gain):
    b, a = [1, -1], [1, -0.99]
    boosted = lfilter(b, a, audio)
    return np.clip(audio + gain * boosted, -1, 1)

def add_reverb(audio, decay):
    reverb = np.convolve(audio, np.ones(4000) * decay, mode="full")
    return np.clip(audio + reverb[:len(audio)], -1, 1)

# =========================
# MUSIC UTILS
# =========================
def sanitize_audio(audio):
    audio = np.asarray(audio).squeeze()
    audio = np.nan_to_num(audio)
    audio = np.clip(audio, -1.0, 1.0)
    return audio.astype(np.float32)

def generate_music(prompt, duration, bpm):
    inputs = processor(
        text=[f"{prompt}, tempo {bpm} BPM"],
        return_tensors="pt"
    )
    with torch.no_grad():
        audio = model.generate(**inputs, max_new_tokens=duration * 50)
    return audio[0].cpu().numpy()

def plot_waveform(audio):
    fig, ax = plt.subplots()
    ax.plot(audio)
    ax.set_title("Waveform")
    st.pyplot(fig)

# =========================
# SIDEBAR (GLOBAL SETTINGS)
# =========================
st.sidebar.header("🎛 Music Settings")

duration = st.sidebar.slider("⏱ Duration (sec)", 5, 15, 8)
bpm = st.sidebar.slider("🥁 BPM", 60, 180, 120)

bass = st.sidebar.slider("🔊 Bass Boost", 0.0, 2.0, 0.0)
reverb = st.sidebar.slider("🌊 Reverb", 0.0, 0.8, 0.0)

# =========================
# MAIN UI
# =========================
st.title("🎶 AI Music Generator & Remix Studio")

tab_genre, tab_mood, tab_remix = st.tabs(
    ["🎼 Genre", "🎭 Mood", "🎛 Remix Generator"]
)

prompt = None
uploaded_audio = None

# -------- TAB 1: GENRE --------
with tab_genre:
    st.subheader("🎼 Create Music by Genre")
    g1 = st.selectbox("Select a Genre", GENRES.keys())
    prompt = GENRES[g1]

# -------- TAB 2: MOOD --------
with tab_mood:
    st.subheader("🎭 Create Music by Mood")
    mood = st.selectbox("Select Mood", MOODS.keys())
    prompt = MOODS[mood]

# -------- TAB 3: REMIX --------
with tab_remix:
    st.subheader("🎛 Upload & Remix")
    uploaded_file = st.file_uploader("Upload Audio (wav/mp3)", type=["wav", "mp3"])
    if uploaded_file:
        uploaded_audio, _ = librosa.load(uploaded_file, sr=32000, mono=True)
        prompt = "remixed music with modern style"

# =========================
# GENERATE BUTTON
# =========================
if st.button("🚀 Generate Music"):
    if not prompt:
        st.warning("Please select a tab and options.")
    else:
        with st.spinner("🎵 Generating..."):
            generated = generate_music(prompt, duration, bpm)

            if uploaded_audio is not None:
                min_len = min(len(uploaded_audio), len(generated))
                generated = 0.5 * uploaded_audio[:min_len] + 0.5 * generated[:min_len]

            if bass > 0:
                generated = bass_boost(generated, bass)
            if reverb > 0:
                generated = add_reverb(generated, reverb)

            generated = sanitize_audio(generated)
            sf.write("output.wav", generated, 32000, subtype="PCM_16")

        st.success("✅ Music Generated!")
        st.audio("output.wav")
        

        with open("output.wav", "rb") as f:
            st.download_button("📥 Download", f, file_name="ai_music.wav")
        
        plot_waveform(generated)
st.divider()
st.caption("⚡ Copyright (c) Anoop 2026")
