import streamlit as st
import pandas as pd
import numpy as np
import librosa
import tensorflow as tf
import tempfile

# Define the emotion mapping dictionary
emotion_map = {
    1: 'sad',
    2: 'angry',
    3: 'disgust',
    4: 'fear',
    5: 'happy',
    6: 'neutral'
}

# Load your trained model
model = tf.keras.models.load_model("total_model.h5")

# Load the Spotify dataset
@st.cache_data
def load_dataset():
    return pd.read_csv("mood_mapped_dataset.csv")  # Your dataset path

# Feature extraction
def extract_features(file_path, max_pad_len=58):
    audio, sample_rate = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfcc = mfcc[0, :]

    if mfcc.shape[0] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, pad_width=(0, pad_width), mode='constant')
    else:
        mfcc = mfcc[:max_pad_len]

    return mfcc.reshape(1, max_pad_len, 1)

# Streamlit UI
st.set_page_config(page_title="Spotify Mood Recommender", layout="wide")
st.title("🎵 Mood-based Spotify Song Recommender")
st.write("Upload an audio file to detect emotion and get song recommendations.")

uploaded_file = st.file_uploader("Upload an audio file", type=["mp3", "wav", "m4a"])

if uploaded_file:
    # Temp save
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Predict emotion
    features = extract_features(tmp_path)
    prediction = model.predict(features)
    predicted_index = np.argmax(prediction, axis=1)[0] + 1
    predicted_emotion = emotion_map[predicted_index]

    

    # Filter songs
    df = load_dataset()
    filtered = df[df["mood"].str.lower() == predicted_emotion.lower()]

    if not filtered.empty:
        top_songs = filtered.sort_values(by=["valence", "danceability", "energy"], ascending=False).head(10)
        st.subheader(f"🎶 Top 10 Songs for: {predicted_emotion.capitalize()}")

        # Layout in 2 columns
        cols = st.columns(2)
        for i, (_, row) in enumerate(top_songs.iterrows()):
            with cols[i % 2]:
                minutes = int(row['duration_ms'] / 60000)
                seconds = int((row['duration_ms'] % 60000) / 1000)
                st.markdown(f"""
                <div style="border:1px solid #ddd; border-radius:10px; padding:10px; margin-bottom:10px; font-size:14px;">
                    <b>🎵 ID:</b> <code>{row['id']}</code><br>
                    <b>🎤 Artist(s):</b> {row['artists']}<br>
                    <b>🕒 Duration:</b> {minutes} min {seconds} sec<br>
                    <a href="https://open.spotify.com/track/{row['id']}" target="_blank">🔗 Listen on Spotify</a>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.warning(f"No songs found for mood '{predicted_emotion}'. Try a different audio.")
