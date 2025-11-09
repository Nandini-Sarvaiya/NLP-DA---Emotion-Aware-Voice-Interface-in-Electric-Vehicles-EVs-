import pickle
import numpy as np
import librosa
import os

# Load model, scaler, encoder
MODEL_PATH = "data/svm_model.pkl"
SCALER_PATH = "data/scaler.pkl"
ENCODER_PATH = "data/label_encoder.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)
with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

# Extract MFCCs
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return mfcc_mean.reshape(1, -1)

# Emotion-based EV behavior
def ev_response(emotion):
    responses = {
        "angry": "⚠️ Driver sounds angry — slowing down speed and suggesting calm music.",
        "sad": "😔 Driver sounds sad — dimming lights and suggesting a short break.",
        "fearful": "⚠️ Driver sounds stressed — activating comfort mode.",
        "happy": "😊 Driver is happy — maintaining optimal lighting and performance.",
        "calm": "😌 Driver is calm — all systems steady.",
        "neutral": "🙂 Neutral tone detected — continuing normal operation.",
        "surprised": "😲 Sudden tone — keeping sensors alert.",
        "disgust": "😕 Negative tone — suggesting to relax."
    }
    return responses.get(emotion, "Emotion not recognized.")

# Predict
AUDIO_PATH = "test_voice.wav"
if not os.path.exists(AUDIO_PATH):
    print("No audio found. Please record one using record_voice.py.")
else:
    features = extract_features(AUDIO_PATH)
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)
    emotion = le.inverse_transform(pred)[0]
    print(f"\nDetected Emotion: {emotion.upper()}")
    print(ev_response(emotion))
