import os
import pandas as pd
import numpy as np
import librosa
import pickle
from tqdm import tqdm

# Paths
MANIFEST_PATH = "data/manifest.csv"
OUTPUT_PATH = "data/features.pkl"

# Audio settings
SAMPLE_RATE = 22050
N_MFCC = 40

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        return mfccs_mean
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

if __name__ == "__main__":
    df = pd.read_csv(MANIFEST_PATH)
    features = []
    labels = []

    print(f"Extracting MFCC features from {len(df)} samples...")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        feature = extract_features(row["filepath"])
        if feature is not None:
            features.append(feature)
            labels.append(row["emotion"])

    features = np.array(features)
    labels = np.array(labels)

    # Save as pickle
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump((features, labels), f)

    print(f"Feature extraction complete. Saved to {OUTPUT_PATH}")
    print(f"Feature shape: {features.shape}, Labels: {len(labels)}")
