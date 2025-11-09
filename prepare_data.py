import os
import pandas as pd

# Path to your dataset folder
DATA_DIR = "data"

# Mapping from RAVDESS filename emotion codes to emotion names
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def extract_emotion_from_filename(filename):
    """
    RAVDESS filenames have format: 
    '03-01-05-01-02-02-12.wav'
     where the 3rd group (05 here) = emotion
    """
    try:
        emotion_code = filename.split("-")[2]
        return EMOTION_MAP.get(emotion_code, "unknown")
    except:
        return "unknown"

def build_manifest(data_dir):
    records = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".wav"):
                filepath = os.path.join(root, file)
                emotion = extract_emotion_from_filename(file)
                records.append({"filepath": filepath, "emotion": emotion})
    return pd.DataFrame(records)

if __name__ == "__main__":
    df = build_manifest(DATA_DIR)
    output_path = os.path.join(DATA_DIR, "manifest.csv")
    df.to_csv(output_path, index=False)
    print(f"Manifest saved to {output_path}. Samples: {len(df)}")
    print(df.head())
