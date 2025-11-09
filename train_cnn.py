# train_cnn.py
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

FEAT_DIR = "data/features"
manifest = pd.read_csv(os.path.join(FEAT_DIR, "manifest_features.csv"))

X = []
y = []
for _, r in manifest.iterrows():
    base = r['basename']
    emo = r['emotion']
    f = os.path.join(FEAT_DIR, base + "_mfcc.npy")
    if os.path.exists(f):
        arr = np.load(f)  # shape: max_len x n_mfcc
        X.append(arr)
        y.append(emo)

X = np.array(X)
y = np.array(y)
print("X shape", X.shape)

le = LabelEncoder()
y_enc = le.fit_transform(y)
num_classes = len(le.classes_)

# normalize per-sample or global
X_min = X.min()
X_max = X.max()
X = (X - X_min) / (X_max - X_min + 1e-8)  # simple scaling

# add channel
X = X[..., np.newaxis]

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

input_shape = X_train.shape[1:]

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

os.makedirs('models', exist_ok=True)
checkpoint = ModelCheckpoint('models/cnn_emotion.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
es = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True)

history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=60, batch_size=32, callbacks=[checkpoint, es])

# save label encoder
import joblib
joblib.dump({'le': le}, 'models/le.pkl')
model.save('models/cnn_emotion_final.h5')
print("Saved CNN model")
