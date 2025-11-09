import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load preprocessed features and labels
with open("data/features.pkl", "rb") as f:
    X, y = pickle.load(f)

# Encode string labels into numeric classes
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features for SVM
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Define and train SVM model
print("\nTraining SVM model...")
svm = SVC(kernel='rbf', C=10, gamma='scale')
svm.fit(X_train, y_train)

# Evaluate model
y_pred = svm.predict(X_test)    
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("SVM Emotion Classification Confusion Matrix")
plt.tight_layout()
plt.savefig("data/confusion_matrix_svm.png")
plt.close()

# Save model and encoder for later use
with open("data/svm_model.pkl", "wb") as f:
    pickle.dump(svm, f)
with open("data/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("data/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("\nSVM model, scaler, and label encoder saved in data/ folder.")
