import os
import cv2
import numpy as np
from glob import glob
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

DATA_DIR = "PetImages"

IMG_SIZE = 128

def load_hog_data(root_dir):
    X, y = [], []

    classes = [("Cat", 0), ("Dog", 1)]
    for class_name, label in classes:

        folder = os.path.join(root_dir, class_name)
        files = glob(os.path.join(folder, "*.jpg")) + glob(os.path.join(folder, "*.png"))

        print(f"Loading {class_name}: {len(files)} images")

        for f in tqdm(files):
            img = cv2.imread(f)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys',
                feature_vector=True
            )

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_hog_data(DATA_DIR)
print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Linear SVM...")
clf = LinearSVC(max_iter=20000)
clf.fit(X_train, y_train)

print("\nEvaluating model...")
y_pred = clf.predict(X_val)

print("\nAccuracy:", accuracy_score(y_val, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_val, y_pred, target_names=["Cat", "Dog"]))

import json
from datetime import datetime

metrics = {
    "timestamp": datetime.now().isoformat(),
    "image_size": IMG_SIZE,
    "hog_params": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys"
    },
    "train_size": len(X_train),
    "val_size": len(X_val),
    "accuracy": accuracy_score(y_val, y_pred),
    "classification_report": classification_report(
        y_val, y_pred, target_names=["Cat", "Dog"], output_dict=True
    )
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Metrics saved to metrics.json")

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    f = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    ).reshape(1, -1)

    pred = clf.predict(f)[0]
    return "Dog" if pred == 1 else "Cat"

print(predict_image("PetImages/Cat/1.jpg"))
print(predict_image("PetImages/Dog/3.jpg"))
