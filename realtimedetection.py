import cv2
import numpy as np
import os
import gdown
from tensorflow.keras.models import load_model

# ---------------------- DOWNLOAD MODEL IF NOT EXISTS ---------------------- #

# Your Google Drive FILE ID
FILE_ID = "1obQroyyR7TUZ3JLtB1vm9uFebUUfaIOP"

# Build the correct download URL
URL = f"https://drive.google.com/uc?id={FILE_ID}"
MODEL_PATH = "emotiondetector.h5"

# Download model only if not already present
if not os.path.exists(MODEL_PATH):
    print("🔽 Model not found. Downloading 5GB model from Google Drive...")
    gdown.download(URL, MODEL_PATH, quiet=False)
    print("✅ Download complete.")
else:
    print("✔ Model already exists. Skipping download.")

# ---------------------- LOAD MODEL ---------------------- #

print("📦 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Correct emotion label order
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# ---------------------- START WEBCAM ---------------------- #

print("📷 Starting webcam... Press 'q' to exit.")

cap = cv2.VideoCapture(0)
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float32") / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)
        roi_gray = np.expand_dims(roi_gray, axis=-1)

        # Prediction
        prediction = model.predict(roi_gray, verbose=0)
        label = emotion_labels[np.argmax(prediction)]

        # Display label
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 0, 0), 2)

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("👋 Webcam closed. Program finished.")
