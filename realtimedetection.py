import cv2
import numpy as np
import os
import gdown
from tensorflow.keras.models import load_model

# ---------------------- DOWNLOAD MODEL IF NOT EXISTS ---------------------- #

FILE_ID = "1obQroyyR7TUZ3JLtB1vm9uFebUUfaIOP"  # your file ID
URL = f"https://drive.google.com/uc?id={FILE_ID}"
MODEL_PATH = "emotiondetector.h5"

if not os.path.exists(MODEL_PATH):
    print("Model not found. Downloading from Google Drive (this may take a while)...")
    gdown.download(URL, MODEL_PATH, quiet=False)
else:
    print("Model already exists. Skipping download.")

# ---------------------- LOAD MODEL ---------------------- #

model = load_model(MODEL_PATH)

# Correct label order
emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

# ---------------------- START WEBCAM ---------------------- #

cap = cv2.VideoCapture(0)
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float32") / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)
        roi_gray = np.expand_dims(roi_gray, axis=-1)

        prediction = model.predict(roi_gray)
        label = emotion_labels[np.argmax(prediction)]

        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (255, 0, 0), 2)

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
