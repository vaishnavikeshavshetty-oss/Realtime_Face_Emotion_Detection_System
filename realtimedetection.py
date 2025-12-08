import cv2
import numpy as np
import streamlit as st
import gdown
import os
from tensorflow.keras.models import load_model

# ------------------------ DOWNLOAD MODEL ------------------------ #
FILE_ID = "1obQroyyR7TUZ3JLtB1vm9uFebUUfaIOP"
URL = f"https://drive.google.com/uc?id={FILE_ID}"
MODEL_PATH = "emotiondetector.h5"

if not os.path.exists(MODEL_PATH):
    st.warning("Downloading 5GB model from Google Drive... please wait ⏳")
    gdown.download(URL, MODEL_PATH, quiet=False)
    st.success("Model downloaded successfully!")

# ------------------------ LOAD MODEL ------------------------ #
@st.cache_resource
def load_emotion_model():
    model = load_model(MODEL_PATH)
    return model

model = load_emotion_model()

emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

# ------------------------ STREAMLIT UI ------------------------ #
st.title("🎭 Real-Time Emotion Detector")
st.write("Using your trained 5GB deep learning model")

run_camera = st.checkbox("Start Camera")

FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

while run_camera:
    ret, frame = cap.read()
    if not ret:
        st.error("Camera not found.")
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades +
                                            "haarcascade_frontalface_default.xml")
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float32") / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)
        roi_gray = np.expand_dims(roi_gray, axis=-1)

        prediction = model.predict(roi_gray, verbose=0)
        label = emotion_labels[np.argmax(prediction)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    FRAME_WINDOW.image(frame)

cap.release()
