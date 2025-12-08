import os
import cv2
import numpy as np
import gdown
from flask import Flask, render_template, Response
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------------- DOWNLOAD MODEL IF NOT EXISTS ---------------------- #

FILE_ID = "1obQroyyR7TUZ3JLtB1vm9uFebUUfaIOP"  # same file ID as before
URL = f"https://drive.google.com/uc?id={FILE_ID}"
MODEL_PATH = "facialemotionmodel.h5"  # changed here

if not os.path.exists(MODEL_PATH):
    print("Downloading 5GB model from Google Drive...")
    gdown.download(URL, MODEL_PATH, quiet=False)
    print("Model downloaded successfully!")
else:
    print("Model already exists. Skipping download.")

# ---------------------- LOAD MODEL ---------------------- #

model = load_model(MODEL_PATH)
emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

# Haarcascade for face detection
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# ---------------------- VIDEO STREAM FUNCTION ---------------------- #

def gen_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi_gray = roi_gray.astype("float32") / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=0)
            roi_gray = np.expand_dims(roi_gray, axis=-1)

            prediction = model.predict(roi_gray, verbose=0)
            label = emotion_labels[np.argmax(prediction)]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------------------- ROUTES ---------------------- #

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------------- START SERVER ---------------------- #

if __name__ == "__main__":
    app.run(debug=True)
