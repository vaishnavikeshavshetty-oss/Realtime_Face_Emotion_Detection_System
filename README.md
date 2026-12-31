# Realtime Face Emotion Detection System

## 📌 Project Overview

The **Realtime Face Emotion Detection System** is a computer vision and deep learning-based application designed to detect human faces and recognize facial emotions in real time using a webcam.

The system captures live video frames from the camera, detects human faces using OpenCV, and predicts the corresponding facial emotions using a trained deep learning model.

It identifies different facial expressions such as:
- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😲 Surprise
- 😐 Neutral
- 😨 Fear
- 🤢 Disgust

The main objective of this project is to demonstrate how Artificial Intelligence (AI), Machine Learning (ML), and Computer Vision can be used to analyze facial expressions and recognize emotions automatically.

---

## 🎯 Project Objectives

- To detect human faces from a live webcam feed.
- To recognize facial expressions using deep learning.
- To classify detected faces into different emotion categories.
- To process video frames continuously for real-time detection.
- To display predicted emotions on the detected faces.
- To explore practical applications of computer vision and artificial intelligence.

---

## ✨ Key Features

1. **Real-Time Face Detection:** Detects human faces continuously using a webcam.

2. **Emotion Recognition:** Predicts facial emotions using a trained deep learning model.

3. **Multiple Emotion Classification:** Recognizes emotions such as happy, sad, angry, surprise, neutral, and others supported by the trained model.

4. **OpenCV Integration:** Uses OpenCV for image processing, video capture, and face detection.

5. **Deep Learning:** Uses trained neural network models for facial emotion classification.

6. **User-Friendly Interface:** Includes an HTML and CSS-based interface for the application.

7. **Live Video Processing:** Continuously processes camera frames to provide real-time predictions.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Face detection and image processing |
| Deep Learning | Facial emotion classification |
| TensorFlow/Keras | Model development and prediction |
| NumPy | Numerical operations |
| HTML | Frontend structure |
| CSS | Frontend styling |
| Jupyter Notebook | Model training and experimentation |

---

## 📂 Project Structure

```text
Realtime_Face_Emotion_Detection_System/
│
├── README.md
│
├── emotiondetector.json
│
├── facialemotionmodel.json
│
├── haarcascade_frontalface_default.xml
│
├── index.html
│
├── realtimedetection.py
│
├── requirements.txt
│
├── style.css
│
├── trainmodel-checkpoint.ipynb
│
└── trainmodel.ipynb
```

### File Description

- **README.md:** Contains project documentation and instructions.
- **emotiondetector.json:** Model-related JSON configuration.
- **facialemotionmodel.json:** Facial emotion detection model architecture.
- **haarcascade_frontalface_default.xml:** Haar Cascade classifier used for face detection.
- **index.html:** Frontend structure of the application.
- **realtimedetection.py:** Python script responsible for real-time face and emotion detection.
- **requirements.txt:** Contains the required Python dependencies.
- **style.css:** Stylesheet for the frontend interface.
- **trainmodel.ipynb:** Jupyter Notebook used for model training.
- **trainmodel-checkpoint.ipynb:** Checkpoint notebook associated with model development.

---

## ⚙️ How the Project Works

The system follows these steps:

**Step 1: Webcam Initialization**

The application accesses the webcam to capture live video frames.

**Step 2: Face Detection**

OpenCV processes the captured frames and identifies human faces using the Haar Cascade classifier.

**Step 3: Image Preprocessing**

The detected facial regions are prepared for input into the trained emotion recognition model.

**Step 4: Emotion Prediction**

The deep learning model analyzes the facial image and predicts the corresponding emotion category.

**Step 5: Display Results**

The predicted emotion is displayed along with the detected face in the real-time application.

---

## 💻 Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.x
- pip
- Webcam
- Visual Studio Code or PyCharm
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/vaishnavikeshavshetty-oss/Realtime_Face_Emotion_Detection_System.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Realtime_Face_Emotion_Detection_System
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python realtimedetection.py
```

Make sure your webcam is connected and accessible before running the application.

---

## 📸 Expected Output

When the application runs successfully:

1. The webcam starts capturing live video.
2. Human faces are detected automatically.
3. The detected facial regions are analyzed.
4. The predicted emotions are displayed in real time.

The application demonstrates real-time facial emotion recognition using computer vision and deep learning.

---

## 🌍 Applications

This project demonstrates concepts that can be explored in various fields:

- Human-Computer Interaction
- Educational Technology
- Facial Expression Analysis
- Artificial Intelligence Research
- Computer Vision Applications
- Interactive AI Systems

**Note:** Facial expressions do not always accurately represent a person's internal emotional state. The model's predictions should be treated as estimates rather than definitive conclusions about someone's feelings.

---

## 🚀 Future Enhancements

The project can be further improved by implementing:

- Improved emotion recognition accuracy.
- More robust face detection under different lighting conditions.
- Support for detecting multiple faces simultaneously.
- Integration with advanced deep learning architectures.
- Improved graphical user interface.
- Better performance and processing speed.
- Additional emotion categories.

---

## 🎓 Learning Outcomes

Through this project, the following concepts are explored:

- Fundamentals of Computer Vision.
- Real-time video processing using OpenCV.
- Face detection using Haar Cascade classifiers.
- Deep learning-based image classification.
- Facial emotion recognition.
- Python programming and model integration.
- Frontend development using HTML and CSS.

---

## 👩‍💻 Author

**Vaishnavi Keshav Shetty**

GitHub: [vaishnavikeshavshetty-oss](https://github.com/vaishnavikeshavshetty-oss)

---

## ⭐ Support

If you find this project interesting or useful for learning, consider giving the repository a ⭐ on GitHub!

Thank you for visiting my project!
