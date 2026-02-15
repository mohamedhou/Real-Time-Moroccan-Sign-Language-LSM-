```markdown
# 🖐️ Real-Time Moroccan Sign Language (LSM) Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?style=for-the-badge)
![Hackathon](https://img.shields.io/badge/AgorAI-2026-green?style=for-the-badge)


This project aims to break communication barriers for the deaf community in Morocco by translating Moroccan Sign Language (LSM) into text in real-time using Artificial Intelligence.

---

## 🎥 Démo

<!-- If you add a demo.gif file later, uncomment the line below -->
<!-- ![App Demo](demo.gif) -->

The application works in real-time via webcam or through video upload.

---

## 🎯 Problem & Solution

*   **The Problem**: There is a glaring lack of digital technological tools for Moroccan Sign Language (LSM), leading to social and educational exclusion.
*   **The Solution**: A lightweight and accessible web application capable of recognizing technical gestures in real-time with high accuracy.

---

## 🚀 Features

*   **Real-time Detection**: Uses the webcam directly through the browser.
*   **High Accuracy**: Bidirectional LSTM model with **87.5%** accuracy.
*   **Lightweight & Fast**: Runs on CPU thanks to landmark extraction (no GPU required).
*   **Technical Vocabulary**: Recognition of `Mouse`, `Keyboard`, `Computer`, `Hard_Drive`.

---

## 🛠️ Technical Architecture

1.  **Input**: Video stream (Webcam or File).
2.  **Feature Extraction**: **MediaPipe Hands** to extract 3D coordinates (x, y, z) of the 21 hand landmarks.
3.  **Preprocessing**: Normalization relative to the wrist (invariant to position/size).
4.  **Deep Learning**: **Bidirectional LSTM** network (2 layers) to analyze the temporal sequence of the gesture.
5.  **Output**: Word prediction with a confidence score.

---

## 📊 Performance

| Metric | Value |
| :--- | :--- |
| **Validation Accuracy** | 87.5% |
| **Dataset Size** | 200 Videos (4 Classes) |
| **Inference Time** | < 100ms (Real-time) |

---

## ⚙️ Installation

To run the project locally, follow these steps:

1. **Clone the repository**
   ```bash
   git clone https://github.com/mohamedhou/Real-Time-Moroccan-Sign-Language-LSM-.git
   cd Real-Time-Moroccan-Sign-Language-LSM-
   ```

2. **Create a virtual environment (Recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit application**
   ```bash
   streamlit run houcht.py
   ```
   *(Note: Le modèle `gesture_model1.keras` est déjà inclus dans le dépôt).*

---

## 📁 Project Structure

```
├── app.py              # Script principal de l'application Streamlit
├── gesture_model1.keras   # Modèle entraîné (LSTM)
├── requirements.txt       # Dépendances Python
├── README.md              # Documentation
└── Untitled5.pdf          # Détails du notebook d'entraînement
```

---

## 👤 Auteur

**Mohamed Houcht**


---

## 📄 Licence

This project is licensed under the MIT License - see the LICENSE file for details.
```
