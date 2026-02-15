import streamlit as st
import cv2
import numpy as np
import tempfile
import mediapipe as mp
from tensorflow.keras.models import load_model
import time
import altair as alt
import pandas as pd
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av

# =====================
# CONFIGURATION
# =====================
CATEGORIES = ["souris", "clavier", "ordinateur", "disque_dur"]
MAX_FRAMES = 30
LANDMARKS_SIZE = 21 * 3
TARGET_FPS = 10  # fps pour la capture vidéo (environ)

# =====================
# CHARGEMENT DES MODÈLES (CACHÉ)
# =====================
@st.cache_resource
def load_models():
    model = load_model("./gesture_model1.keras")
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    return model, hands

model, hands = load_models()

# =====================
# FONCTIONS DE PRÉTRAITEMENT
# =====================
def normalize_landmarks(landmarks):
    landmarks = np.array(landmarks).reshape(21, 3)
    wrist = landmarks[0]
    landmarks = landmarks - wrist
    max_dist = np.max(np.linalg.norm(landmarks, axis=1))
    if max_dist > 0:
        landmarks = landmarks / max_dist
    return landmarks.flatten()

def extract_video_landmarks(video_path):
    cap = cv2.VideoCapture(video_path)
    frames_data = []
    while cap.isOpened() and len(frames_data) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            frames_data.append(normalize_landmarks(landmarks))
    cap.release()
    while len(frames_data) < MAX_FRAMES:
        frames_data.append(np.zeros(LANDMARKS_SIZE))
    return np.array(frames_data)

def extract_frames_landmarks_from_list(frames):
    frames_data = []
    for frame in frames:
        if len(frames_data) >= MAX_FRAMES:
            break
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            frames_data.append(normalize_landmarks(landmarks))
    while len(frames_data) < MAX_FRAMES:
        frames_data.append(np.zeros(LANDMARKS_SIZE))
    return np.array(frames_data)

# =====================
# CLASSE POUR LA CAPTURE VIDÉO AVEC OVERLAY REC
# =====================
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.frames = []
        self.recording = False
        self.frame_count = 0  # compteur de frames enregistrées

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        # Si on est en train d'enregistrer, on ajoute la frame
        if self.recording and self.frame_count < MAX_FRAMES:
            self.frames.append(img.copy())
            self.frame_count += 1
            # Arrêt automatique quand on atteint MAX_FRAMES
            if self.frame_count >= MAX_FRAMES:
                self.recording = False

        # Ajouter un overlay "REC" rouge si enregistrement
        if self.recording:
            # Dessiner un cercle rouge et le texte "REC"
            cv2.circle(img, (50, 50), 20, (0, 0, 255), -1)
            cv2.putText(img, "REC", (80, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            # Afficher le compteur de frames
            cv2.putText(img, f"{self.frame_count}/{MAX_FRAMES}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# =====================
# PRÉDICTION
# =====================
def predict_from_data(data):
    if np.all(data == 0):
        return None, None, None
    data = np.expand_dims(data, axis=0)
    pred = model.predict(data, verbose=0)
    idx = np.argmax(pred[0])
    conf = pred[0][idx]
    return CATEGORIES[idx], conf, pred[0]

# =====================
# INTERFACE STREAMLIT
# =====================
st.set_page_config(page_title="LSM Gesture Recognition", layout="wide")
st.title("🖐️ Reconnaissance de gestes LSM (Langue des Signes)")
st.markdown("---")

mode = st.radio(
    "Choisissez la source d'entrée :",
    ["📁 Télécharger une vidéo", "📷 Webcam (enregistrement vidéo)"],
    horizontal=True
)

# =====================
# MODE UPLOAD
# =====================
if mode == "📁 Télécharger une vidéo":
    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader("Sélectionnez une vidéo", type=["mp4","avi","mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name
        with col1:
            st.video(uploaded_file)
        with col2:
            st.markdown("### Analyse")
            if st.button("🔍 Lancer la prédiction", use_container_width=True):
                with st.spinner("Extraction des landmarks..."):
                    progress = st.progress(0, text="Traitement...")
                    data = extract_video_landmarks(video_path)
                    progress.progress(50, text="Prédiction...")
                    label, conf, probs = predict_from_data(data)
                    progress.progress(100, text="Terminé")
                    time.sleep(0.5)
                    progress.empty()
                if label is None:
                    st.warning("⚠️ Aucune main détectée.")
                else:
                    st.success(f"### Mot prédit : **{label.upper()}**")
                    st.metric("Confiance", f"{conf*100:.2f}%")
                    df = pd.DataFrame({"Classe": CATEGORIES, "Probabilité": probs})
                    chart = alt.Chart(df).mark_bar().encode(
                        x=alt.X("Probabilité:Q", scale=alt.Scale(domain=[0,1])),
                        y=alt.Y("Classe:N", sort=CATEGORIES),
                        color=alt.Color("Probabilité:Q", scale=alt.Scale(scheme="blues"))
                    ).properties(height=200)
                    st.altair_chart(chart, use_container_width=True)

# =====================
# MODE WEBCAM (AVEC INDICATEUR REC)
# =====================
else:
    st.markdown("""
    **Instructions** :  
    1. Cliquez sur **Start** pour démarrer le flux vidéo.  
    2. Cliquez sur **⏺️ Enregistrer** pour capturer 30 frames (arrêt automatique).  
    3. L'indicateur **REC** rouge apparaît sur la vidéo pendant l'enregistrement.  
    4. Cliquez sur **🔍 Prédire** après l'enregistrement.
    """)

    # Interface épurée : centrer la vidéo
    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        ctx = webrtc_streamer(
            key="gesture-recorder",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    # Boutons sous la vidéo
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    with col_btn1:
        if ctx.video_processor:
            if st.button("⏺️ Enregistrer", use_container_width=True):
                # Réinitialiser les frames et le compteur avant de commencer
                ctx.video_processor.frames = []
                ctx.video_processor.frame_count = 0
                ctx.video_processor.recording = True
        else:
            st.button("⏺️ Enregistrer", disabled=True, use_container_width=True)

    with col_btn2:
        if st.button("🔍 Prédire", use_container_width=True):
            if ctx.video_processor and len(ctx.video_processor.frames) > 0:
                frames = ctx.video_processor.frames
                with st.spinner("Analyse en cours..."):
                    progress = st.progress(0, text="Extraction des landmarks...")
                    data = extract_frames_landmarks_from_list(frames)
                    progress.progress(50, text="Prédiction...")
                    label, conf, probs = predict_from_data(data)
                    progress.progress(100, text="Terminé")
                    time.sleep(0.5)
                    progress.empty()

                if label is None:
                    st.warning("⚠️ Aucune main détectée.")
                else:
                    st.success(f"### Mot prédit : **{label.upper()}**")
                    st.metric("Confiance", f"{conf*100:.2f}%")
                    df = pd.DataFrame({"Classe": CATEGORIES, "Probabilité": probs})
                    chart = alt.Chart(df).mark_bar().encode(
                        x=alt.X("Probabilité:Q", scale=alt.Scale(domain=[0,1])),
                        y=alt.Y("Classe:N", sort=CATEGORIES),
                        color=alt.Color("Probabilité:Q", scale=alt.Scale(scheme="greens"))
                    ).properties(height=200)
                    st.altair_chart(chart, use_container_width=True)
            else:
                st.warning("Aucune vidéo enregistrée.")

    with col_btn3:
        if st.button("🗑️ Réinitialiser", use_container_width=True):
            if ctx.video_processor:
                ctx.video_processor.frames = []
                ctx.video_processor.frame_count = 0
                ctx.video_processor.recording = False
            st.rerun()

    # Barre de progression de l'enregistrement
    if ctx.video_processor:
        frames_captured = ctx.video_processor.frame_count
        st.progress(frames_captured / MAX_FRAMES, text=f"Frames capturées : {frames_captured}/{MAX_FRAMES}")
    else:
        st.caption("Démarrez le flux vidéo avec le bouton START.")