import streamlit as st
import os
import torch

# Fix compatibility between Streamlit file watcher and PyTorch path inspection
try:
    torch.classes.__path__ = []
except AttributeError:
    pass

# Force transformers to use PyTorch and ignore TensorFlow/Keras 3 checks
os.environ["USE_TF"] = "NO"
os.environ["USE_TORCH"] = "YES"

from transformers import pipeline
import logging
import speech_recognition as sr
from deep_translator import GoogleTranslator
from PIL import Image
import io

# Configure logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Face emotion label mapping to unify with text emotion labels
FACE_TO_TEXT_EMOTION_MAP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "joy",
    "neutral": "neutral",
    "sad": "sadness",
    "surprise": "surprise"
}

@st.cache_resource(show_spinner="Loading Text Emotion Model (DistilRoBERTa)...")
def load_emotion_pipeline():
    """
    Loads and caches the Hugging Face text classification pipeline.
    Uses 'j-hartmann/emotion-english-distilroberta-base'
    """
    logger.info("Initializing Hugging Face pipeline with j-hartmann/emotion-english-distilroberta-base")
    try:
        classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None
        )
        return classifier
    except Exception as e:
        logger.error(f"Error loading text emotion pipeline: {str(e)}")
        st.error("Failed to load text classification model. Check connection.")
        raise e

@st.cache_resource(show_spinner="Loading Facial Emotion Model (Vision Transformer)...")
def load_face_pipeline():
    """
    Loads and caches the Hugging Face facial expression classification pipeline.
    Uses 'dima806/facial_emotions_image_detection'
    """
    logger.info("Initializing Hugging Face image pipeline with dima806/facial_emotions_image_detection")
    try:
        classifier = pipeline(
            "image-classification",
            model="dima806/facial_emotions_image_detection"
        )
        return classifier
    except Exception as e:
        logger.error(f"Error loading facial emotion pipeline: {str(e)}")
        st.error("Failed to load facial image classification model. Check connection.")
        raise e

def predict_emotions(text: str) -> dict:
    """
    Predicts standard 7 emotions from text input.
    """
    if not text or not text.strip():
        return {}
    
    classifier = load_emotion_pipeline()
    try:
        results = classifier(text)
        if results and isinstance(results, list) and len(results) > 0:
            predictions = {item['label']: item['score'] for item in results[0]}
            return predictions
        return {}
    except Exception as e:
        logger.error(f"Error in text prediction: {str(e)}")
        st.error(f"Text analysis failed: {str(e)}")
        return {}

def predict_facial_emotions(image_input) -> dict:
    """
    Predicts emotions from an image input (PIL Image or raw bytes).
    Maps predictions back to the unified 7 emotions schema.
    """
    if image_input is None:
        return {}
        
    classifier = load_face_pipeline()
    try:
        # Convert bytes to PIL Image if needed
        if isinstance(image_input, bytes):
            image = Image.open(io.BytesIO(image_input))
        else:
            image = image_input
            
        # Run inference
        results = classifier(image)
        # Hugging Face image pipeline returns:
        # [{'label': 'happy', 'score': 0.8}, {'label': 'neutral', 'score': 0.15}, ...]
        
        # Convert labels using standard mapping
        predictions = {}
        for item in results:
            raw_label = item['label'].lower()
            mapped_label = FACE_TO_TEXT_EMOTION_MAP.get(raw_label, raw_label)
            predictions[mapped_label] = item['score']
            
        # Fill missing values from the 7 standard emotions if any are not returned by the model
        for std_emo in FACE_TO_TEXT_EMOTION_MAP.values():
            if std_emo not in predictions:
                predictions[std_emo] = 0.0
                
        return predictions
    except Exception as e:
        logger.error(f"Error in facial prediction: {str(e)}")
        st.error(f"Facial analysis failed: {str(e)}")
        return {}

def translate_text(text: str, source_lang: str = "auto", target_lang: str = "en") -> str:
    """
    Translates text to target language (default English) using deep-translator.
    If source_lang is 'en', no translation is performed.
    """
    if not text or not text.strip():
        return ""
    if source_lang == "en":
        return text
        
    try:
        translator = GoogleTranslator(source=source_lang, target=target_lang)
        translated = translator.translate(text)
        logger.info(f"Translated '{text[:20]}...' from {source_lang} -> {target_lang}: '{translated[:20]}...'")
        return translated
    except Exception as e:
        logger.error(f"Translation failed: {str(e)}")
        # Fall back to original text
        return text

def transcribe_audio(audio_file_object, language_code: str = "en-US") -> str:
    """
    Transcribes recorded audio into text using SpeechRecognition and Google Web Speech API.
    """
    if audio_file_object is None:
        return ""
        
    recognizer = sr.Recognizer()
    try:
        # Read the audio file
        with sr.AudioFile(audio_file_object) as source:
            audio_data = recognizer.record(source)
            
        # Transcribe using free Google Web Speech API
        text = recognizer.recognize_google(audio_data, language=language_code)
        logger.info(f"Transcribed audio ({language_code}): {text}")
        return text
    except sr.UnknownValueError:
        logger.warning("Speech recognition could not understand audio.")
        st.error("Could not understand audio. Try speaking more clearly or check your mic settings.")
        return ""
    except sr.RequestError as e:
        logger.error(f"Google speech recognition service error: {e}")
        st.error("Speech service unavailable. Please check your internet connection.")
        return ""
    except Exception as e:
        logger.error(f"Audio transcription failed: {str(e)}")
        st.error(f"Audio transcription error: {str(e)}")
        return ""
