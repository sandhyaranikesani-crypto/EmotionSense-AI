# EmotionSense AI — Emotion Intelligence Platform 🧠🎙️📷
## 🌐 Live Demo

https://emotionsense-ai-demo.streamlit.app/
Welcome to **EmotionSense AI**, a professional-grade multi-modal AI Emotion Intelligence Platform. This application analyzes emotional tones from three modalities: **Text input**, **Microphone voice recording**, and **Webcam facial expression snapshots**.

It features an elegant glassmorphism user interface, persistent SQLite-backed database logs, automated language translation for multilingual inputs (English, Hindi, Telugu), personalized coping recommendations, and downloadable PDF intelligence reports.

---

## Modalities & Architecture

1. 📝 **Text Analysis**: Uses a fine-tuned DistilRoBERTa model (`j-hartmann/emotion-english-distilroberta-base`) to detect emotions (Anger, Disgust, Fear, Joy, Neutral, Sadness, Surprise).
2. 🎙️ **Speech-to-Text**: Captures user voice statements using Streamlit's native `st.audio_input` widget and transcribes the audio using Google's Speech Recognition API.
3. 📷 **Facial Analysis**: Snaps facial photos using Streamlit's native `st.camera_input` and classifies expressions using a Hugging Face Vision Transformer model (`dima806/facial_emotions_image_detection`).
4. 🌐 **Language Support**: Translate Hindi or Telugu input text and speech transcriptions automatically to English via `deep-translator` before inference.

---

## File Structure

- 📄 [app.py](file:///C:/Users/USER/OneDrive/Desktop/EmotionSense-AI/app.py): The main Streamlit entrypoint containing layout structures, styles, input handlers, and tab navigation.
- 📄 [emotion_model.py](file:///C:/Users/USER/OneDrive/Desktop/EmotionSense-AI/emotion_model.py): Handles PyTorch environment variables, pipeline resource loading (Text DistilRoBERTa + Image ViT), Google voice transcription, and Google text translation.
- 📄 [utils.py](file:///C:/Users/USER/OneDrive/Desktop/EmotionSense-AI/utils.py): SQLite helper queries, therapeutic recommendation matrices, Plotly charts builders, and ReportLab PDF document constructors.
- 📄 [requirements.txt](file:///C:/Users/USER/OneDrive/Desktop/EmotionSense-AI/requirements.txt): Declares dependencies.

---

## Setup Instructions

### Prerequisites

Ensure you have **Python 3.8+** installed.

### Step-by-Step Installation

1. **Open a terminal in the project directory**:
   ```bash
   cd "C:\Users\USER\OneDrive\Desktop\EmotionSense-AI"
   ```

2. **Create and Activate a Virtual Environment** (Recommended):
   On Windows:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
   On macOS/Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install the Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Downloading PyTorch and the Hugging Face pipelines for the first time will download roughly ~2 GB of data.*

4. **Launch the Platform**:
   ```bash
   streamlit run app.py
   ```

5. **Usage in Browser**:
   Open the browser URL (usually `http://localhost:8501`). Make sure to grant browser microphone and webcam permissions when using the voice and facial capture tabs!

---

## Database Management (SQLite)

The application uses an SQLite database file `emotion_records.db` in the project root to log history.
- **Table Structure**:
  - `id` (INTEGER PRIMARY KEY)
  - `timestamp` (TEXT)
  - `source_type` (TEXT) - `'Text'`, `'Voice'`, or `'Facial'`
  - `input_content` (TEXT)
  - `dominant_emotion` (TEXT)
  - `confidence` (REAL)
  - `breakdown_json` (TEXT)
  - `language` (TEXT)
- You can filter, search, view full score breakdowns, download customized PDF reports, or delete records directly in the **History Log & Reports** tab.
