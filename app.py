import torch
# Fix compatibility between Streamlit file watcher and PyTorch path inspection
try:
    torch.classes.__path__ = []
except AttributeError:
    pass

import streamlit as st
import pandas as pd
from datetime import datetime
import json
import io

# Import modular platform components
from emotion_model import (
    predict_emotions,
    predict_facial_emotions,
    translate_text,
    transcribe_audio
)
from utils import (
    init_db,
    add_record,
    get_records_df,
    delete_record,
    clear_database,
    get_recommendations,
    generate_pdf_report,
    create_analytics_charts,
    create_emotion_chart,
    EMOJI_MAP,
    COLOR_MAP
)

# Initialize database
init_db()

# Page configuration
st.set_page_config(
    page_title="EmotionSense AI — Emotion Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Premium typography, Glassmorphism colors and fluid Animations CSS
st.markdown(
    """
    <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap">
    <style>
        /* Base typography resets */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Outfit', system-ui, sans-serif;
        }
        
        /* High-Impact Gradient Title */
        .platform-title {
            background: linear-gradient(135deg, #7928CA 0%, #FF007A 50%, #2563EB 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 900;
            font-size: 3.2rem;
            margin-bottom: 0.1rem;
            letter-spacing: -1px;
        }
        .platform-subtitle {
            color: #64748B;
            font-size: 1.15rem;
            margin-bottom: 1.8rem;
            font-weight: 400;
        }
        
        /* Advanced Glassmorphic Card Container */
        .glass-card {
            background: rgba(148, 163, 184, 0.08);
            border-radius: 20px;
            padding: 26px;
            border: 1px solid rgba(148, 163, 184, 0.15);
            backdrop-filter: blur(14px);
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.04);
            transition: all 0.3s ease-in-out;
        }
        .glass-card:hover {
            transform: translateY(-3px);
            border-color: rgba(37, 99, 235, 0.25);
            box-shadow: 0 12px 40px 0 rgba(37, 99, 235, 0.06);
        }
        
        /* Animated floating state for dominant emoji */
        .emo-display-container {
            text-align: center;
            padding: 15px 0;
        }
        .floating-emoji {
            font-size: 5.5rem;
            margin-bottom: 10px;
            animation: float-anim 3.5s ease-in-out infinite;
        }
        @keyframes float-anim {
            0% { transform: translateY(0px) rotate(0deg); }
            50% { transform: translateY(-10px) rotate(3deg); }
            100% { transform: translateY(0px) rotate(0deg); }
        }
        
        .emo-label {
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.5px;
            margin-bottom: 2px;
            font-family: 'Outfit', sans-serif;
            text-transform: uppercase;
        }
        .emo-confidence {
            font-size: 1.25rem;
            color: #475569;
            font-weight: 500;
        }
        
        /* Multilingual settings wrapper */
        .sidebar-section-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #2563EB;
            margin-bottom: 0.8rem;
            font-family: 'Outfit', sans-serif;
        }
        
        /* Colored emotion badges */
        .badge-tag {
            display: inline-flex;
            align-items: center;
            padding: 6px 14px;
            border-radius: 20px;
            font-weight: 700;
            font-size: 0.85rem;
            color: white !important;
            box-shadow: 0 3px 10px rgba(0,0,0,0.08);
            margin: 2px;
        }
        
        /* Streamlit widget tweaks for clean aesthetics */
        .stButton>button {
            border-radius: 12px !important;
            padding: 8px 18px !important;
            font-weight: 600 !important;
            transition: all 0.25s ease !important;
        }
        .stButton>button:hover {
            transform: scale(1.02) !important;
        }
        
        /* Recommendations Box styling */
        .rec-item {
            margin-bottom: 8px;
            padding-left: 15px;
            border-left: 3px solid #E2E8F0;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# Header Section
st.markdown('<h1 class="platform-title">🧠 EmotionSense AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="platform-subtitle">Professional Multi-Modal Emotion Intelligence Platform (Text, Speech, and Facial Analysis)</p>', unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIGURATIONS -----------------
with st.sidebar:
    st.markdown('<p class="sidebar-section-title">🌐 Language & Preferences</p>', unsafe_allow_html=True)
    
    # Global Multilingual selector mapping
    language_selection = st.selectbox(
        label="Select Input Language:",
        options=["English", "Hindi (हिन्दी)", "Telugu (తెలుగు)"],
        index=0,
        help="Applies to text input parsing and voice speech translation flows."
    )
    
    # Language mapping properties
    LANG_MAP = {
        "English": {"code": "en", "locale": "en-US"},
        "Hindi (हिन्दी)": {"code": "hi", "locale": "hi-IN"},
        "Telugu (తెలుగు)": {"code": "te", "locale": "te-IN"}
    }
    selected_lang_code = LANG_MAP[language_selection]["code"]
    selected_lang_locale = LANG_MAP[language_selection]["locale"]
    
    st.markdown("---")
    st.markdown('<p class="sidebar-section-title">📊 Platform Database Summary</p>', unsafe_allow_html=True)
    
    # SQLite Metrics
    history_df = get_records_df()
    total_records = len(history_df)
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric(label="Total Analyzed", value=total_records)
    with col_m2:
        top_emo = "None"
        if not history_df.empty:
            top_emo = history_df["dominant_emotion"].value_counts().idxmax().capitalize()
        st.metric(label="Top Mood State", value=top_emo)
        
    st.markdown("---")
    st.markdown("**History Actions**")
    
    # Export full SQLite db to CSV
    if total_records > 0:
        full_csv = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Database Backup (CSV)",
            data=full_csv,
            file_name=f"emotionsense_db_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # Clear entire db
    if st.button("🗑️ Reset SQL Database", use_container_width=True, type="secondary"):
        clear_database()
        st.toast("SQLite Database has been cleared and reset!", icon="🧹")
        st.rerun()

# ----------------- MAIN TABS LAYOUT -----------------

tab_text, tab_voice, tab_face, tab_analytics, tab_history = st.tabs([
    "📝 Text Analyzer",
    "🎙️ Speech-to-Text",
    "📷 Facial Analyzer",
    "📈 Analytics Dashboard",
    "📜 History Log & Reports"
])

# ----------------- TAB 1: TEXT ANALYZER -----------------
with tab_text:
    st.markdown("### 📝 Multilingual Text Analysis")
    st.write("Write your thoughts or statements. The platform will translate statements if non-English is configured.")
    
    # Example placeholder based on language
    placeholder_text = "Type text here..."
    default_text_val = "I am so excited and happy to see you today!"
    if selected_lang_code == "hi":
        placeholder_text = "यहाँ लिखें..."
        default_text_val = "आज मुझे आपसे मिलकर बहुत खुशी हुई और मैं बेहद उत्साहित हूँ!"
    elif selected_lang_code == "te":
        placeholder_text = "ఇక్కడ టైప్ చేయండి..."
        default_text_val = "ఈ రోజు మిమ్మల్ని చూడటం నాకు చాలా సంతోషంగా ఉంది మరియు నేను చాలా ఉత్సాహంగా ఉన్నాను!"
        
    text_input = st.text_area(
        label="Type Statement below:",
        value=default_text_val,
        height=120,
        placeholder=placeholder_text,
        key="text_input_area"
    )
    
    if st.button("🚀 Analyze Text Sentiment", type="primary", key="btn_analyze_text"):
        if not text_input.strip():
            st.warning("Please input some text first.")
        else:
            with st.spinner("Processing text and running AI prediction..."):
                # Translate text if not english
                working_text = text_input
                if selected_lang_code != "en":
                    working_text = translate_text(text_input, source_lang=selected_lang_code, target_lang="en")
                    st.info(f"🔄 **English Translation:** \"{working_text}\"")
                
                # Perform prediction
                predictions = predict_emotions(working_text)
                
                if predictions:
                    dominant = max(predictions, key=predictions.get)
                    confidence = predictions[dominant]
                    
                    # Save to SQLite
                    add_record(
                        source_type="Text",
                        input_content=text_input,
                        dominant_emotion=dominant,
                        confidence=confidence,
                        breakdown=predictions,
                        language=selected_lang_code
                    )
                    
                    # Display Results layout
                    col1, col2 = st.columns([4, 6])
                    
                    with col1:
                        dom_emoji = EMOJI_MAP.get(dominant, "😐")
                        dom_color = COLOR_MAP.get(dominant, "#64748B")
                        st.markdown(
                            f"""
                            <div class="glass-card" style="border-top: 6px solid {dom_color};">
                                <div class="emo-display-container">
                                    <div class="floating-emoji">{dom_emoji}</div>
                                    <div class="emo-label" style="color: {dom_color};">{dominant}</div>
                                    <div class="emo-confidence">Confidence: <strong>{confidence*100:.2f}%</strong></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        
                        # Display recommendations box
                        recs = get_recommendations(dominant)
                        st.markdown(
                            f"""
                            <div class="glass-card">
                                <h4>💡 Personalized Guidance</h4>
                                <p><strong>Quote:</strong> <em>"{recs['quote']}"</em></p>
                                <h5>Recommended Coping:</h5>
                                <ul>
                                    {"".join(f"<li>{act}</li>" for act in recs['activities'])}
                                </ul>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        
                    with col2:
                        st.write("#### Confidence Breakdown")
                        fig = create_emotion_chart(predictions)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                            
                        # Music suggestions
                        st.write("#### 🎵 Music Therapy Suggestions")
                        for item in recs["music"]:
                            st.markdown(f"👉 [{item['title']}]({item['url']})")
                else:
                    st.error("Failed to run prediction.")


# ----------------- TAB 2: SPEECH-TO-TEXT -----------------
with tab_voice:
    st.markdown("### 🎙️ Audio/Microphone Analysis")
    st.write("Record a statement directly from your browser microphone. It will be transcribed, translated if necessary, and classified.")
    
    # Native Streamlit audio recorder
    audio_file = st.audio_input(
        label="Click record to start speaking:",
        key="browser_audio_recorder"
    )
    
    if audio_file:
        st.audio(audio_file)
        
        if st.button("🚀 Analyze Voice Statement", type="primary", key="btn_analyze_voice"):
            with st.spinner("Transcribing speech and detecting emotion..."):
                # Transcribe speech
                transcription = transcribe_audio(audio_file, language_code=selected_lang_locale)
                
                if transcription:
                    st.success(f"🗣️ **Transcription ({language_selection}):** \"{transcription}\"")
                    
                    # Translate to English if needed
                    working_text = transcription
                    if selected_lang_code != "en":
                        working_text = translate_text(transcription, source_lang=selected_lang_code, target_lang="en")
                        st.info(f"🔄 **English Translation:** \"{working_text}\"")
                        
                    # Prediction
                    predictions = predict_emotions(working_text)
                    
                    if predictions:
                        dominant = max(predictions, key=predictions.get)
                        confidence = predictions[dominant]
                        
                        # Save to SQLite
                        add_record(
                            source_type="Voice",
                            input_content=transcription,
                            dominant_emotion=dominant,
                            confidence=confidence,
                            breakdown=predictions,
                            language=selected_lang_code
                        )
                        
                        # Display Results
                        col1, col2 = st.columns([4, 6])
                        with col1:
                            dom_emoji = EMOJI_MAP.get(dominant, "😐")
                            dom_color = COLOR_MAP.get(dominant, "#64748B")
                            st.markdown(
                                f"""
                                <div class="glass-card" style="border-top: 6px solid {dom_color};">
                                    <div class="emo-display-container">
                                        <div class="floating-emoji">{dom_emoji}</div>
                                        <div class="emo-label" style="color: {dom_color};">{dominant}</div>
                                        <div class="emo-confidence">Confidence: <strong>{confidence*100:.2f}%</strong></div>
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            
                            recs = get_recommendations(dominant)
                            st.markdown(
                                f"""
                                <div class="glass-card">
                                    <h4>💡 Personalized Guidance</h4>
                                    <p><strong>Quote:</strong> <em>"{recs['quote']}"</em></p>
                                    <h5>Recommended Coping:</h5>
                                    <ul>
                                        {"".join(f"<li>{act}</li>" for act in recs['activities'])}
                                    </ul>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            
                        with col2:
                            st.write("#### Confidence Breakdown")
                            fig = create_emotion_chart(predictions)
                            if fig:
                                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                                
                            st.write("#### 🎵 Music Therapy Suggestions")
                            for item in recs["music"]:
                                st.markdown(f"👉 [{item['title']}]({item['url']})")
                    else:
                        st.error("Text classification failed.")
                else:
                    st.error("Audio transcription failed. Make sure your speech was clear and mic input is allowed.")


# ----------------- TAB 3: FACIAL ANALYZER -----------------
with tab_face:
    st.markdown("### 📷 Webcam Facial Expression Analysis")
    st.write("Take a snapshot using your webcam. We'll run facial emotion recognition using a Vision Transformer (ViT) model.")
    
    # Native webcam capture
    camera_img = st.camera_input(
        label="Smile or express an emotion, then snap a photo:",
        key="webcam_camera_input"
    )
    
    if camera_img:
        # Read image bytes
        img_bytes = camera_img.getvalue()
        
        if st.button("🚀 Analyze Facial Expression", type="primary", key="btn_analyze_face"):
            with st.spinner("Processing image and running Vision AI..."):
                # Predict facial emotions
                predictions = predict_facial_emotions(img_bytes)
                
                if predictions:
                    dominant = max(predictions, key=predictions.get)
                    confidence = predictions[dominant]
                    
                    # Save to SQLite
                    add_record(
                        source_type="Facial",
                        input_content="Webcam face snapshot analysis",
                        dominant_emotion=dominant,
                        confidence=confidence,
                        breakdown=predictions,
                        language="en" # image features are standard
                    )
                    
                    # Display results
                    col1, col2 = st.columns([4, 6])
                    with col1:
                        dom_emoji = EMOJI_MAP.get(dominant, "😐")
                        dom_color = COLOR_MAP.get(dominant, "#64748B")
                        st.markdown(
                            f"""
                            <div class="glass-card" style="border-top: 6px solid {dom_color};">
                                <div class="emo-display-container">
                                    <div class="floating-emoji">{dom_emoji}</div>
                                    <div class="emo-label" style="color: {dom_color};">{dominant}</div>
                                    <div class="emo-confidence">Confidence: <strong>{confidence*100:.2f}%</strong></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        
                        recs = get_recommendations(dominant)
                        st.markdown(
                            f"""
                            <div class="glass-card">
                                <h4>💡 Personalized Guidance</h4>
                                <p><strong>Quote:</strong> <em>"{recs['quote']}"</em></p>
                                <h5>Recommended Coping:</h5>
                                <ul>
                                    {"".join(f"<li>{act}</li>" for act in recs['activities'])}
                                </ul>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        
                    with col2:
                        st.write("#### Face Prediction Confidence")
                        fig = create_emotion_chart(predictions)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                            
                        st.write("#### 🎵 Music Therapy Suggestions")
                        for item in recs["music"]:
                            st.markdown(f"👉 [{item['title']}]({item['url']})")
                else:
                    st.error("Facial image classification failed.")


# ----------------- TAB 4: ANALYTICS DASHBOARD -----------------
with tab_analytics:
    st.markdown("### 📈 Emotion Intelligence Analytics")
    st.write("Overview and history trends based on your local database records.")
    
    # Reload SQLite data
    df_db = get_records_df()
    
    if df_db.empty:
        st.info("No records logged in the database yet. Perform some analyses using the inputs above to generate reports.")
    else:
        # Overview Cards
        tot_count = len(df_db)
        
        # Calculate percentages of top emotions
        top_val = df_db["dominant_emotion"].value_counts().idxmax().capitalize()
        top_emoji = EMOJI_MAP.get(top_val.lower(), "")
        
        avg_confidence = df_db["confidence"].mean() * 100
        
        c_m1, c_m2, c_m3 = st.columns(3)
        with c_m1:
            st.markdown(
                f"""
                <div class="glass-card" style="text-align: center;">
                    <span style="font-size: 1rem; color: #64748B;">Total Analyses Run</span>
                    <h2 style="font-size: 2.2rem; margin: 4px 0; color: #2563EB;">{tot_count}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )
        with c_m2:
            st.markdown(
                f"""
                <div class="glass-card" style="text-align: center;">
                    <span style="font-size: 1rem; color: #64748B;">Dominant Emotion State</span>
                    <h2 style="font-size: 2.2rem; margin: 4px 0; color: #EAB308;">{top_val} {top_emoji}</h2>
                </div>
                """,
                unsafe_allow_html=True
            )
        with c_m3:
            st.markdown(
                f"""
                <div class="glass-card" style="text-align: center;">
                    <span style="font-size: 1rem; color: #64748B;">Average Model Confidence</span>
                    <h2 style="font-size: 2.2rem; margin: 4px 0; color: #059669;">{avg_confidence:.1f}%</h2>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        # Draw Charts
        charts = create_analytics_charts(df_db)
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if "distribution" in charts:
                st.plotly_chart(charts["distribution"], use_container_width=True)
        with col_c2:
            if "timeline" in charts:
                st.plotly_chart(charts["timeline"], use_container_width=True)
                
        if "confidence" in charts:
            st.plotly_chart(charts["confidence"], use_container_width=True)


# ----------------- TAB 5: HISTORY & PDF REPORTS -----------------
with tab_history:
    st.markdown("### 📜 Platform History Logs & PDF Reports")
    st.write("Browse, search, and export customized PDF reports for past emotion assessments.")
    
    # Reload SQLite data
    df_db = get_records_df()
    
    if df_db.empty:
        st.info("Database history is empty.")
    else:
        # Search & Filter options
        col_s1, col_s2, col_s3 = st.columns([5, 3, 3])
        with col_s1:
            search_inp = st.text_input("🔍 Search logs by content or emotion:", "", key="hist_search_box")
        with col_s2:
            source_fil = st.selectbox("Filter by Input Modality:", ["All", "Text", "Voice", "Facial"], index=0)
        with col_s3:
            emotions_list = ["All"] + [e.capitalize() for e in EMOJI_MAP.keys()]
            emotion_fil = st.selectbox("Filter by Dominant Emotion:", emotions_list, index=0)
            
        # Query matching records
        filtered_df = get_records_df(
            search_query=search_inp,
            source_filter=source_fil,
            emotion_filter=emotion_fil
        )
        
        if filtered_df.empty:
            st.warning("No records matched your search parameters.")
        else:
            # Prettify table for presentation
            display_df = filtered_df.copy()
            display_df["Dominant Emotion"] = display_df["dominant_emotion"].apply(lambda x: f"{x.capitalize()} {EMOJI_MAP.get(x.lower(), '')}")
            display_df["Confidence Score"] = display_df["confidence"].apply(lambda x: f"{x*100:.1f}%")
            display_df["Source"] = display_df["source_type"]
            display_df["Language"] = display_df["language"].str.upper()
            
            # Show grid
            st.dataframe(
                display_df[["id", "timestamp", "Source", "input_content", "Dominant Emotion", "Confidence Score", "Language"]],
                column_config={
                    "id": st.column_config.NumberColumn("ID", width="small"),
                    "timestamp": st.column_config.DatetimeColumn("Date & Time"),
                    "Source": st.column_config.TextColumn("Input Source"),
                    "input_content": st.column_config.TextColumn("Content / Description", width="medium"),
                    "Dominant Emotion": st.column_config.TextColumn("Dominant Emotion"),
                    "Confidence Score": st.column_config.TextColumn("Confidence"),
                    "Language": st.column_config.TextColumn("Lang")
                },
                use_container_width=True,
                hide_index=True
            )
            
            st.write("---")
            st.write("#### 📄 Generate & Export PDF Intelligence Report")
            
            # Form to select record ID and download PDF
            col_d1, col_d2 = st.columns([4, 4])
            with col_d1:
                selected_id = st.selectbox(
                    label="Select Record ID to generate report:",
                    options=filtered_df["id"].tolist(),
                    format_func=lambda x: f"Record #{x} - {filtered_df[filtered_df['id']==x]['dominant_emotion'].values[0].capitalize()} ({filtered_df[filtered_df['id']==x]['timestamp'].values[0]})"
                )
            with col_d2:
                # Retrieve record info
                rec_row = filtered_df[filtered_df["id"] == selected_id].iloc[0].to_dict()
                
                # Generate Report in Memory
                pdf_report_bytes = generate_pdf_report(rec_row)
                
                st.markdown("<div style='padding-top:24px;'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="📥 Download Detailed PDF Report",
                    data=pdf_report_bytes,
                    file_name=f"emotionsense_report_rec_{selected_id}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            
            # Option to delete individual row
            st.write("---")
            st.write("⚙️ **Record Actions**")
            col_del1, col_del2 = st.columns([4, 4])
            with col_del1:
                row_to_delete = st.selectbox(
                    label="Select Record ID to remove:",
                    options=filtered_df["id"].tolist(),
                    format_func=lambda x: f"Record #{x} ({filtered_df[filtered_df['id']==x]['timestamp'].values[0]})"
                )
            with col_del2:
                st.markdown("<div style='padding-top:24px;'></div>", unsafe_allow_html=True)
                if st.button("❌ Remove Selected Record", use_container_width=True, type="secondary"):
                    delete_record(row_to_delete)
                    st.toast(f"Record #{row_to_delete} removed from SQLite database.", icon="🗑️")
                    st.rerun()

# End of Application Layout
