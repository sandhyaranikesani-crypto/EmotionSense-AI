import os
import sqlite3
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io

# PDF generation imports
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

DB_FILE = "emotion_records.db"

# Unified emojis and colors
EMOJI_MAP = {
    "anger": "😠",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😊",
    "neutral": "😐",
    "sadness": "😢",
    "surprise": "😲"
}

COLOR_MAP = {
    "anger": "#E11D48",
    "disgust": "#059669",
    "fear": "#7C3AED",
    "joy": "#EAB308",
    "neutral": "#64748B",
    "sadness": "#2563EB",
    "surprise": "#DB2777"
}

# ----------------- DATABASE UTILITIES -----------------

def init_db():
    """Initializes the SQLite database with the records table."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            source_type TEXT,
            input_content TEXT,
            dominant_emotion TEXT,
            confidence REAL,
            breakdown_json TEXT,
            language TEXT
        )
        """
    )
    conn.commit()
    conn.close()

def add_record(source_type: str, input_content: str, dominant_emotion: str, confidence: float, breakdown: dict, language: str = "en"):
    """Inserts a new emotion analysis record into SQLite."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO records (timestamp, source_type, input_content, dominant_emotion, confidence, breakdown_json, language)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source_type,
            input_content,
            dominant_emotion.lower(),
            float(confidence),
            json.dumps(breakdown),
            language
        )
    )
    conn.commit()
    conn.close()

def get_records_df(search_query: str = "", source_filter: str = "All", emotion_filter: str = "All") -> pd.DataFrame:
    """Queries SQLite and returns records as a Pandas DataFrame."""
    conn = sqlite3.connect(DB_FILE)
    
    query = "SELECT * FROM records WHERE 1=1"
    params = []
    
    if search_query:
        query += " AND (input_content LIKE ? OR dominant_emotion LIKE ?)"
        params.append(f"%{search_query}%")
        params.append(f"%{search_query}%")
        
    if source_filter != "All":
        query += " AND source_type = ?"
        params.append(source_filter)
        
    if emotion_filter != "All":
        query += " AND dominant_emotion = ?"
        params.append(emotion_filter.lower())
        
    query += " ORDER BY id DESC"
    
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

def delete_record(record_id: int):
    """Deletes a specific record by ID."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM records WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()

def clear_database():
    """Drops the table and rebuilds it to empty history."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DROP TABLE IF EXISTS records")
    conn.commit()
    conn.close()
    init_db()


# ----------------- PERSONALIZED RECOMMENDATIONS -----------------

RECOMMENDATIONS = {
    "anger": {
        "quote": "For every minute you are angry you lose sixty seconds of happiness. — Ralph Waldo Emerson",
        "activities": [
            "Practice the 4-7-8 breathing method: inhale 4s, hold 7s, exhale slowly 8s.",
            "Engage in high-intensity exercise or take a fast walk to release muscle tension.",
            "Write your feelings down on paper, then safely shred or discard it."
        ],
        "music": [
            {"title": "Weightless (Macaroni Union) — Ultimate Calming Ambient", "url": "https://open.spotify.com/track/6kkwvJ7iiw4rjZ1Kk8WlOS"},
            {"title": "Clair de Lune (Claude Debussy) — Peaceful Classical", "url": "https://open.spotify.com/track/5u5A15JjxKs5688z8B86rm"},
            {"title": "Chill Lofi Beats Playlist", "url": "https://open.spotify.com/playlist/37i9dQZF1DX8Uebhn9wzrS"}
        ]
    },
    "disgust": {
        "quote": "Integrity is doing the right thing, even when no one is watching. — C.S. Lewis",
        "activities": [
            "Remove yourself from the sensory trigger or messy environment.",
            "Refresh yourself: wash your face, drink cold water, or open a window for fresh air.",
            "Redirect focus toward something beautiful or orderly (e.g., organize a shelf)."
        ],
        "music": [
            {"title": "Spring (Antonio Vivaldi) — Revitalizing Baroque", "url": "https://open.spotify.com/track/5hVveChb4-g74a3g069z4e"},
            {"title": "Uplifting Acoustic Guitar instrumentals", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"},
            {"title": "Nature Sounds & Rain Forests", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"}
        ]
    },
    "fear": {
        "quote": "Do one thing every day that scares you. — Eleanor Roosevelt",
        "activities": [
            "Use the 5-4-3-2-1 sensory grounding method: identify items you see, feel, hear, smell, and taste.",
            "Tense your muscles for 5 seconds and release. Repeat to relieve fight-or-flight hormones.",
            "Remind yourself: 'I am safe in this moment. This feeling will pass.'"
        ],
        "music": [
            {"title": "Spiegel im Spiegel (Arvo Pärt) — Deeply Soothing Violin", "url": "https://open.spotify.com/track/57G2sC3m1g7d0y4a3g069z"},
            {"title": "Deep Focus Waveforms (Binaural Beats)", "url": "https://open.spotify.com/playlist/37i9dQZF1DX7EF8w26h6o5"},
            {"title": "Relaxing Acoustic Solo Guitar", "url": "https://open.spotify.com/playlist/37i9dQZF1DX8Uebhn9wzrS"}
        ]
    },
    "joy": {
        "quote": "Joy is not in things; it is in us. — Richard Wagner",
        "activities": [
            "Write down 3 specific things you are grateful for right now.",
            "Reach out to a friend or family member and share your positive state.",
            "Anchor this feeling: focus on the physical sensation of happiness to recall it later."
        ],
        "music": [
            {"title": "Don't Stop Me Now (Queen) — Ultimate High-Energy", "url": "https://open.spotify.com/track/57vHOoxiqU76uS6Bw26h6o"},
            {"title": "Happy Beats & Upbeat Pop Hits", "url": "https://open.spotify.com/playlist/37i9dQZF1DXdPue7WzWZaM"},
            {"title": "Sunny Day Walk Accoustics", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"}
        ]
    },
    "neutral": {
        "quote": "Simplicity is the ultimate sophistication. — Leonardo da Vinci",
        "activities": [
            "A perfect time for deep work: read, code, or study with high clarity.",
            "Take 5 minutes to plan out your weekly goals without emotional bias.",
            "Do a light stretching sequence to keep physical circulation active."
        ],
        "music": [
            {"title": "Lofi Hip Hop Radio — Beats to Relax/Study to", "url": "https://open.spotify.com/playlist/37i9dQZF1DX8Uebhn9wzrS"},
            {"title": "Productive Focus Instrumentals", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"},
            {"title": "Ambient Space Landscapes", "url": "https://open.spotify.com/playlist/37i9dQZF1DX7EF8w26h6o5"}
        ]
    },
    "sadness": {
        "quote": "Sadness flies away on the wings of time. — Jean de La Fontaine",
        "activities": [
            "Wrap yourself in a warm blanket and sip a warm herbal tea.",
            "Talk to a trusted friend or write a journal entry to externalize the sadness.",
            "Take a hot shower or step out in natural sunlight for 10 minutes."
        ],
        "music": [
            {"title": "Someone Like You (Adele) — Cathartic Vocal Release", "url": "https://open.spotify.com/track/57vHOoxiqU76uS6Bw26h6o"},
            {"title": "Warm Comforting Indie Folk Acoustic", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"},
            {"title": "Healing Ambient Piano & Soft Cello", "url": "https://open.spotify.com/playlist/37i9dQZF1DX7EF8w26h6o5"}
        ]
    },
    "surprise": {
        "quote": "Expect the unexpected, for it is the only way to find what is hidden. — Heraclitus",
        "activities": [
            "Take a deep breath to settle any sudden rush of adrenaline.",
            "Pause and inspect the source: what new information did you learn?",
            "Share the surprising news with someone who would appreciate it."
        ],
        "music": [
            {"title": "Adventure of a Lifetime (Coldplay) — Dynamic & Energetic", "url": "https://open.spotify.com/track/6kkwvJ7iiw4rjZ1Kk8WlOS"},
            {"title": "Synthwave & Future Retro Beats", "url": "https://open.spotify.com/playlist/37i9dQZF1DXdLTEG35Gup0"},
            {"title": "Exciting Cinematic Orchestral Themes", "url": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"}
        ]
    }
}

def get_recommendations(emotion: str) -> dict:
    """Returns quotes, activities, and music suggestion maps for an emotion."""
    emo_lower = emotion.lower()
    return RECOMMENDATIONS.get(emo_lower, RECOMMENDATIONS["neutral"])


# ----------------- ANALYTICS PLOTS -----------------

def create_analytics_charts(df: pd.DataFrame):
    """
    Generates structured Plotly charts for the dashboard based on logged history.
    """
    if df.empty:
        return {}
        
    charts = {}
    
    # 1. Dominant Emotions Distribution (Donut Pie Chart)
    emotion_counts = df["dominant_emotion"].value_counts().reset_index()
    emotion_counts.columns = ["Emotion", "Count"]
    emotion_counts["Emotion"] = emotion_counts["Emotion"].str.capitalize()
    
    # Map colors to pie chart slices dynamically
    colors_list = [COLOR_MAP.get(e.lower(), "#64748B") for e in emotion_counts["Emotion"]]
    
    fig_pie = px.pie(
        emotion_counts, 
        values="Count", 
        names="Emotion", 
        hole=0.4,
        color_discrete_sequence=colors_list,
        title="Overall Emotion Distribution"
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        margin=dict(t=40, b=10, l=10, r=10)
    )
    charts["distribution"] = fig_pie
    
    # 2. Analysis Over Time Trend (Timeline count)
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    trend_df = df.groupby(['date', 'source_type']).size().reset_index(name='count')
    
    fig_line = px.line(
        trend_df, 
        x="date", 
        y="count", 
        color="source_type",
        markers=True,
        title="Platform Activity Over Time",
        labels={"date": "Date", "count": "Analysis Count", "source_type": "Modal Source"}
    )
    fig_line.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        xaxis=dict(showgrid=True, gridcolor="rgba(148, 163, 184, 0.1)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(148, 163, 184, 0.1)"),
        margin=dict(t=40, b=10, l=10, r=10)
    )
    charts["timeline"] = fig_line
    
    # 3. Average Confidence by Emotion (Bar Chart)
    avg_conf = df.groupby("dominant_emotion")["confidence"].mean().reset_index()
    avg_conf.columns = ["Emotion", "Average Confidence"]
    avg_conf["Average Confidence"] = avg_conf["Average Confidence"] * 100
    avg_conf = avg_conf.sort_values(by="Average Confidence", ascending=False)
    
    fig_bar = px.bar(
        avg_conf, 
        x="Emotion", 
        y="Average Confidence",
        color="Emotion",
        color_discrete_map={k: v for k, v in COLOR_MAP.items()},
        title="Average Model Confidence by Emotion (%)"
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        xaxis=dict(title=None),
        yaxis=dict(title="Avg Confidence (%)", showgrid=True, gridcolor="rgba(148, 163, 184, 0.1)"),
        showlegend=False,
        margin=dict(t=40, b=10, l=10, r=10)
    )
    charts["confidence"] = fig_bar
    
    return charts


# ----------------- PDF REPORT GENERATOR -----------------

def generate_pdf_report(record: dict) -> bytes:
    """
    Generates a professional PDF intelligence report from an emotion record using ReportLab.
    Returns:
        bytes: Binary content of the generated PDF.
    """
    buffer = io.BytesIO()
    
    # 1. Styles & Colors Setup
    styles = getSampleStyleSheet()
    
    primary_color = colors.HexColor("#2563EB") # Indigo Blue
    secondary_color = colors.HexColor("#7C3AED") # Deep Purple
    dark_text = colors.HexColor("#1E293B") # Dark Slate
    light_bg = colors.HexColor("#F8FAFC") # Soft grey
    
    # Custom heading styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=primary_color,
        spaceAfter=15
    )
    
    h1_style = ParagraphStyle(
        'Heading1Style',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=15,
        textColor=secondary_color,
        spaceBefore=15,
        spaceAfter=8,
        borderColor=colors.HexColor("#E2E8F0"),
        borderWidth=1
    )
    
    body_style = ParagraphStyle(
        'BodyTextStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10.5,
        textColor=dark_text,
        leading=15,
        spaceAfter=10
    )
    
    quote_style = ParagraphStyle(
        'QuoteTextStyle',
        parent=styles['Italic'],
        fontName='Helvetica-Oblique',
        fontSize=11,
        textColor=colors.HexColor("#475569"),
        leading=16,
        leftIndent=15,
        spaceAfter=12
    )

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40, leftMargin=40,
        topMargin=40, bottomMargin=40
    )
    
    story = []
    
    # Title & Subtitle
    story.append(Paragraph("EmotionSense AI — Intelligence Report", title_style))
    story.append(Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %I:%M %p')}", body_style))
    story.append(Spacer(1, 10))
    
    # Divider Line
    line_table = Table([[""]], colWidths=[530])
    line_table.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,-1), 1.5, primary_color),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0)
    ]))
    story.append(line_table)
    story.append(Spacer(1, 15))
    
    # Core metadata table
    dominant = record["dominant_emotion"].upper()
    confidence_val = f"{record['confidence']*100:.2f}%"
    emoji = EMOJI_MAP.get(record['dominant_emotion'].lower(), "")
    
    meta_data = [
        [Paragraph("<b>Record ID:</b>", body_style), Paragraph(f"#{record['id']}", body_style),
         Paragraph("<b>Date Analyzed:</b>", body_style), Paragraph(record['timestamp'], body_style)],
        [Paragraph("<b>Input Modality:</b>", body_style), Paragraph(record['source_type'], body_style),
         Paragraph("<b>Input Language:</b>", body_style), Paragraph(record['language'].upper(), body_style)],
        [Paragraph("<b>Dominant Emotion:</b>", body_style), Paragraph(f"<b>{dominant} {emoji}</b>", body_style),
         Paragraph("<b>Model Confidence:</b>", body_style), Paragraph(confidence_val, body_style)]
    ]
    meta_table = Table(meta_data, colWidths=[120, 145, 120, 145])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('INNERGRID', (0,0), (-1,-1), 0.25, colors.HexColor("#E2E8F0")),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 15))
    
    # Section: Input Content
    story.append(Paragraph("Input Content Analyzed", h1_style))
    # Replace newlines for safe pdf format
    formatted_content = record["input_content"].replace("\n", "<br/>")
    story.append(Paragraph(f"<i>\"{formatted_content}\"</i>", body_style))
    story.append(Spacer(1, 10))
    
    # Section: Probability Distribution Table
    story.append(Paragraph("Complete Emotion Probability Breakdown", h1_style))
    breakdown_data = [["Emotion Category", "Probability Score (%)"]]
    
    try:
        breakdown_dict = json.loads(record["breakdown_json"])
        # Sort breakdown by confidence score descending
        sorted_breakdown = sorted(breakdown_dict.items(), key=lambda x: x[1], reverse=True)
        for emo_name, score in sorted_breakdown:
            breakdown_data.append([
                f"{emo_name.capitalize()} {EMOJI_MAP.get(emo_name.lower(), '')}",
                f"{score*100:.2f}%"
            ])
    except Exception:
        # Fallback if parsing fails
        breakdown_data.append([record["dominant_emotion"].capitalize(), confidence_val])
        
    breakdown_table = Table(breakdown_data, colWidths=[265, 265])
    breakdown_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, light_bg]),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
    ]))
    story.append(breakdown_table)
    story.append(Spacer(1, 15))
    
    # Section: Personalized Recommendations
    story.append(Paragraph("Personalized Mental Intelligence Guidance", h1_style))
    recs = get_recommendations(record["dominant_emotion"])
    
    story.append(Paragraph("<b>Motivational Quote:</b>", body_style))
    story.append(Paragraph(f"\"{recs['quote']}\"", quote_style))
    story.append(Spacer(1, 5))
    
    story.append(Paragraph("<b>Recommended Coping & Wellness Activities:</b>", body_style))
    for act in recs["activities"]:
        story.append(Paragraph(f"• {act}", body_style))
    story.append(Spacer(1, 8))
    
    story.append(Paragraph("<b>Therapeutic Music Selection:</b>", body_style))
    for item in recs["music"]:
        story.append(Paragraph(f"• <b>{item['title']}</b>", body_style))
        
    # Build Document
    doc.build(story)
    
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def create_emotion_chart(predictions: dict):
    """
    Creates an elegant, interactive horizontal bar chart using Plotly.
    """
    if not predictions:
        return None
        
    # Convert predictions dict to dataframe
    df = pd.DataFrame(list(predictions.items()), columns=["Emotion", "Probability"])
    df["Probability (%)"] = df["Probability"] * 100
    df["Emotion Label"] = df["Emotion"].apply(lambda x: f"{x.capitalize()} {EMOJI_MAP.get(x, '')}")
    
    # Sort descending for top-down presentation
    df = df.sort_values(by="Probability (%)", ascending=True)
    
    fig = px.bar(
        df,
        x="Probability (%)",
        y="Emotion Label",
        orientation='h',
        text="Probability (%)",
        color="Emotion",
        color_discrete_map=COLOR_MAP
    )
    
    fig.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside',
        marker_line_color='rgba(0,0,0,0)',
        hoverinfo='x+y',
        hovertemplate='<b>%{y}</b><br>Confidence: %{x:.1f}%<extra></extra>'
    )
    
    fig.update_layout(
        xaxis_title="Confidence Level (%)",
        yaxis_title=None,
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis=dict(
            showgrid=True, 
            gridcolor="rgba(148, 163, 184, 0.1)",  # subtle gridlines
            range=[0, 115],  # Room for text label
            zeroline=False
        ),
        yaxis=dict(
            categoryorder="total ascending",
            tickfont=dict(size=13, family="Inter, system-ui, sans-serif")
        ),
        font=dict(family="Inter, system-ui, sans-serif")
    )
    return fig

