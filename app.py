# ======================================================
#  ChatSent Analyzer – Conversational Insight Dashboard
#  Built with Python, Streamlit, and NLP libraries
#  Developer: <Aditya Negi>
#  Purpose: Analyze chat data for sentiment, tone, keywords & summary
# ======================================================

# -----------------------------
# Import Libraries
# -----------------------------
import streamlit as st
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
import yake
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# Auto-Setup for NLTK Data
# -----------------------------
required_packages = ['punkt', 'punkt_tab', 'vader_lexicon']
for pkg in required_packages:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

# -----------------------------
# Helper Functions
# -----------------------------
def analyze_sentiment(text):
    blob = TextBlob(text)
    vader = SentimentIntensityAnalyzer()
    vader_score = vader.polarity_scores(text)['compound']
    blob_score = blob.sentiment.polarity
    avg_score = (vader_score + blob_score) / 2

    if avg_score > 0.2:
        sentiment = "Positive 😀"
    elif avg_score < -0.2:
        sentiment = "Negative 😠"
    else:
        sentiment = "Neutral 😐"

    return sentiment, round(avg_score, 2)

def detect_tone(text):
    tone_words = {
        "Apologetic": ["sorry", "apologize", "regret"],
        "Angry": ["angry", "frustrated", "bad", "unacceptable"],
        "Polite": ["please", "thank you", "appreciate", "kindly"],
        "Urgent": ["immediately", "urgent", "asap", "quickly"],
        "Friendly": ["glad", "happy", "great", "awesome"]
    }
    detected_tones = []
    lower_text = text.lower()
    for tone, words in tone_words.items():
        if any(word in lower_text for word in words):
            detected_tones.append(tone)
    return ", ".join(detected_tones) if detected_tones else "Neutral"

def extract_keywords(text, max_keywords=8):
    kw_extractor = yake.KeywordExtractor()
    keywords = kw_extractor.extract_keywords(text)
    return [word for word, score in keywords[:max_keywords]]

from nltk.tokenize import sent_tokenize
def extractive_summary(text, n_sentences=3):
    sentences = sent_tokenize(text)
    if len(sentences) <= n_sentences:
        return text
    scores = {sent: abs(TextBlob(sent).sentiment.polarity) for sent in sentences}
    top_sentences = sorted(scores, key=scores.get, reverse=True)[:n_sentences]
    return " ".join(top_sentences)

def generate_wordcloud(text):
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    st.image(wordcloud.to_array(), use_column_width=True)

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="ChatSent Analyzer", layout="wide", page_icon="💬")

# Sidebar – Info & Credits
st.sidebar.title("💡 About the Project")
st.sidebar.info("""
**ChatSent Analyzer** is an AI-based tool that analyzes conversation text  
to detect **sentiment**, **tone**, **keywords**, and **summary**.  
Developed using:
- 🐍 Python  
- 💬 NLP (TextBlob, VADER, YAKE)  
- 🎨 Streamlit for visualization  

Created for **CloudCosmos Hackathon – Punjabi University**  
""")

st.sidebar.markdown("---")
st.sidebar.caption("Developed by: <Aditya Negi> | 2025")

# -----------------------------
# Main Page
# -----------------------------
st.markdown("<h1 style='text-align:center;'>💬 ChatSent Analyzer Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Gain instant conversational insights powered by AI</p>", unsafe_allow_html=True)
st.markdown("---")

uploaded_file = st.file_uploader("📂 Upload a .txt conversation file", type=["txt"])
user_text = ""

if uploaded_file is not None:
    user_text = uploaded_file.read().decode("utf-8")
else:
    user_text = st.text_area("✏️ Paste or type your chat conversation below:", height=220)

# -----------------------------
# Analyze Button
# -----------------------------
if st.button("🚀 Analyze Conversation"):
    if user_text.strip() == "":
        st.warning("⚠️ Please enter or upload a conversation to analyze.")
    else:
        st.success("✅ Analysis Complete!")
        st.markdown("### 🔍 Conversation Insights")

        # Sentiment, Tone, Keywords
        sentiment, score = analyze_sentiment(user_text)
        tone = detect_tone(user_text)
        keywords = extract_keywords(user_text)
        summary = extractive_summary(user_text)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Overall Sentiment")
            st.markdown(f"<h3 style='color:#00BFFF'>{sentiment}</h3>", unsafe_allow_html=True)
            st.progress(int((score + 1) * 50))  # Visual progress bar for sentiment
            st.caption(f"Confidence Score: {score}")

            st.subheader("Detected Tone")
            st.write(f"🎭 {tone}")

        with col2:
            st.subheader("Top Keywords")
            st.write(", ".join(keywords))
            st.subheader("🧾 Extractive Summary")
            st.write(summary)

        st.markdown("---")
        st.subheader("☁️ Word Cloud Representation")
        generate_wordcloud(user_text)

        # Per-speaker sentiment
        st.markdown("---")
        st.subheader("📊 Per-Speaker Sentiment Breakdown")

        lines = [line for line in user_text.split("\n") if ":" in line]
        speaker_data = []
        for line in lines:
            try:
                speaker, msg = line.split(":", 1)
                sent, scr = analyze_sentiment(msg)
                speaker_data.append({"Speaker": speaker.strip(), "Sentiment": sent, "Score": scr})
            except:
                continue

        if speaker_data:
            df = pd.DataFrame(speaker_data)
            st.dataframe(df, use_container_width=True)
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Report as CSV", csv, "sentiment_report.csv", "text/csv")

        st.markdown("---")
        st.markdown("<p style='text-align:center; color:grey;'>© 2025 ChatSent Analyzer | All Rights Reserved</p>", unsafe_allow_html=True)
