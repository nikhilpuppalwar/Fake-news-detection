"""
Fake News Detection System - Streamlit Web Application
Multi-page app with Home, Detection, and Model Insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import clean_text, load_vectorizer

# Optional import for wordcloud
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    st.warning("⚠️ WordCloud library not available. Word cloud visualizations will be disabled.")

# Page configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
        color: #e0e0e0 !important;
    }
    
    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }
    
    /* Main Content Area */
    .main .block-container {
        background: rgba(25, 25, 40, 0.8);
        border-radius: 20px;
        padding: 2rem 3rem;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        backdrop-filter: blur(10px);
    }
    
    /* Main Header */
    .main-header {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem 0;
        filter: drop-shadow(0 0 20px rgba(168, 237, 234, 0.5));
    }
    
    /* Sub Header */
    .sub-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #a8edea;
        margin-top: 2.5rem;
        margin-bottom: 1.5rem;
        padding-left: 15px;
        border-left: 5px solid #a8edea;
        text-shadow: 0 0 10px rgba(168, 237, 234, 0.3);
    }
    
    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
        border: 2px solid rgba(102, 126, 234, 0.5);
        color: white;
        padding: 30px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4), inset 0 0 20px rgba(102, 126, 234, 0.1);
        transition: transform 0.3s ease;
        backdrop-filter: blur(10px);
    }
    .info-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.6), inset 0 0 20px rgba(102, 126, 234, 0.2);
        border-color: rgba(102, 126, 234, 0.8);
    }
    .info-box h2, .info-box h3 {
        color: #a8edea !important;
        margin-top: 0;
    }
    
    /* Warning Box */
    .warning-box {
        background: linear-gradient(135deg, rgba(240, 147, 251, 0.2) 0%, rgba(245, 87, 108, 0.2) 100%);
        border: 2px solid rgba(245, 87, 108, 0.5);
        color: white;
        padding: 25px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(245, 87, 108, 0.4), inset 0 0 20px rgba(245, 87, 108, 0.1);
        backdrop-filter: blur(10px);
    }
    
    /* Success Box */
    .success-box {
        background: linear-gradient(135deg, rgba(79, 209, 197, 0.2) 0%, rgba(72, 187, 120, 0.2) 100%);
        border: 2px solid rgba(72, 187, 120, 0.5);
        color: white;
        padding: 30px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(72, 187, 120, 0.4), inset 0 0 20px rgba(72, 187, 120, 0.1);
        transition: transform 0.3s ease;
        backdrop-filter: blur(10px);
    }
    .success-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(72, 187, 120, 0.6), inset 0 0 20px rgba(72, 187, 120, 0.2);
        border-color: rgba(72, 187, 120, 0.8);
    }
    .success-box h1, .success-box h2 {
        color: #4fd1c5 !important;
    }
    
    /* Danger Box */
    .danger-box {
        background: linear-gradient(135deg, rgba(252, 129, 129, 0.2) 0%, rgba(254, 178, 178, 0.2) 100%);
        border: 2px solid rgba(252, 129, 129, 0.5);
        color: white;
        padding: 30px;
        border-radius: 15px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(252, 129, 129, 0.4), inset 0 0 20px rgba(252, 129, 129, 0.1);
        transition: transform 0.3s ease;
        backdrop-filter: blur(10px);
    }
    .danger-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(252, 129, 129, 0.6), inset 0 0 20px rgba(252, 129, 129, 0.2);
        border-color: rgba(252, 129, 129, 0.8);
    }
    .danger-box h1, .danger-box h2 {
        color: #fc8181 !important;
    }
    
    /* Metric Card */
    .metric-card {
        background: linear-gradient(135deg, rgba(168, 237, 234, 0.1) 0%, rgba(254, 214, 227, 0.1) 100%);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        margin: 10px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.5), inset 0 0 20px rgba(168, 237, 234, 0.1);
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        border: 2px solid rgba(168, 237, 234, 0.3);
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(10px);
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        border-radius: 20px;
        background: radial-gradient(circle at top left, rgba(168, 237, 234, 0.15), transparent 70%);
        z-index: 0;
    }
    .metric-card:hover {
        transform: translateY(-12px) scale(1.05);
        box-shadow: 0 20px 40px rgba(168, 237, 234, 0.4), inset 0 0 30px rgba(168, 237, 234, 0.2);
        background: linear-gradient(135deg, rgba(168, 237, 234, 0.2) 0%, rgba(254, 214, 227, 0.2) 100%);
        border-color: rgba(168, 237, 234, 0.6);
    }
    .metric-card h3 {
        font-size: 3.5rem;
        margin: 0;
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        position: relative;
        z-index: 1;
        filter: drop-shadow(0 0 10px rgba(168, 237, 234, 0.5));
    }
    .metric-card h4 {
        color: #e0e0e0;
        font-weight: 700;
        margin: 15px 0 10px 0;
        font-size: 1.2rem;
        position: relative;
        z-index: 1;
    }
    .metric-card p {
        color: #b0b0b0;
        font-size: 0.95rem;
        line-height: 1.6;
        position: relative;
        z-index: 1;
    }
    
    /* Feature Cards */
    .feature-card {
        background: linear-gradient(135deg, rgba(25, 25, 40, 0.6) 0%, rgba(30, 30, 50, 0.6) 100%);
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.5), inset 0 0 20px rgba(168, 237, 234, 0.05);
        margin: 15px 0;
        border: 2px solid rgba(168, 237, 234, 0.3);
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(10px);
    }
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        border-radius: 15px;
        background: radial-gradient(circle at bottom right, rgba(168, 237, 234, 0.1), transparent 70%);
        z-index: 0;
    }
    .feature-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 15px 40px rgba(168, 237, 234, 0.3), inset 0 0 30px rgba(168, 237, 234, 0.1);
        background: linear-gradient(135deg, rgba(25, 25, 40, 0.8) 0%, rgba(30, 30, 50, 0.8) 100%);
        border-color: rgba(168, 237, 234, 0.6);
    }
    
    /* Buttons Enhancement */
    .stButton>button {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        color: #1a1a2e;
        border: none;
        border-radius: 10px;
        padding: 12px 30px;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(168, 237, 234, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(168, 237, 234, 0.6);
        filter: brightness(1.1);
    }
    
    /* Text Area Styling */
    .stTextArea>div>div>textarea {
        border-radius: 10px;
        border: 2px solid rgba(168, 237, 234, 0.3);
        background: rgba(25, 25, 40, 0.5);
        color: #e0e0e0;
        transition: all 0.3s ease;
    }
    .stTextArea>div>div>textarea:focus {
        border: 2px solid rgba(168, 237, 234, 0.7);
        box-shadow: 0 0 15px rgba(168, 237, 234, 0.3);
        background: rgba(25, 25, 40, 0.7);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-right: 1px solid rgba(168, 237, 234, 0.2);
    }
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    [data-testid="stSidebar"] .css-1d391kg {
        background: rgba(168, 237, 234, 0.1);
    }
    
    /* Dataframe Styling */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 5px 15px rgba(0,0,0,0.5);
        border: 1px solid rgba(168, 237, 234, 0.2);
    }
    .stDataFrame table {
        background: rgba(25, 25, 40, 0.8);
        color: #e0e0e0;
    }
    
    /* Metric Styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    [data-testid="stMetricLabel"] {
        color: #b0b0b0 !important;
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(168, 237, 234, 0.1) 0%, rgba(254, 214, 227, 0.1) 100%);
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid rgba(168, 237, 234, 0.3);
        color: #e0e0e0 !important;
    }
    .streamlit-expanderHeader:hover {
        border-color: rgba(168, 237, 234, 0.5);
    }
    
    /* Progress Bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #a8edea 0%, #fed6e3 100%);
    }
    
    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .main-header, .sub-header, .info-box, .success-box, .danger-box {
        animation: fadeIn 0.6s ease-out;
    }
    </style>
""", unsafe_allow_html=True)


# Load models and vectorizer
@st.cache_resource
def load_models():
    """Load all trained models and vectorizer"""
    models = {}
    model_files = {
        'Logistic Regression': 'models/logistic_regression.pkl',
        'Decision Tree': 'models/decision_tree.pkl',
        'Gradient Boost': 'models/gradient_boost.pkl',
        'Random Forest': 'models/random_forest.pkl'
    }
    
    for name, filepath in model_files.items():
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                models[name] = pickle.load(f)
    
    vectorizer = None
    if os.path.exists('models/tfidf_vectorizer.pkl'):
        vectorizer = load_vectorizer('models/tfidf_vectorizer.pkl')
    
    return models, vectorizer


@st.cache_data
def load_metrics():
    """Load saved metrics"""
    metrics_df = None
    confusion_matrices = None
    
    if os.path.exists('metrics/model_metrics.csv'):
        metrics_df = pd.read_csv('metrics/model_metrics.csv')
    
    if os.path.exists('metrics/confusion_matrices.pkl'):
        with open('metrics/confusion_matrices.pkl', 'rb') as f:
            confusion_matrices = pickle.load(f)
    
    return metrics_df, confusion_matrices


@st.cache_data
def load_dataset_stats():
    """Load and analyze the dataset for insights"""
    try:
        data_fake = pd.read_csv('Fake-News-Detection-main/Fake-News-Detection-main/Datasets/Fake.csv')
        data_true = pd.read_csv('Fake-News-Detection-main/Fake-News-Detection-main/Datasets/True.csv')
        return data_fake, data_true
    except:
        return None, None


def predict_news(text, models, vectorizer):
    """Predict if news is fake or real using all models"""
    # Clean the text
    cleaned_text = clean_text(text)
    
    # Vectorize
    text_vec = vectorizer.transform([cleaned_text])
    
    # Get predictions from all models
    predictions = {}
    probabilities = {}
    
    for name, model in models.items():
        pred = model.predict(text_vec)[0]
        predictions[name] = pred
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            prob = model.predict_proba(text_vec)[0]
            probabilities[name] = {
                'Fake': prob[0] * 100,
                'Real': prob[1] * 100
            }
    
    return predictions, probabilities


def get_final_verdict(predictions):
    """Get final verdict based on majority voting"""
    fake_count = sum(1 for pred in predictions.values() if pred == 0)
    real_count = sum(1 for pred in predictions.values() if pred == 1)
    
    if fake_count > real_count:
        return "FAKE NEWS", fake_count, real_count
    else:
        return "REAL NEWS", fake_count, real_count


# ============================================
# HOME PAGE
# ============================================
def home_page():
    st.markdown('<div class="main-header">📰 Fake News Detection System</div>', unsafe_allow_html=True)
    
    # Introduction
    st.markdown("""
    <div class="info-box">
        <h2>🎯 Welcome to the Fake News Detection System</h2>
        <p style="font-size: 1.1rem;">
        In today's digital age, misinformation spreads faster than ever. This intelligent system uses 
        advanced machine learning algorithms to help you identify potentially fake news articles.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Two columns for introduction
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3 style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.5rem; font-weight: 700; margin-bottom: 15px; position: relative; z-index: 1;">🔍 What is Fake News?</h3>
            <p style="font-size: 1.05rem; line-height: 1.6; color: #e0e0e0; margin-bottom: 15px; position: relative; z-index: 1;">
            Fake news refers to misinformation or disinformation presented as legitimate news. 
            It can include:
            </p>
            <ul style="font-size: 1rem; line-height: 1.9; color: #c0c0c0; position: relative; z-index: 1;">
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Fabricated content:</strong> Completely false information</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Manipulated content:</strong> Genuine information altered to deceive</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Misleading content:</strong> True information used in wrong context</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Imposter content:</strong> Impersonation of genuine sources</li>
            </ul>
        </div>
        
        <div class="feature-card" style="margin-top: 20px;">
            <h3 style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.5rem; font-weight: 700; margin-bottom: 15px; position: relative; z-index: 1;">🎯 Why It Matters</h3>
            <ul style="font-size: 1rem; line-height: 1.9; color: #c0c0c0; position: relative; z-index: 1;">
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Public Opinion:</strong> Influences political views and decisions</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Democracy:</strong> Threatens informed democratic participation</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Trust:</strong> Erodes confidence in legitimate media</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Safety:</strong> Can cause real-world harm and panic</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3 style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.5rem; font-weight: 700; margin-bottom: 15px; position: relative; z-index: 1;">🤖 Our Solution</h3>
            <p style="font-size: 1.05rem; line-height: 1.6; color: #e0e0e0; margin-bottom: 15px; position: relative; z-index: 1;">
            This system employs <strong style="color: #a8edea;">four powerful machine learning models:</strong>
            </p>
            <ol style="font-size: 1rem; line-height: 1.9; color: #c0c0c0; position: relative; z-index: 1;">
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Logistic Regression</strong> - Fast and interpretable</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Decision Tree</strong> - Rule-based classification</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Gradient Boost</strong> - Advanced ensemble technique</li>
                <li style="margin-bottom: 8px;"><strong style="color: #a8edea;">Random Forest</strong> - Robust aggregated predictions</li>
            </ol>
        </div>
        
        <div class="feature-card" style="margin-top: 20px;">
            <h3 style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 1.5rem; font-weight: 700; margin-bottom: 15px; position: relative; z-index: 1;">✨ Key Features</h3>
            <ul style="font-size: 1rem; line-height: 1.9; color: #c0c0c0; position: relative; z-index: 1;">
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Real-time Detection:</strong> Instant analysis of news articles</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Multi-Model Approach:</strong> Consensus from 4 algorithms</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Confidence Scores:</strong> Probability-based predictions</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Detailed Insights:</strong> Performance metrics & visualizations</li>
                <li style="margin-bottom: 8px;"><strong style="color: #fed6e3;">Easy to Use:</strong> Simple text input or CSV upload</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # System Overview
    st.markdown("---")
    st.markdown('<div class="sub-header">🔬 How It Works</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>1️⃣</h3>
            <h4>Input</h4>
            <p>Enter news text or upload CSV file</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>2️⃣</h3>
            <h4>Preprocessing</h4>
            <p>Clean and vectorize the text</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>3️⃣</h3>
            <h4>Analysis</h4>
            <p>Run through 4 ML models</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>4️⃣</h3>
            <h4>Verdict</h4>
            <p>Get final classification</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Statistics
    st.markdown("---")
    data_fake, data_true = load_dataset_stats()
    if data_fake is not None and data_true is not None:
        st.markdown('<div class="sub-header">📊 Dataset Statistics</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Articles", f"{len(data_fake) + len(data_true):,}")
        with col2:
            st.metric("Fake News Articles", f"{len(data_fake):,}")
        with col3:
            st.metric("Real News Articles", f"{len(data_true):,}")
    
    # Call to action
    st.markdown("---")
    st.markdown("""
    <div class="success-box" style="text-align: center;">
        <h2>🚀 Ready to Get Started?</h2>
        <p style="font-size: 1.2rem;">
        Use the sidebar to navigate to the <strong>News Detection</strong> page and start analyzing articles,
        or visit <strong>Model Insights</strong> to see detailed performance metrics.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================
# NEWS DETECTION PAGE
# ============================================
def detection_page():
    st.markdown('<div class="main-header">🔍 News Detection</div>', unsafe_allow_html=True)
    
    # Load models
    models, vectorizer = load_models()
    
    if not models or vectorizer is None:
        st.error("⚠️ Models not found! Please train the models first by running: `python train_models.py`")
        return
    
    st.success(f"✅ {len(models)} models loaded successfully!")
    
    # Input method selection
    st.markdown('<div class="sub-header">📝 Choose Input Method</div>', unsafe_allow_html=True)
    
    input_method = st.radio(
        "How would you like to input the news?",
        ["Text Input", "CSV File Upload"],
        horizontal=True
    )
    
    st.markdown("---")
    
    # TEXT INPUT METHOD
    if input_method == "Text Input":
        st.markdown("### ✍️ Enter News Article")
        
        news_text = st.text_area(
            "Paste the news article text below:",
            height=250,
            placeholder="Enter the news article you want to check..."
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            analyze_button = st.button("🔍 Analyze News", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
        
        if analyze_button and news_text.strip():
            with st.spinner("Analyzing news article..."):
                # Get predictions
                predictions, probabilities = predict_news(news_text, models, vectorizer)
                
                # Get final verdict
                verdict, fake_votes, real_votes = get_final_verdict(predictions)
                
                # Display results
                st.markdown("---")
                st.markdown('<div class="sub-header">📊 Analysis Results</div>', unsafe_allow_html=True)
                
                # Majority Voting Summary with Visual
                st.markdown("### 🗳️ Majority Voting Results")
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col1:
                    st.metric("🚫 Votes for FAKE", fake_votes, delta=None)
                
                with col2:
                    # Visual voting bar
                    total_votes = fake_votes + real_votes
                    fake_percentage = (fake_votes / total_votes) * 100
                    real_percentage = (real_votes / total_votes) * 100
                    
                    st.markdown("**Vote Distribution:**")
                    vote_fig = go.Figure(go.Bar(
                        x=[fake_votes, real_votes],
                        y=['Votes'],
                        orientation='h',
                        text=[f"{fake_votes} votes ({fake_percentage:.0f}%)", 
                              f"{real_votes} votes ({real_percentage:.0f}%)"],
                        textposition='inside',
                        marker=dict(color=['#EF5350', '#66BB6A']),
                        hoverinfo='text',
                        hovertext=[f"Fake: {fake_votes} votes", f"Real: {real_votes} votes"]
                    ))
                    vote_fig.update_layout(
                        height=80,
                        margin=dict(l=0, r=0, t=0, b=0),
                        showlegend=False,
                        xaxis=dict(showticklabels=False, showgrid=False),
                        yaxis=dict(showticklabels=False),
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(vote_fig, use_container_width=True, key="vote_distribution")
                
                with col3:
                    st.metric("✅ Votes for REAL", real_votes, delta=None)
                
                # Final Verdict with larger emphasis
                st.markdown("---")
                if verdict == "FAKE NEWS":
                    st.markdown(f"""
                    <div class="danger-box">
                        <h1 style="color: white; text-align: center; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">⚠️ {verdict}</h1>
                        <p style="text-align: center; font-size: 1.4rem; margin-top: 15px; color: white;">
                        <strong>{fake_votes} out of 4 models</strong> classified this as FAKE NEWS
                        </p>
                        <p style="text-align: center; font-size: 1.1rem; color: rgba(255,255,255,0.9); margin-top: 10px;">
                        📊 Based on majority voting from all ML models
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="success-box">
                        <h1 style="color: white; text-align: center; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">✅ {verdict}</h1>
                        <p style="text-align: center; font-size: 1.4rem; margin-top: 15px; color: white;">
                        <strong>{real_votes} out of 4 models</strong> classified this as REAL NEWS
                        </p>
                        <p style="text-align: center; font-size: 1.1rem; color: rgba(255,255,255,0.9); margin-top: 10px;">
                        📊 Based on majority voting from all ML models
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Individual Model Results in a clearer table format
                st.markdown("---")
                st.markdown("### 🤖 All Model Predictions")
                
                # Create a summary table
                model_results = []
                for model_name, pred in predictions.items():
                    result = {
                        'Model': model_name,
                        'Prediction': '🚫 FAKE' if pred == 0 else '✅ REAL',
                        'Vote': 'Fake' if pred == 0 else 'Real'
                    }
                    
                    if model_name in probabilities:
                        prob_data = probabilities[model_name]
                        result['Fake Confidence'] = f"{prob_data['Fake']:.2f}%"
                        result['Real Confidence'] = f"{prob_data['Real']:.2f}%"
                    else:
                        result['Fake Confidence'] = 'N/A'
                        result['Real Confidence'] = 'N/A'
                    
                    model_results.append(result)
                
                results_df = pd.DataFrame(model_results)
                
                # Display as styled dataframe
                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Model": st.column_config.TextColumn("Model Name", width="medium"),
                        "Prediction": st.column_config.TextColumn("Prediction", width="medium"),
                        "Vote": st.column_config.TextColumn("Vote", width="small"),
                        "Fake Confidence": st.column_config.TextColumn("Fake %", width="small"),
                        "Real Confidence": st.column_config.TextColumn("Real %", width="small"),
                    }
                )
                
                # Detailed view in expanders
                st.markdown("### 📊 Detailed Model Analysis")
                
                for model_name, pred in predictions.items():
                    with st.expander(f"**{model_name}** - {'🚫 FAKE' if pred == 0 else '✅ REAL'}"):
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            if pred == 0:
                                st.markdown("**Prediction:** 🚫 FAKE NEWS")
                                st.markdown(f"**Vote Contribution:** Adds 1 vote to FAKE")
                            else:
                                st.markdown("**Prediction:** ✅ REAL NEWS")
                                st.markdown(f"**Vote Contribution:** Adds 1 vote to REAL")
                        
                        with col2:
                            if model_name in probabilities:
                                prob_data = probabilities[model_name]
                                st.markdown(f"**Confidence Scores:**")
                                
                                # Visual confidence bars
                                conf_fig = go.Figure()
                                conf_fig.add_trace(go.Bar(
                                    x=[prob_data['Fake'], prob_data['Real']],
                                    y=['Fake', 'Real'],
                                    orientation='h',
                                    text=[f"{prob_data['Fake']:.2f}%", f"{prob_data['Real']:.2f}%"],
                                    textposition='inside',
                                    marker=dict(color=['#EF5350', '#66BB6A'])
                                ))
                                conf_fig.update_layout(
                                    height=150,
                                    margin=dict(l=0, r=0, t=0, b=0),
                                    showlegend=False,
                                    xaxis=dict(range=[0, 100], title="Confidence (%)"),
                                    yaxis=dict(title="")
                                )
                                st.plotly_chart(conf_fig, use_container_width=True, key=f"conf_{model_name}")
                
        elif analyze_button:
            st.warning("⚠️ Please enter some text to analyze.")
    
    # CSV FILE UPLOAD METHOD
    else:
        st.markdown("### 📁 Upload CSV File")
        
        st.markdown("""
        <div class="info-box">
            <h3 style="color: white; margin-top: 0;">📋 CSV Format Requirements</h3>
            <ul style="color: white; font-size: 1.05rem; line-height: 1.8;">
                <li>Must have a column named <strong>'text'</strong> containing the news articles</li>
                <li>Each row will be analyzed separately</li>
                <li>Results will be displayed in a table format</li>
                <li>You can download the results as a CSV file</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                if 'text' not in df.columns:
                    st.error("❌ CSV must have a 'text' column!")
                    return
                
                st.success(f"✅ Loaded {len(df)} articles from CSV")
                
                if st.button("🔍 Analyze All Articles", type="primary"):
                    results = []
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, text in enumerate(df['text']):
                        status_text.text(f"Analyzing article {idx + 1} of {len(df)}...")
                        progress_bar.progress((idx + 1) / len(df))
                        
                        predictions, probabilities = predict_news(str(text), models, vectorizer)
                        verdict, fake_votes, real_votes = get_final_verdict(predictions)
                        
                        results.append({
                            'Article #': idx + 1,
                            'Text Preview': str(text)[:100] + '...',
                            'Final Verdict': verdict,
                            'Fake Votes': fake_votes,
                            'Real Votes': real_votes,
                            'LR Prediction': 'Fake' if predictions['Logistic Regression'] == 0 else 'Real',
                            'DT Prediction': 'Fake' if predictions['Decision Tree'] == 0 else 'Real',
                            'GB Prediction': 'Fake' if predictions['Gradient Boost'] == 0 else 'Real',
                            'RF Prediction': 'Fake' if predictions['Random Forest'] == 0 else 'Real'
                        })
                    
                    status_text.text("Analysis complete!")
                    progress_bar.empty()
                    
                    # Display results
                    results_df = pd.DataFrame(results)
                    
                    st.markdown("---")
                    st.markdown("### 📊 Analysis Results")
                    
                    # Summary metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Articles", len(results_df))
                    with col2:
                        fake_count = len(results_df[results_df['Final Verdict'] == 'FAKE NEWS'])
                        st.metric("Fake News Detected", fake_count)
                    with col3:
                        real_count = len(results_df[results_df['Final Verdict'] == 'REAL NEWS'])
                        st.metric("Real News Detected", real_count)
                    
                    # Results table
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Download button
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="fake_news_detection_results.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")


# ============================================
# MODEL INSIGHTS PAGE
# ============================================
def insights_page():
    st.markdown('<div class="main-header">📈 Model Insights</div>', unsafe_allow_html=True)
    
    # Load metrics
    metrics_df, confusion_matrices = load_metrics()
    
    if metrics_df is None:
        st.error("⚠️ Metrics not found! Please train the models first by running: `python train_models.py`")
        return
    
    # Model Performance Comparison
    st.markdown('<div class="sub-header">🏆 Model Performance Comparison</div>', unsafe_allow_html=True)
    
    # Metrics table
    st.dataframe(
        metrics_df.style.format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}'
        }).background_gradient(cmap='RdYlGn', subset=['Accuracy', 'Precision', 'Recall', 'F1-Score']),
        use_container_width=True
    )
    
    # Performance visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy comparison
        fig_acc = px.bar(
            metrics_df,
            x='Model',
            y='Accuracy',
            title='Model Accuracy Comparison',
            color='Accuracy',
            color_continuous_scale='Blues',
            text='Accuracy'
        )
        fig_acc.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig_acc.update_layout(showlegend=False, yaxis_range=[0.9, 1.0])
        st.plotly_chart(fig_acc, use_container_width=True)
    
    with col2:
        # F1-Score comparison
        fig_f1 = px.bar(
            metrics_df,
            x='Model',
            y='F1-Score',
            title='Model F1-Score Comparison',
            color='F1-Score',
            color_continuous_scale='Greens',
            text='F1-Score'
        )
        fig_f1.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig_f1.update_layout(showlegend=False, yaxis_range=[0.9, 1.0])
        st.plotly_chart(fig_f1, use_container_width=True)
    
    # All metrics comparison
    st.markdown("### 📊 Comprehensive Metrics Comparison")
    
    metrics_melted = metrics_df.melt(id_vars=['Model'], var_name='Metric', value_name='Score')
    fig_all = px.bar(
        metrics_melted,
        x='Model',
        y='Score',
        color='Metric',
        barmode='group',
        title='All Metrics by Model',
        text='Score'
    )
    fig_all.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig_all.update_layout(yaxis_range=[0.9, 1.0])
    st.plotly_chart(fig_all, use_container_width=True)
    
    # Confusion Matrices
    if confusion_matrices:
        st.markdown("---")
        st.markdown('<div class="sub-header">🎯 Confusion Matrices</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        models_list = list(confusion_matrices.keys())
        
        for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
            with col1 if idx % 2 == 0 else col2:
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                            xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
                ax.set_title(f'{model_name}', fontsize=14, fontweight='bold')
                ax.set_ylabel('Actual', fontsize=12)
                ax.set_xlabel('Predicted', fontsize=12)
                st.pyplot(fig)
                plt.close()
    
    # Dataset Analysis
    st.markdown("---")
    st.markdown('<div class="sub-header">📊 Dataset Analysis</div>', unsafe_allow_html=True)
    
    data_fake, data_true = load_dataset_stats()
    
    if data_fake is not None and data_true is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            # Distribution pie chart
            dist_data = pd.DataFrame({
                'Category': ['Fake News', 'Real News'],
                'Count': [len(data_fake), len(data_true)]
            })
            
            fig_pie = px.pie(
                dist_data,
                values='Count',
                names='Category',
                title='Distribution of Fake vs Real News',
                color='Category',
                color_discrete_map={'Fake News': '#EF5350', 'Real News': '#66BB6A'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Article counts
            st.markdown("### 📈 Dataset Statistics")
            st.metric("Total Articles", f"{len(data_fake) + len(data_true):,}")
            st.metric("Fake News Articles", f"{len(data_fake):,}")
            st.metric("Real News Articles", f"{len(data_true):,}")
            
            fake_percentage = (len(data_fake) / (len(data_fake) + len(data_true))) * 100
            st.metric("Fake News Percentage", f"{fake_percentage:.2f}%")
        
        # Word clouds
        if WORDCLOUD_AVAILABLE:
            st.markdown("### ☁️ Word Clouds")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Fake News Word Cloud**")
                fake_text = ' '.join(data_fake['text'].head(500).astype(str))
                fake_text = clean_text(fake_text)
                
                if len(fake_text) > 0:
                    wordcloud_fake = WordCloud(
                        width=600,
                        height=400,
                        background_color='white',
                        colormap='Reds',
                        max_words=100
                    ).generate(fake_text)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.imshow(wordcloud_fake, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    plt.close()
            
            with col2:
                st.markdown("**Real News Word Cloud**")
                true_text = ' '.join(data_true['text'].head(500).astype(str))
                true_text = clean_text(true_text)
                
                if len(true_text) > 0:
                    wordcloud_true = WordCloud(
                        width=600,
                        height=400,
                        background_color='white',
                        colormap='Greens',
                        max_words=100
                    ).generate(true_text)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.imshow(wordcloud_true, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    plt.close()
        else:
            st.info("💡 Word cloud visualization requires the 'wordcloud' package. Install it with: `pip install wordcloud` (requires C++ Build Tools on Windows)")


# ============================================
# MAIN APP
# ============================================
def main():
    # Sidebar navigation
    st.sidebar.title("📱 Navigation")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Go to:",
        ["🏠 Home", "🔍 News Detection", "📈 Model Insights"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 📖 About
    
    This system uses **4 machine learning models** to detect fake news:
    
    - Logistic Regression
    - Decision Tree
    - Gradient Boost
    - Random Forest
    
    ### 👨‍💻 How to Use
    
    1. **Home**: Learn about fake news detection
    2. **Detection**: Analyze news articles
    3. **Insights**: View model performance
    
    ### ⚙️ Tech Stack
    
    - Python
    - Streamlit
    - Scikit-learn
    - Plotly
    - NLTK
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 **Tip**: Always verify important news from multiple trusted sources!")
    
    # Route to appropriate page
    if page == "🏠 Home":
        home_page()
    elif page == "🔍 News Detection":
        detection_page()
    elif page == "📈 Model Insights":
        insights_page()


if __name__ == "__main__":
    main()

