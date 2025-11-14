# streamlit run 2-app.py

import streamlit as st
import os
import torch
from transformers import pipeline
import boto3

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .subheader {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton button {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .success-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .info-box {
        padding: 1rem;
        border-radius: 8px;
        background-color: #e2e3e5;
        border: 1px solid #d6d8db;
        color: #383d41;
    }
    .sentiment-positive {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# AWS Configuration
bucket_name = "mlops-by-siwar"
local_path = 'tinybert-sentiment-analysis'
s3_prefix = 'ml-models/tinybert-sentiment-analysis/'

# Initialize S3 with secrets
@st.cache_resource
def initialize_s3():
    return boto3.client('s3',
        aws_access_key_id=st.secrets["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=st.secrets["AWS_SECRET_ACCESS_KEY"],
        region_name=st.secrets["AWS_DEFAULT_REGION"]
    )

s3 = initialize_s3()

def download_dir(local_path, s3_prefix):
    os.makedirs(local_path, exist_ok=True)
    paginator = s3.get_paginator('list_objects_v2')
    for result in paginator.paginate(Bucket=bucket_name, Prefix=s3_prefix):
        if 'Contents' in result:
            for key in result['Contents']:
                s3_key = key['Key']
                local_file = os.path.join(local_path, os.path.relpath(s3_key, s3_prefix))
                s3.download_file(bucket_name, s3_key, local_file)

# Header Section
st.markdown('<div class="main-header">🧠 Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="subheader">Analyze the sentiment of your text using advanced AI models</div>', unsafe_allow_html=True)

# Initialize session state for model download status
if 'model_downloaded' not in st.session_state:
    st.session_state.model_downloaded = False

# Sidebar for additional information
with st.sidebar:
    st.header("About")
    st.info("""
    This application uses TinyBERT model for sentiment analysis. 
    The model classifies text as positive or negative sentiment.
    
    **How to use:**
    1. Download the model (first time only)
    2. Enter your text in the text area
    3. Click 'Analyze Sentiment' to get results
    """)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📥 Model Setup")
    if not st.session_state.model_downloaded:
        if st.button("Download Model", type="primary", use_container_width=True):
            with st.spinner("🔄 Downloading model... This may take a few moments."):
                try:
                    download_dir(local_path, s3_prefix)
                    st.session_state.model_downloaded = True
                    st.success("✅ Model downloaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error downloading model: {str(e)}")
    else:
        st.markdown('<div class="success-box">✅ Model ready for analysis</div>', unsafe_allow_html=True)

with col2:
    st.subheader("ℹ️ Status")
    device = "GPU 🚀" if torch.cuda.is_available() else "CPU ⚡"
    st.metric("Computation Device", device)

# Sentiment Analysis Section
st.markdown("---")
st.subheader("🔍 Analyze Your Text")

text = st.text_area(
    "Enter your text for sentiment analysis:",
    placeholder="Type your review, comment, or any text here...",
    height=120,
    help="The model will analyze the sentiment of this text"
)

col3, col4 = st.columns([3, 1])
with col3:
    analyze_btn = st.button(
        "Analyze Sentiment", 
        type="primary", 
        disabled=not st.session_state.model_downloaded,
        use_container_width=True
    )
with col4:
    clear_btn = st.button("Clear", use_container_width=True)

if clear_btn:
    st.rerun()

if analyze_btn and text.strip():
    with st.spinner("🔍 Analyzing sentiment..."):
        try:
            device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            classifier = pipeline('text-classification', model=local_path, device=device)
            output = classifier(text)
            
            # Display results in a more user-friendly way
            st.markdown("---")
            st.subheader("📊 Analysis Results")
            
            sentiment = output[0]['label']
            confidence = output[0]['score']
            
            # Create columns for results
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                if sentiment.upper() == 'POSITIVE':
                    st.markdown(f'<div class="sentiment-positive">Positive Sentiment</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="sentiment-negative">Negative Sentiment</div>', unsafe_allow_html=True)
            
            with result_col2:
                st.metric("Confidence Score", f"{confidence:.2%}")
            
            # Progress bar for confidence
            st.progress(float(confidence))
            
            # Raw output (collapsible)
            with st.expander("View raw model output"):
                st.json(output)
                
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            st.info("Please ensure the model is downloaded correctly.")

elif analyze_btn and not text.strip():
    st.warning("⚠️ Please enter some text to analyze.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Built with Streamlit & Transformers</div>", 
    unsafe_allow_html=True
)