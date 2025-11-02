import streamlit as st
import joblib
import numpy as np
import string
import nltk
import gensim.downloader as api
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="Mental Health Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Enhanced UI ---
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    .stApp {
        background: transparent;
    }
    .title-text {
        color: #2d3748;
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subtitle-text {
        color: #4a5568;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #968961;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #968961;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    .stat-box {
        background: #192044;
        padding: 1rem;
        border-radius: 8px;
        border: 2px solid #e2e8f0;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# --- Preprocessing and Model Loading ---

def download_nltk_data():
    """Checks for and downloads necessary NLTK corpora if not found."""
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        with st.spinner("Downloading NLTK stopwords..."):
            nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        with st.spinner("Downloading NLTK wordnet..."):
            nltk.download('wordnet', quiet=True)

download_nltk_data()

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

@st.cache_resource
def load_word2vec_model():
    """Loads the pre-trained Word2Vec model and returns it."""
    model = api.load('glove-wiki-gigaword-100')
    return model

def preprocess_text_advanced(text):
    """Cleans and tokenizes text."""
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    if isinstance(text, str):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = text.split()
        processed_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
        return processed_tokens
    return []

def document_to_vector(doc_tokens, model):
    """Averages the word vectors for all words in a document."""
    word_vectors = [model[word] for word in doc_tokens if word in model]
    
    if not word_vectors:
        return np.zeros(model.vector_size)
        
    return np.mean(word_vectors, axis=0)

# Load models
try:
    with st.spinner("Loading Machine learnin models..."):
        model = joblib.load('final_logistic_regression_model.pkl')
        w2v_model = load_word2vec_model()
    model_loaded = True
except FileNotFoundError:
    st.error("⚠️ Model file not found. Please ensure 'final_logistic_regression_model.pkl' is in the directory.")
    model_loaded = False
    model = None
    w2v_model = None

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/brain.png", width=150)
    st.markdown("## 🧠 About This Tool")
    st.markdown("""
    This  analyzes social media posts to detect potential signs of depression or mental distress.
    
    **How it works:**
    - Uses advanced NLP techniques
    - GloVe word embeddings
    - Logistic Regression classifier
    - Real-time analysis
    """)
    
    st.markdown("---")
    st.markdown("### 📞 Resources")
    st.markdown("""
    - **Crisis Helpline**: 14416
    """)

# --- Main Content ---
col1, col2, col3 = st.columns([1, 3, 1])

with col2:
    st.markdown('<div class="content-box">', unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="title-text">🧠 Mental Health Content Analyzer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">detection of depressive content in social media posts</p>', unsafe_allow_html=True)
    
    # Example posts
    with st.expander("📝 See Example Posts"):
        st.markdown("""
        **Potentially Concerning:**
        - "I've been feeling so down and empty for weeks. Nothing brings me joy anymore."
        - "I can't see any point in anything anymore. Just want to sleep all day."
        
        **Neutral/Positive:**
        - "Had an amazing weekend with friends! Feeling grateful for the good times."
        - "Working on a new project today. Excited to see how it turns out!"
        """)
    
    st.markdown("---")
    
    # Input section
    st.markdown("### 💬 Enter Social Media Post")
    user_input = st.text_area(
        "Paste the content you'd like to analyze:",
        placeholder="Type or paste a social media post here...",
        height=150,
        help="Enter any text content from social media platforms"
    )
    
    # Character count
    if user_input:
        st.caption(f"📊 Character count: {len(user_input)} | Word count: {len(user_input.split())}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Analyze button
    analyze_button = st.button("🔍 Analyze Post", use_container_width=True)
    
    if analyze_button:
        if not model_loaded:
            st.error("⚠️ Model not loaded. Cannot perform analysis.")
        elif not user_input or user_input.strip() == "":
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("🔄 Analyzing content..."):
                # Process the input
                processed_tokens = preprocess_text_advanced(user_input)
                
                if not processed_tokens:
                    st.warning("⚠️ No valid words found after preprocessing. Please enter more meaningful content.")
                else:
                    input_vector = document_to_vector(processed_tokens, w2v_model)
                    input_vector_reshaped = input_vector.reshape(1, -1)
                    
                    # Make prediction
                    prediction = model.predict(input_vector_reshaped)
                    prediction_proba = model.predict_proba(input_vector_reshaped)
                    
                    st.markdown("---")
                    st.markdown("## 📊 Analysis Results")
                    
                    # Results display
                    col_a, col_b = st.columns(2)
                    
                    if prediction[0] == 1:
                        confidence = prediction_proba[0][1] * 100
                        
                        with col_a:
                            st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                                <h3 style="margin: 0;">⚠️ Concerning Content</h3>
                                <p style="font-size: 0.9rem; margin-top: 0.5rem;">Depressive indicators detected</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col_b:
                            st.markdown(f"""
                            <div class="metric-card">
                                <h3 style="margin: 0;">{confidence:.1f}%</h3>
                                <p style="font-size: 0.9rem; margin-top: 0.5rem;">Confidence Score</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("""
                        <div class="warning-box">
                            <h4 style="margin-top: 0;">⚠️ This post shows signs of depressive content</h4>
                            <p>The AI model has detected language patterns commonly associated with depression or mental distress. 
                            This is not a diagnosis, but may warrant attention or professional consultation.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    else:
                        confidence = prediction_proba[0][0] * 100
                        
                        with col_a:
                            st.markdown(f"""
                            <div class="metric-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
                                <h3 style="margin: 0;">✅ No Concerns Detected</h3>
                                <p style="font-size: 0.9rem; margin-top: 0.5rem;">Content appears neutral/positive</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col_b:
                            st.markdown(f"""
                            <div class="metric-card">
                                <h3 style="margin: 0;">{confidence:.1f}%</h3>
                                <p style="font-size: 0.9rem; margin-top: 0.5rem;">Confidence Score</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("""
                        <div class="info-box">
                            <h4 style="margin-top: 0;">✅ This post appears to be neutral or positive</h4>
                            <p>The AI model did not detect significant indicators of depressive content in this text.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Additional insights
                    st.markdown("### 📈 Analysis Details")
                    col_x, col_y = st.columns(2)
                    
                    with col_x:
                        st.markdown(f"""
                        <div class="stat-box">
                            <b>Processed Words:</b> {len(processed_tokens)}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col_y:
                        words_in_vocab = sum(1 for word in processed_tokens if word in w2v_model)
                        st.markdown(f"""
                        <div class="stat-box">
                            <b>Words in Vocabulary:</b> {words_in_vocab}/{len(processed_tokens)}
                        </div>
                        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)