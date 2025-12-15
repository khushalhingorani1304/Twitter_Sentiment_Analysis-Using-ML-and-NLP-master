import streamlit as st
import joblib
import re
import nltk
from nltk.stem.porter import PorterStemmer
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# UI Layer (Must be first)
st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🐦")

# Download nltk data (if not present) - quiet code
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Load Legacy Artifacts (ML)
@st.cache_resource
def load_ml_artifacts():
    """
    Loads the trained traditional Machine Learning model and vectorizer.
    
    Returns:
        tuple: (model, vectorizer) or (None, None) if not found.
    """
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        return None, None

# Load Transformer Artifacts
@st.cache_resource
def load_transformer_artifacts():
    """
    Loads the fine-tuned DistilBERT model and tokenizer.
    
    Returns:
        tuple: (tokenizer, model) or (None, None) if not found.
    """
    try:
        # Load from local fine-tuned directory
        tokenizer = DistilBertTokenizer.from_pretrained("./transformer_model")
        model = DistilBertForSequenceClassification.from_pretrained("./transformer_model")
        return tokenizer, model
    except OSError:
        return None, None

from config import HATE_SPEECH_KEYWORDS

def check_explicit_hate_speech(text):
    """
    Checks if the text contains any word from the hate speech blocklist.
    
    Args:
        text (str): The input text to check.
        
    Returns:
        tuple: (bool, str or None) - True and the word if found, else False and None.
    """
    text = text.lower()
    for word in HATE_SPEECH_KEYWORDS:
        pattern = r"\b" + re.escape(word) + r"\b"
        if re.search(pattern, text):
            return True, word
    return False, None

# Preprocessing Function (Simplified for single input - ML Only)
def process_tweet_ml(tweet):
    """
    Preprocesses a single tweet for the traditional ML model.
    Applies the same preprocessing steps as used in training:
    - Removes user handles.
    - Removes special characters.
    - Removes short words.
    - Stems words.
    
    Args:
        tweet (str): Raw tweet text.
        
    Returns:
        str: Processed tweet text.
    """
    tweet = re.sub(r"@[\w]*", "", tweet)
    tweet = re.sub(r"[^a-zA-Z#]", " ", tweet)
    tweet = ' '.join([w for w in tweet.split() if len(w) > 3])
    tokenized_tweet = tweet.split()
    stemmer = PorterStemmer()
    tokenized_tweet = [stemmer.stem(i) for i in tokenized_tweet]
    return ' '.join(tokenized_tweet)

# UI Structure
st.title("🐦 Twitter Sentiment Analysis")
st.markdown("Predict whether a tweet contains **Hate Speech** or is **Safe**.")

# Sidebar
st.sidebar.header("Model Selection")
model_type = st.sidebar.radio("Choose Model:", ["Traditional ML (LR/SVM)", "Transformer (DistilBERT)"])

# Logic based on selection
if model_type == "Traditional ML (LR/SVM)":
    # Load ML artifacts
    ml_model, vectorizer = load_ml_artifacts()
    
    if ml_model is None or vectorizer is None:
        st.error("ML Artifacts (`model.pkl`, `vectorizer.pkl`) not found! Run `train_model.py`.")
    else:
        st.sidebar.success("ML Model Loaded")
        user_input = st.text_area("Enter a tweet:", height=150)
        
        if st.button("Analyze (ML)"):
            if not user_input.strip():
                st.warning("Enter text.")
            else:
                with st.spinner("Analyzing with ML..."):
                    # 0. Keyword Check
                    is_explicit, word = check_explicit_hate_speech(user_input)
                    if is_explicit:
                         st.error(f"🚨 **Hate Speech Detected** (Explicit Keyword: '{word}')")
                    else:
                        # 1. Preprocess
                        processed_text = process_tweet_ml(user_input)
                        # 2. Vectorize
                        vectorized_text = vectorizer.transform([processed_text])
                        # 3. Predict
                        probs = ml_model.predict_proba(vectorized_text)
                        prob_hate = probs[0][1]
                        
                        if prob_hate >= 0.4:
                            st.error(f"🚨 **Hate Speech Detected** \n\nConfidence: {prob_hate:.2%}")
                        else:
                            st.success(f"✅ **Safe** \n\nConfidence: {1-prob_hate:.2%}")

elif model_type == "Transformer (DistilBERT)":
    # Load Transformer artifacts
    tokenizer, trans_model = load_transformer_artifacts()
    
    if tokenizer is None or trans_model is None:
        st.error("Transformer model not found at `./transformer_model`! Run `train_transformer.py`.")
        st.info("Tip: You need to fine-tune the model first.")
    else:
        st.sidebar.success("Transformer Model Loaded")
        user_input = st.text_area("Enter a tweet:", height=150)
        
        if st.button("Analyze (Transformer)"):
            if not user_input.strip():
                st.warning("Enter text.")
            else:
                with st.spinner("Analyzing with DistilBERT..."):
                     # 0. Keyword Check
                    is_explicit, word = check_explicit_hate_speech(user_input)
                    if is_explicit:
                         st.error(f"🚨 **Hate Speech Detected** (Explicit Keyword: '{word}')")
                    else:
                        # 1. Tokenize
                        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, max_length=128)
                        # 2. Inference
                        with torch.no_grad():
                            outputs = trans_model(**inputs)
                        
                        # 3. Probabilities
                        probs = F.softmax(outputs.logits, dim=1)
                        prob_hate = probs[0][1].item()
                        
                        if prob_hate >= 0.4:
                            st.error(f"🚨 **Hate Speech Detected** \n\nConfidence: {prob_hate:.2%}")
                        else:
                            st.success(f"✅ **Safe** \n\nConfidence: {1-prob_hate:.2%}")

st.markdown("---")
st.caption("Select the model from the sidebar.")
