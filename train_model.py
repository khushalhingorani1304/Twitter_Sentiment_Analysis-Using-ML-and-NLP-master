import pandas as pd
import numpy as np
import re
import nltk
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
import joblib
import argparse

def load_and_preprocess_data():
    """
    Loads and preprocesses data for traditional machine learning models.
    
    Operations:
        1. Loads 'train_E6oV3lV.csv' and 'labeled_data.csv'.
        2. Unifies the label schema: 
            - Original data: 'label' (0 or 1).
            - New data: 'class' (0, 1, 2) -> mapped to 0 (Safe) or 1 (Unsafe).
        3. Combines both datasets.
        4. Applies text preprocessing:
            - Removes user mentions (@user).
            - Removes special characters (keeping only a-z, A-Z, #).
            - Removes words shorter than 3 characters.
            - Applies Porter Stemming.
            
    Returns:
        pd.DataFrame: A DataFrame containing the preprocessed 'tidy_tweet' and 'label'.
    """
    # Load Data
    print("Loading data...")
    try:
        train_original = pd.read_csv('Data/train_E6oV3lV.csv')
        train_new = pd.read_csv('Data/labeled_data.csv')
    except FileNotFoundError:
        print("Error: One or more data files not found in 'Data/'. Please check the file path.")
        exit(1)

    # Pre-process new data to match format
    # labeled_data.csv columns: count, hate_speech, offensive_language, neither, class, tweet
    # Mapping: 0 (Hate), 1 (Offensive) -> 1 (Racist/Sexist/Unsafe) in our model
    #          2 (Neither) -> 0 (Safe) in our model

    train_new['label'] = train_new['class'].apply(lambda x: 1 if x in [0, 1] else 0)
    train_new = train_new[['tweet', 'label']] # Keep only relevant columns

    # Combine datasets
    print(f"Original dataset size: {len(train_original)}")
    print(f"New dataset size: {len(train_new)}")
    train = pd.concat([train_original[['tweet', 'label']], train_new], ignore_index=True)
    print(f"Combined dataset size: {len(train)}")

    # Preprocessing Function
    def remove_pattern(input_txt, pattern):
        r = re.findall(pattern, str(input_txt))
        for i in r:
            input_txt = re.sub(i, '', input_txt)
        return input_txt

    print("Preprocessing text...")
    # 1. Remove @user
    train['tidy_tweet'] = np.vectorize(remove_pattern)(train['tweet'], "@[\w]*")

    # 2. Remove special characters etc.
    train['tidy_tweet'] = train['tidy_tweet'].str.replace("[^a-zA-Z#]", " ", regex=True)

    # 3. Remove short words
    train['tidy_tweet'] = train['tidy_tweet'].apply(lambda x: ' '.join([w for w in x.split() if len(w)>3]))

    # 4. Tokenization and Stemming
    tokenized_tweet = train['tidy_tweet'].apply(lambda x: x.split())
    try:
        stemmer = PorterStemmer()
        tokenized_tweet = tokenized_tweet.apply(lambda x: [stemmer.stem(i) for i in x])
    except Exception as e:
        print(f"Warning during stemming: {e}")
    
    # 5. Join back
    train['tidy_tweet'] = tokenized_tweet.apply(lambda x: ' '.join(x))
    
    return train

def extract_features(train_df):
    """
    Vectorizes the preprocessed text using TF-IDF.
    
    Args:
        train_df (pd.DataFrame): DataFrame containing 'tidy_tweet'.
        
    Returns:
        tuple: (tfidf_matrix, vectorizer_object)
    """
    # Feature Extraction
    print("Vectorizing text (TF-IDF)...")
    tfidf_vectorizer = TfidfVectorizer(max_df=0.90, min_df=2, max_features=5000, stop_words='english')
    # Fit and transform
    tfidf = tfidf_vectorizer.fit_transform(train_df['tidy_tweet'])
    return tfidf, tfidf_vectorizer

def train_eval(model_type, tfidf, labels):
    """
    Trains and evaluates the selected machine learning model.
    Also retrains on the full dataset for final artifact generation.
    
    Args:
        model_type (str): 'lr' (Logistic Regression) or 'svm' (Support Vector Machine).
        tfidf (scipy.sparse.csr_matrix): TF-IDF features.
        labels (pd.Series): Target labels.
        
    Returns:
        model: The trained model object.
    """
    print(f"Training {model_type} model...")
    # Splitting for local validation score
    xtrain, xvalid, ytrain, yvalid = train_test_split(tfidf, labels, random_state=42, test_size=0.3)
    
    if model_type == 'lr':
        model = LogisticRegression(class_weight='balanced')
    elif model_type == 'svm':
        # LinearSVC does not support predict_proba, so we use CalibratedClassifierCV
        svc = LinearSVC(class_weight='balanced', random_state=42)
        model = CalibratedClassifierCV(svc) 
    else:
        raise ValueError("Invalid model type provided.")

    model.fit(xtrain, ytrain)
    
    # Validation
    prediction = model.predict(xvalid)
    # Convert to int if needed, though predict usually returns labels
    # ensure it matches label types
    
    score = f1_score(yvalid, prediction)
    print(f"Validation F1 Score ({model_type}): {score}")
    print(classification_report(yvalid, prediction))
    
    # Retrain on full dataset
    print(f"Retraining {model_type} on full dataset...")
    model.fit(tfidf, labels)
    
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Sentiment Analysis Model')
    parser.add_argument('--model', type=str, default='lr', choices=['lr', 'svm'], help='Model type: lr (Logistic Regression) or svm (Support Vector Machine)')
    args = parser.parse_args()

    train_df = load_and_preprocess_data()
    tfidf, vectorizer = extract_features(train_df)
    
    model = train_eval(args.model, tfidf, train_df['label'])
    
    # Save artifacts
    print("Saving model and vectorizer...")
    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print("Done! 'model.pkl' and 'vectorizer.pkl' saved.")
