# Twitter Sentiment Analysis using ML and NLP

This project performs sentiment analysis on Twitter data to detect hate speech and offensive language. It implements both traditional Machine Learning models (Logistic Regression, SVM) and a Transformer-based model (DistilBERT).

## Project Overview

The application allows users to input text (tweets) and classifies them as either **Safe** or **Hate Speech**.
It provides a web interface using Streamlit to interact with the trained models.

### Key Features
- **Data Preprocessing**: Cleaning (removing handles, special characters), Tokenization, Stemming.
- **Models**:
    - **Traditional ML**: Logistic Regression / Linear SVC with TF-IDF vectorization.
    - **Deep Learning**: Fine-tuned DistilBERT transformer.
- **Web UI**: Built with Streamlit for easy interaction.

## Installation

### Prerequisites
- Python 3.8 or higher.

### Install Dependencies
Run the following command to install the required Python libraries:

```bash
pip install pandas numpy scikit-learn nltk torch transformers streamlit joblib
```

> **Note**: If you are using a GPU for the transformer model, ensure you have the correct version of PyTorch installed.

## Usage

### 1. Training the Models

You can train the models using the provided scripts. Make sure your data is in the `Data/` directory.

#### Traditional ML (Logistic Regression / SVM)
To train the machine learning model:

```bash
python train_model.py --model lr
# OR
python train_model.py --model svm
```
This will save `model.pkl` and `vectorizer.pkl`.

#### Transformer (DistilBERT)
To fine-tune the DistilBERT model:

```bash
python train_transformer.py --epochs 1 --batch_size 16
```
This will save the fine-tuned model and tokenizer to the `./transformer_model` directory.

### 2. Running the Application

Once the models are trained, start the Streamlit app:

```bash
streamlit run app.py
```

Arguments:
- Select the model type from the sidebar (Traditional ML or Transformer).
- Enter a tweet in the text area.
- Click "Analyze" to see the prediction and confidence score.

## Directory Structure

- `Data/`: Contains training datasets.
- `train_model.py`: Script to train ML models.
- `train_transformer.py`: Script to fine-tune DistilBERT.
- `app.py`: Streamlit application code.
- `model.pkl`, `vectorizer.pkl`: Saved ML artifacts.
- `transformer_model/`: Saved Transformer artifacts.
