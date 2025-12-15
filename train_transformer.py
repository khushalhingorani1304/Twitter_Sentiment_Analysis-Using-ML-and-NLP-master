import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from transformers import DataCollatorWithPadding
import joblib
import os
import argparse

# 1. Data Loading (No Stemming for BERT)
def load_data():
    """
    Loads training data from CSV files and preprocesses it for the transformer model.
    
    Reads:
        - Data/train_E6oV3lV.csv: Original labeled dataset.
        - Data/labeled_data.csv: Additional labeled dataset.
        
    Processing:
        - Harmonizes labels: Maps 'Hate' and 'Offensive' to 1 (Unsafe), and 'Neither' to 0 (Safe).
        - Combines datasets.
        - Performs minimal text cleaning: Removes user handles (@user) and non-alphabetic characters.
        - Normalizes whitespace.
        
    Returns:
        pd.DataFrame: A DataFrame containing 'tweet' (text) and 'label' (0 or 1).
    """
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
    train_new = train_new[['tweet', 'label']]

    # Combine
    train = pd.concat([train_original[['tweet', 'label']], train_new], ignore_index=True)
    
    # Basic cleaning: remove mentions but keep full words
    # We don't stem or lower (if cased) - but for uncased model lower is fine managed by tokenizer usually
    # Just minimal noise removal
    train['tweet'] = train['tweet'].str.replace(r"@[\w]*", "", regex=True) # Remove user handles
    train['tweet'] = train['tweet'].str.replace("[^a-zA-Z#]", " ", regex=True)
    train['tweet'] = train['tweet'].apply(lambda x: ' '.join(x.split())) # cleanse whitespace
    
    return train

# 2. Dataset Class
class SentimentDataset(torch.utils.data.Dataset):
    """
    Custom PyTorch Dataset for sentiment analysis.
    
    Args:
        encodings (dict): Dictionary containing tokenized input data (input_ids, attention_mask).
        labels (list): List of corresponding labels.
    """
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        """
        Retrieves a single sample from the dataset at the given index.
        """
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        """
        Returns the total size of the dataset.
        """
        return len(self.labels)

def compute_metrics(eval_pred):
    """
    Computes evaluation metrics: Accuracy and F1-Score.
    
    Args:
        eval_pred (tuple): A tuple containing predictions and true labels.
        
    Returns:
        dict: A dictionary mapping metric names to their values.
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    f1 = f1_score(labels, predictions)
    acc = accuracy_score(labels, predictions)
    return {'accuracy': acc, 'f1': f1}

def train_transformer(epochs=1, batch_size=16):
    """
    Main function to fine-tune the DistilBERT transformer model.
    
    Steps:
        1. Loads and splits data into training and validation sets.
        2. Tokenizes text using DistilBertTokenizer.
        3. Creates Torch Datasets.
        4. Initializes DistilBertForSequenceClassification.
        5. Sets up TrainingArguments and Trainer.
        6. Trains the model.
        7. Saves the fine-tuned model and tokenizer to './transformer_model'.
        8. Evaluates performance on the validation set.
    
    Args:
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for training.
    """
    # Load
    df = load_data()
    texts = df['tweet'].tolist()
    labels = df['label'].tolist()
    
    # Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)
    
    # Tokenize
    print("Tokenizing...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)
    
    train_dataset = SentimentDataset(train_encodings, train_labels)
    val_dataset = SentimentDataset(val_encodings, val_labels)
    
    # Model
    print("Loading Model...")
    model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)
    
    # Training Args
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64, # faster eval
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("Starting Training...")
    trainer.train()
    
    # Save
    print("Saving model...")
    model.save_pretrained("./transformer_model")
    tokenizer.save_pretrained("./transformer_model")
    
    # Final Eval
    print("Evaluating...")
    print(trainer.evaluate())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Transformer Model')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    args = parser.parse_args()
    
    train_transformer(epochs=args.epochs, batch_size=args.batch_size)
