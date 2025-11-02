"""
Text Preprocessing Module for Fake News Detection
Handles text cleaning, stopword removal, stemming, and TF-IDF vectorization
"""

import re
import string
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

# Text cleaning function
def clean_text(text):
    """
    Clean and preprocess text data
    - Convert to lowercase
    - Remove URLs
    - Remove HTML tags
    - Remove punctuation
    - Remove numbers
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        text = str(text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove square brackets and content within
    text = re.sub(r'\[.*?\]', '', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>+', '', text)
    
    # Remove punctuation
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    
    # Remove newline characters
    text = re.sub(r'\n', '', text)
    
    # Remove words containing numbers
    text = re.sub(r'\w*\d\w*', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def preprocess_dataframe(df, text_column='text'):
    """
    Preprocess a dataframe containing text data
    """
    df = df.copy()
    df[text_column] = df[text_column].apply(clean_text)
    return df


def load_and_prepare_data(fake_path, true_path):
    """
    Load fake and true news datasets and prepare them for training
    """
    # Load datasets
    data_fake = pd.read_csv(fake_path)
    data_true = pd.read_csv(true_path)
    
    # Add class labels (0 = Fake, 1 = True)
    data_fake['class'] = 0
    data_true['class'] = 1
    
    # Combine datasets
    data_merge = pd.concat([data_fake, data_true], axis=0)
    
    # Keep only text and class columns
    if 'title' in data_merge.columns:
        data_merge = data_merge.drop(['title'], axis=1, errors='ignore')
    if 'subject' in data_merge.columns:
        data_merge = data_merge.drop(['subject'], axis=1, errors='ignore')
    if 'date' in data_merge.columns:
        data_merge = data_merge.drop(['date'], axis=1, errors='ignore')
    
    # Shuffle the data
    data_merge = data_merge.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Clean the text
    data_merge['text'] = data_merge['text'].apply(clean_text)
    
    # Remove any missing values
    data_merge = data_merge.dropna()
    
    return data_merge


def create_tfidf_vectorizer(max_features=5000):
    """
    Create a TF-IDF vectorizer
    """
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    return vectorizer


def save_vectorizer(vectorizer, filepath='models/tfidf_vectorizer.pkl'):
    """
    Save the TF-IDF vectorizer to a file
    """
    with open(filepath, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer saved to {filepath}")


def load_vectorizer(filepath='models/tfidf_vectorizer.pkl'):
    """
    Load the TF-IDF vectorizer from a file
    """
    with open(filepath, 'rb') as f:
        vectorizer = pickle.load(f)
    return vectorizer


if __name__ == "__main__":
    # Example usage
    print("Preprocessing module loaded successfully!")
    print("\nAvailable functions:")
    print("- clean_text(text): Clean a single text string")
    print("- preprocess_dataframe(df): Preprocess a DataFrame")
    print("- load_and_prepare_data(fake_path, true_path): Load and prepare datasets")
    print("- create_tfidf_vectorizer(): Create TF-IDF vectorizer")
    print("- save_vectorizer(vectorizer, filepath): Save vectorizer")
    print("- load_vectorizer(filepath): Load vectorizer")

