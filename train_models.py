"""
Model Training Script for Fake News Detection
Trains 4 ML models: Logistic Regression, Decision Tree, Gradient Boost, Random Forest
Saves trained models and evaluation metrics
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                              f1_score, confusion_matrix, classification_report,
                              roc_curve, roc_auc_score)
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_and_prepare_data, create_tfidf_vectorizer, save_vectorizer

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)
os.makedirs('metrics', exist_ok=True)


def train_all_models(X_train, X_test, y_train, y_test):
    """
    Train all four models and return them with their predictions
    """
    models = {}
    predictions = {}
    
    print("\n" + "="*60)
    print("TRAINING MODELS")
    print("="*60)
    
    # 1. Logistic Regression
    print("\n[1/4] Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)
    models['Logistic Regression'] = lr
    predictions['Logistic Regression'] = pred_lr
    print(f"[OK] Logistic Regression trained - Accuracy: {accuracy_score(y_test, pred_lr):.4f}")
    
    # 2. Decision Tree
    print("\n[2/4] Training Decision Tree Classifier...")
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    pred_dt = dt.predict(X_test)
    models['Decision Tree'] = dt
    predictions['Decision Tree'] = pred_dt
    print(f"[OK] Decision Tree trained - Accuracy: {accuracy_score(y_test, pred_dt):.4f}")
    
    # 3. Gradient Boost
    print("\n[3/4] Training Gradient Boost Classifier...")
    gb = GradientBoostingClassifier(random_state=42, n_estimators=100)
    gb.fit(X_train, y_train)
    pred_gb = gb.predict(X_test)
    models['Gradient Boost'] = gb
    predictions['Gradient Boost'] = pred_gb
    print(f"[OK] Gradient Boost trained - Accuracy: {accuracy_score(y_test, pred_gb):.4f}")
    
    # 4. Random Forest
    print("\n[4/4] Training Random Forest Classifier...")
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    models['Random Forest'] = rf
    predictions['Random Forest'] = pred_rf
    print(f"[OK] Random Forest trained - Accuracy: {accuracy_score(y_test, pred_rf):.4f}")
    
    return models, predictions


def calculate_metrics(y_test, predictions):
    """
    Calculate performance metrics for all models
    """
    metrics_data = []
    
    for model_name, pred in predictions.items():
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, pred),
            'Precision': precision_score(y_test, pred),
            'Recall': recall_score(y_test, pred),
            'F1-Score': f1_score(y_test, pred)
        }
        metrics_data.append(metrics)
    
    metrics_df = pd.DataFrame(metrics_data)
    return metrics_df


def save_models(models, vectorizer):
    """
    Save all trained models and vectorizer
    """
    print("\n" + "="*60)
    print("SAVING MODELS")
    print("="*60)
    
    # Save vectorizer
    save_vectorizer(vectorizer, 'models/tfidf_vectorizer.pkl')
    
    # Save each model
    model_filenames = {
        'Logistic Regression': 'models/logistic_regression.pkl',
        'Decision Tree': 'models/decision_tree.pkl',
        'Gradient Boost': 'models/gradient_boost.pkl',
        'Random Forest': 'models/random_forest.pkl'
    }
    
    for model_name, filename in model_filenames.items():
        with open(filename, 'wb') as f:
            pickle.dump(models[model_name], f)
        print(f"[OK] {model_name} saved to {filename}")


def save_metrics(metrics_df, y_test, predictions):
    """
    Save metrics and confusion matrices
    """
    # Save metrics DataFrame
    metrics_df.to_csv('metrics/model_metrics.csv', index=False)
    print("\n[OK] Metrics saved to metrics/model_metrics.csv")
    
    # Save confusion matrices
    confusion_matrices = {}
    for model_name, pred in predictions.items():
        cm = confusion_matrix(y_test, pred)
        confusion_matrices[model_name] = cm
    
    with open('metrics/confusion_matrices.pkl', 'wb') as f:
        pickle.dump(confusion_matrices, f)
    print("[OK] Confusion matrices saved to metrics/confusion_matrices.pkl")
    
    # Save predictions for later analysis
    predictions_data = {
        'y_test': y_test,
        'predictions': predictions
    }
    with open('metrics/test_predictions.pkl', 'wb') as f:
        pickle.dump(predictions_data, f)
    print("[OK] Test predictions saved to metrics/test_predictions.pkl")


def plot_confusion_matrices(y_test, predictions):
    """
    Plot and save confusion matrices for all models
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()
    
    for idx, (model_name, pred) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
        axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Actual', fontsize=10)
        axes[idx].set_xlabel('Predicted', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('metrics/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("[OK] Confusion matrices plot saved to metrics/confusion_matrices.png")
    plt.close()


def main():
    """
    Main function to train and save all models
    """
    print("\n" + "="*60)
    print("FAKE NEWS DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Load and prepare data
    print("\nLoading datasets...")
    data = load_and_prepare_data(
        'Fake-News-Detection-main/Fake-News-Detection-main/Datasets/Fake.csv',
        'Fake-News-Detection-main/Fake-News-Detection-main/Datasets/True.csv'
    )
    
    print(f"[OK] Dataset loaded: {len(data)} articles")
    print(f"  - Fake news: {(data['class'] == 0).sum()}")
    print(f"  - Real news: {(data['class'] == 1).sum()}")
    
    # Prepare features and labels
    X = data['text']
    y = data['class']
    
    # Split data
    print("\nSplitting data (75% train, 25% test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    print(f"[OK] Training samples: {len(X_train)}")
    print(f"[OK] Testing samples: {len(X_test)}")
    
    # Create and fit TF-IDF vectorizer
    print("\nCreating TF-IDF vectors...")
    vectorizer = create_tfidf_vectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"[OK] Vectorization complete - Feature dimensions: {X_train_vec.shape[1]}")
    
    # Train all models
    models, predictions = train_all_models(X_train_vec, X_test_vec, y_train, y_test)
    
    # Calculate metrics
    print("\n" + "="*60)
    print("CALCULATING METRICS")
    print("="*60)
    metrics_df = calculate_metrics(y_test, predictions)
    print("\n" + metrics_df.to_string(index=False))
    
    # Save everything
    save_models(models, vectorizer)
    save_metrics(metrics_df, y_test, predictions)
    plot_confusion_matrices(y_test, predictions)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nAll models, metrics, and visualizations have been saved.")
    print("You can now run the Streamlit app: streamlit run app.py")


if __name__ == "__main__":
    main()

