# 📰 Fake News Detection System

<div align="center">

![Fake News Detection](https://img.shields.io/badge/ML-Fake%20News%20Detection-blue)
![Python](https://img.shields.io/badge/Python-3.8+-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red)

**An intelligent web-based application that identifies fake news using multiple machine learning models**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Models](#-models) • [Architecture](#-architecture)

</div>

---

## 🎯 Project Overview

The **Fake News Detection System** is a comprehensive web application that helps users verify the authenticity of news articles using advanced machine learning algorithms. In today's digital age where misinformation spreads rapidly, this tool provides an accessible way to combat fake news.

### Key Highlights

- 🤖 **4 ML Models**: Logistic Regression, Decision Tree, Gradient Boost, Random Forest
- 🎯 **Ensemble Prediction**: Majority voting for robust results
- 📊 **Rich Visualizations**: Confusion matrices, ROC curves, word clouds
- 🌐 **User-Friendly Interface**: Intuitive Streamlit web app
- ⚡ **Real-Time Analysis**: Instant predictions with confidence scores
- 📁 **Batch Processing**: Upload CSV files for bulk analysis

---

## ✨ Features

### 🏠 Home Page
- Introduction to fake news detection
- System overview and workflow
- Dataset statistics
- Educational content about misinformation

### 🔍 News Detection
- **Text Input**: Paste article text for instant analysis
- **CSV Upload**: Batch process multiple articles
- **Multi-Model Predictions**: Get results from all 4 models
- **Confidence Scores**: Probability-based predictions
- **Final Verdict**: Consensus-based classification (Fake/Real)
- **Download Results**: Export analysis as CSV

### 📈 Model Insights
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrices**: Visual model evaluation
- **Comparison Charts**: Interactive Plotly visualizations
- **Dataset Analysis**: Distribution charts and statistics
- **Word Clouds**: Visual representation of fake vs real news content

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/fake-news-detection.git
cd fake-news-detection
```

Or download and extract the ZIP file.

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train the Models

```bash
python train_models.py
```

This will:
- Load and preprocess the datasets
- Train all 4 machine learning models
- Generate evaluation metrics
- Save models as `.pkl` files in the `models/` directory
- Create visualizations in the `metrics/` directory

**Training Time**: Approximately 2-5 minutes depending on your hardware.

---

## 🎮 Usage

### Starting the Application

```bash
streamlit run app.py
```

The app will open automatically in your default browser at `http://localhost:8501`

### Using the App

#### 1. **Home Page**
- Learn about fake news and the detection system
- View dataset statistics
- Understand how the system works

#### 2. **News Detection Page**

**Method A: Text Input**
1. Select "Text Input" option
2. Paste or type the news article
3. Click "🔍 Analyze News"
4. View predictions from all models
5. See the final verdict with confidence scores

**Method B: CSV Upload**
1. Select "CSV File Upload" option
2. Upload a CSV file with a 'text' column
3. Click "🔍 Analyze All Articles"
4. View results table
5. Download results as CSV

#### 3. **Model Insights Page**
- Compare model performance metrics
- View confusion matrices
- Analyze dataset distribution
- Explore word clouds for fake vs real news

---

## 🤖 Models

The system employs four distinct machine learning algorithms:

### 1. **Logistic Regression**
- **Type**: Linear model
- **Strengths**: Fast, interpretable, good baseline
- **Use Case**: Quick predictions with probabilistic output

### 2. **Decision Tree Classifier**
- **Type**: Tree-based model
- **Strengths**: Non-linear relationships, easy to visualize
- **Use Case**: Rule-based classification

### 3. **Gradient Boost Classifier**
- **Type**: Ensemble (boosting)
- **Strengths**: High accuracy, handles complex patterns
- **Use Case**: Advanced sequential learning

### 4. **Random Forest Classifier**
- **Type**: Ensemble (bagging)
- **Strengths**: Robust, reduces overfitting
- **Use Case**: Aggregated decision making

### Ensemble Strategy

The system uses **majority voting** to determine the final verdict:
- Each model votes (Fake or Real)
- The majority decision becomes the final classification
- Provides more reliable results than any single model

---

## 🏗️ Architecture

### Project Structure

```
fake-news-detection/
├── app.py                          # Main Streamlit application
├── train_models.py                 # Model training script
├── preprocess.py                   # Text preprocessing module
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation
│
├── Fake-News-Detection-main/
│   └── Fake-News-Detection-main/
│       └── Datasets/
│           ├── Fake.csv           # Fake news dataset
│           ├── True.csv           # Real news dataset
│           └── manual_testing.csv # Test samples
│
├── models/                         # Trained models (generated)
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── gradient_boost.pkl
│   ├── random_forest.pkl
│   └── tfidf_vectorizer.pkl
│
└── metrics/                        # Evaluation metrics (generated)
    ├── model_metrics.csv
    ├── confusion_matrices.pkl
    ├── confusion_matrices.png
    └── test_predictions.pkl
```

### Workflow

```
User Input (Text/CSV)
        ↓
Text Preprocessing
    - Lowercase conversion
    - URL removal
    - Punctuation removal
    - Stopword removal
        ↓
TF-IDF Vectorization
        ↓
Model Predictions (4 models in parallel)
    - Logistic Regression
    - Decision Tree
    - Gradient Boost
    - Random Forest
        ↓
Majority Voting
        ↓
Final Verdict: FAKE or REAL
```

---

## 📊 Dataset

The system is trained on a comprehensive dataset of news articles:

### Dataset Composition
- **Fake News**: ~23,000 articles
- **Real News**: ~21,000 articles
- **Total**: ~44,000 articles

### Data Fields
- `title`: Article headline
- `text`: Full article content
- `subject`: News category
- `date`: Publication date
- `class`: Label (0=Fake, 1=Real)

### Data Sources
The dataset combines multiple sources to ensure diversity and reliability in training.

---

## 📈 Performance Metrics

Expected model performance on test data:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~99% | ~99% | ~99% | ~99% |
| Decision Tree | ~99% | ~99% | ~99% | ~99% |
| Gradient Boost | ~99% | ~99% | ~99% | ~99% |
| Random Forest | ~99% | ~99% | ~99% | ~99% |

*Actual results may vary based on the training/test split*

---

## 🛠️ Tech Stack

### Core Technologies
- **Python 3.8+**: Programming language
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning library

### Data Processing
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **NLTK**: Natural language processing

### Visualization
- **Plotly**: Interactive charts
- **Matplotlib**: Static visualizations
- **Seaborn**: Statistical graphics
- **WordCloud**: Text visualization

---

## 💡 Use Cases

1. **Individual Users**: Verify news articles before sharing
2. **Journalists**: Quick fact-checking tool
3. **Educators**: Teaching about misinformation
4. **Researchers**: Studying fake news patterns
5. **Organizations**: Content moderation assistance

---

## 🔧 Configuration

### Customization Options

#### Adjust TF-IDF Features
Edit `preprocess.py`:
```python
vectorizer = TfidfVectorizer(max_features=5000)  # Change to 10000 for more features
```

#### Modify Model Parameters
Edit `train_models.py`:
```python
rf = RandomForestClassifier(
    random_state=42, 
    n_estimators=200  # Increase for better accuracy
)
```

#### Change Train/Test Split
Edit `train_models.py`:
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.20,  # Use 80-20 split instead
    random_state=42
)
```

---

## 🚨 Limitations

- **Language**: Currently optimized for English text
- **Context**: May not capture complex satirical content
- **Bias**: Performance depends on training data quality
- **Real-time**: No live news feed integration
- **Updates**: Models need periodic retraining

---

## 🔮 Future Enhancements

- [ ] Multi-language support
- [ ] Deep learning models (BERT, GPT)
- [ ] Real-time news scraping
- [ ] User feedback loop for model improvement
- [ ] Chrome extension for browser integration
- [ ] API endpoint for external integration
- [ ] Explainable AI features (LIME/SHAP)
- [ ] Mobile application
- [ ] Social media integration

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👥 Authors

- **Your Name** - Initial work

---

## 🙏 Acknowledgments

- Dataset providers for making labeled data available
- Scikit-learn community for excellent ML tools
- Streamlit team for the amazing web framework
- Open source community for continuous support

---

## 📧 Contact

For questions, feedback, or collaboration:

- **Email**: your.email@example.com
- **GitHub**: [@yourusername](https://github.com/yourusername)
- **LinkedIn**: [Your Name](https://linkedin.com/in/yourprofile)

---

## 📚 References

1. Pérez-Rosas, V., et al. (2018). "Automatic Detection of Fake News"
2. Shu, K., et al. (2017). "Fake News Detection on Social Media"
3. Zhou, X., & Zafarani, R. (2020). "A Survey of Fake News: Fundamental Theories, Detection Methods, and Opportunities"

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ and Python

</div>
