# SMS Spam Detection Using Machine Learning

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing and classical machine learning algorithms.

## Project Overview

SMS spam messages are commonly used for unwanted promotions, fraudulent offers and phishing attempts. This project aims to identify such messages using machine learning techniques.

The system uses TF-IDF for text feature extraction and compares four classification algorithms to identify the best-performing model.

## Algorithms Implemented

- Naive Bayes
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Naive Bayes | 94.87% |
| Logistic Regression | 96% |
| KNN | 95.5% |
| SVM | ~98% |

**Selected Model:** Support Vector Machine (SVM)

Additional evaluation:
- Spam Precision: 0.98
- Spam Recall: 0.82
- Spam F1-score: 0.90
- 5-Fold Cross-Validation Accuracy: 96.71%
- ROC-AUC Score: 0.99

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- TF-IDF Vectorization
- Streamlit
- Google Colab

## Project Structure

```text
SMS-Spam-Detection/
├── app.py
├── spam_model.pkl
├── tfidf_vectorizer.pkl
├── SMS_Spam_Detection.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

1. Clone this repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd SMS-Spam-Detection
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Dataset

UCI SMS Spam Collection Dataset.

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Application Features

- Enter an SMS message for classification.
- Detect Spam and Ham messages.
- View the prediction through a simple Streamlit interface.
- Uses a trained SVM model with TF-IDF text features.

## Project Information

**Project:** SMS Spam Detection Using Classical Machine Learning  
**Project Number:** 19  
**Subject:** Applied Predictive Analysis