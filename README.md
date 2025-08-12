# Altibbi Arabic Medical NLP Classification 🩺🧠

## Overview
This project was developed as part of the NLP course at **Al Hussein Technical University (HTU)** for the **Altibbi AI Medical Competition 2025**, where it achieved **3rd place** 🥉.  
It focuses on classifying **Arabic medical queries** into the appropriate medical specialty using **real-world data** from Altibbi.

The core goal is to help patients connect quickly and accurately to the right doctor by combining effective text preprocessing, embeddings, and model selection.

> **Note:** Due to confidentiality, the dataset is not included in this repository. Only the code and workflow are provided.

---

## Features
- **Arabic-specific NLP pipeline** including custom cleaning and preprocessing
- **Strong misclassification handling** through keyword-based specialty verification
- Multiple **preprocessing techniques**:
  - Regex normalization
  - NLTK tokenization + stemming
  - CAMeL Tools Arabic tokenizer
- Multiple **embedding methods**:
  - TF-IDF
  - Count Vectorizer (unigram & bigram)
  - Pretrained FastText (Arabic)
  - AraBERT
- Comparison of **traditional ML** and **deep learning** models:
  - SVC, Logistic Regression
  - LSTM, RNN
- **Best performing model**:
  - `Regex + AraBERT + SVC` → **85.45% test accuracy**
- **Model deployment** with Streamlit for real-time predictions

---

## Tech Stack
- **Python 3**
- **Libraries**: scikit-learn, TensorFlow/PyTorch (for transformers), NLTK, CAMeL Tools, transformers
- **Deployment**: Streamlit
- **Embeddings**: FastText, AraBERT
- **Version Control**: Git & GitHub

---

## Installing Dependencies
pip install -r requirements.txt
python nltk_download.py

## Running Streamlit App
streamlit run interface.py

## 🤝 Acknowledgments
- **Eng. Yara Alharahsheh**, **Dr. Raneem Qaddoura** – NLP course instructors  
- **Eng. Bushra Alhadid** - NLP course Teaching Assistant 
- **Dr. Hossam Faris** – Altibbi Chief AI and Analytics Officer  
- **Samer Harb** – Altibbi ML Engineer 
- **Altibbi** – For providing real world data and a platform to apply Arabic NLP 