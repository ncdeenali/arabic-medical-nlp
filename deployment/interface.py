import streamlit as st
import numpy as np
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize
from nltk.stem.isri import ISRIStemmer
from transformers import AutoTokenizer, AutoModel
import torch

# nltk.download('punkt')
nltk.download('stopwords')

# Load SVC model and label encoder
with open('svc_model.pkl', 'rb') as f:
    svc = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Load AraBERT model/tokenizer
AraBERT = 'aubmindlab/bert-base-arabertv02'
tokenizer = AutoTokenizer.from_pretrained(AraBERT)
model = AutoModel.from_pretrained(AraBERT)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Preprocessing function
stemmer = ISRIStemmer()
def preprocessRegex(text):
    text = re.sub(r'[إأآ]', 'ا', text)
    text = re.sub(r'ؤ', 'و', text)
    text = re.sub(r'ئ', 'ي', text)
    text = re.sub(r'ء', '', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'[\u064B-\u0652]', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[A-Za-z]', '', text)
    words = wordpunct_tokenize(text)
    arabic_stop = set(stopwords.words('arabic'))
    words = [w for w in words if w not in arabic_stop]
    words = [stemmer.stem(w) for w in words]
    return words

# Embedding function
def embeddingAraBERT(text):
    inputs = tokenizer(
        text,
        return_tensors = 'pt',
        padding = True,
        truncation = True,
        max_length = 128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    cls = outputs.last_hidden_state[:, 0, :]
    return cls.squeeze().cpu().numpy()

# Streamlit UI
st.title('توقع التخصص الطبي')
st.write('أدخل السؤال الطبي بالعربية')

user_input = st.text_area('اكتب سؤالك هنا', height = 120)

maxlen = 100

if st.button('توقع التخصص'):
    if user_input.strip():
        tokens = preprocessRegex(user_input)
        text = ' '.join(tokens)
        embedding = embeddingAraBERT(text).reshape(1, -1)
        pred = svc.predict(embedding)
        specialty_name = le.inverse_transform(pred)[0]
        st.success(f'التخصص المتوقع: **{specialty_name}**')
    else:
        st.warning('يرجى إدخال سؤال.')