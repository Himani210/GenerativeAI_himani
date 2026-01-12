import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import numpy as np


word_index = imdb.get_word_index()
reverse_word_index={value: key for key,value in word_index.items()}

model = load_model('simple_rnn_imdb.h5')

#function to decode review
def decode_review(encoded_review):
  return ' '.join([reverse_word_index.get(i-3,'?') for i in encoded_review])

#function to preprocess user input
def preprocess_input(text):
  words=text.lower().split()
  encoded_review=[word_index.get(word,2)+3 for word in words]
  padded_review=sequence.pad_sequences([encoded_review],maxlen=500)
  return padded_review

def predict_sentiment(review):
  preprocessed_input=preprocess_input(review)
  prediction=model.predict(preprocessed_input)
  sentiment='Positive' if prediction[0][0]>0.5 else 'Negative'

  return sentiment,prediction[0][0]

import streamlit as st
# Streamlit app

st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie  review to classify it as positive or negative')


# user input 

user_input=st.text_area('Movie review')

if st.button('Classify'):
  preprocess_input=preprocess_input(user_input)

  #Make predictions

  prediction= model.predict(preprocess_input)
  sentiment='Positive' if prediction[0][0] >0.5 else 'Negative'

  # Display

  st.write(f'Sentiment :{sentiment}')
  st.write(f'Prediction Score :{prediction[0][0]}')
  
else:
  st.write('Please enter a movie review')