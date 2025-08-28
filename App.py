# app.py
import pandas as pd
import re
import nltk
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --- Download stopwords ---
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# --- Text preprocessing function ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)           # Remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)       # Remove non-alphabetic chars
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# --- Load dataset ---
def load_and_prepare_data():
    df = pd.read_csv("data/IMDB Dataset.csv")  # <-- local file
    df['clean_review'] = df['review'].apply(clean_text)
    df['sentiment'] = df['sentiment'].map({'positive':1, 'negative':0})
    return df


# --- Train model ---
def train_model():
    df = load_and_prepare_data()
    X = df['clean_review']
    y = df['sentiment']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    model = LogisticRegression(max_iter=200)
    model.fit(X_train_tfidf, y_train)
    
    y_pred = model.predict(X_test_tfidf)
    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    
    return model, vectorizer

# Train the model once at startup
model, vectorizer = train_model()

# --- Prediction function ---
def predict_sentiment(review):
    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    confidence = max(model.predict_proba(vectorized)[0])
    return f"{'Positive' if prediction==1 else 'Negative'} (Confidence: {confidence:.2f})"

# --- Gradio Interface ---
iface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=5, placeholder="Type your movie review here..."),
    outputs="text",
    title="Movie Review Sentiment Analysis",
    description="Enter any movie review and see if it is positive or negative!"
)

if __name__ == "__main__":
    iface.launch()
