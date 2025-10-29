import joblib
from nltk.tokenize import RegexpTokenizer
from nltk.stem.snowball import SnowballStemmer

model = joblib.load("saved_model/logistic_model.joblib")
cv = joblib.load("saved_model/count_vectorizer.joblib")
tokenizer = joblib.load("saved_model/tokenizer.joblib")
stemmer = joblib.load("saved_model/stemmer.joblib")

def preprocess_url(url):
    tokens = tokenizer.tokenize(url)
    stemmed = [stemmer.stem(t) for t in tokens]
    return ' '.join(stemmed)

def predict_url(url):
    text = preprocess_url(url)
    features = cv.transform([text])
    pred = model.predict(features)[0]
    return pred

if __name__ == "__main__":
    while True:
        url = input("Enter a URL to check (or 'exit' to quit): ").strip()
        if url.lower() == 'exit':
            break
        try:
            result = predict_url(url)
            print(f"[+] The URL '{url}' is predicted as: {result.upper()}")
        except Exception as e:
            print("Error predicting URL:", e)