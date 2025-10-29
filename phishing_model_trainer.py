import pandas as pd
from nltk.tokenize import RegexpTokenizer
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import os


df = pd.read_csv("dataset/phishing_site_urls.csv")

tokenizer = RegexpTokenizer(r'[A-Za-z]+')
df['tokenized_text'] = df.URL.map(lambda t: tokenizer.tokenize(t))

stemmer = SnowballStemmer('english')
df['text_stemmed'] = df['tokenized_text'].map(lambda l: [stemmer.stem(word) for word in l])

df['text'] = df['text_stemmed'].map(lambda l: ' '.join(l))

cv = CountVectorizer()
features = cv.fit_transform(df.text)
x_train, x_test, y_train, y_test = train_test_split(features, df.Label, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

print("Test accuracy:", model.score(x_test, y_test))


os.makedirs("saved_model", exist_ok=True)

joblib.dump(model, "saved_model/logistic_model.joblib")

joblib.dump(cv, "saved_model/count_vectorizer.joblib")

joblib.dump(tokenizer, "saved_model/tokenizer.joblib")
joblib.dump(stemmer, "saved_model/stemmer.joblib")