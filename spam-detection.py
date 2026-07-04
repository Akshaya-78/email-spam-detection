import re
import string
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = "spam.csv"

try:
    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    print(f"Loaded {len(df)} messages from {DATA_PATH}")
except FileNotFoundError:
    print(f"'{DATA_PATH}' not found — using a small built-in sample dataset instead.")
    print("Download the real dataset from Kaggle and place it next to this script for full results.\n")
    sample_data = {
        "label": ["ham", "spam", "ham", "spam", "ham", "spam", "ham", "ham", "spam", "ham"],
        "message": [
            "Hey, are we still on for lunch tomorrow?",
            "WINNER!! You have won a $1000 gift card. Click here to claim now!",
            "Can you send me the report before 5pm?",
            "URGENT! Your account has been suspended. Verify your details immediately.",
            "Happy birthday! Hope you have a great day.",
            "Congratulations! You've been selected for a free iPhone. Reply YES now.",
            "Don't forget to pick up milk on your way home.",
            "See you at the meeting at 3.",
            "Claim your free prize now, limited time offer!!!",
            "Thanks for the update, I'll review it tonight.",
        ],
    }
    df = pd.DataFrame(sample_data)

print("\nFirst 5 rows:")
print(df.head())
print("\nClass distribution:")
print(df["label"].value_counts())


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"\d+", " ", text)                      # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()               # remove extra whitespace
    return text

df["clean_message"] = df["message"].apply(clean_text)

plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="label")
plt.title("Spam vs Ham Message Count")
plt.tight_layout()
plt.savefig("spam_class_distribution.png", dpi=150)
plt.close()

df["message_length"] = df["message"].apply(len)
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="message_length", hue="label", bins=30, kde=True)
plt.title("Message Length Distribution by Class")
plt.tight_layout()
plt.savefig("spam_message_length.png", dpi=150)
plt.close()


X = df["clean_message"]
y = df["label"].map({"ham": 0, "spam": 1})   # ham=0, spam=1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
}

results = {}
print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name:25s} Accuracy: {acc*100:.2f}%")


best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_tfidf)

print("\n" + "=" * 50)
print(f"BEST MODEL: {best_model_name} ({results[best_model_name]*100:.2f}% accuracy)")
print("=" * 50)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=["ham", "spam"]))

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.savefig("spam_confusion_matrix.png", dpi=150)
plt.close()

def predict_message(message, model=best_model, vectorizer=vectorizer):
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    return "spam" if pred == 1 else "ham"

sample_messages = [
    "Congratulations! You've won a free vacation. Click here to claim your prize now!",
    "Hey, are you free to grab coffee this weekend?",
    "URGENT: Your bank account will be suspended. Verify now at this link.",
    "Reminder: your dentist appointment is tomorrow at 10am.",
]

print("\n" + "=" * 50)
print("SAMPLE PREDICTIONS")
print("=" * 50)
for msg in sample_messages:
    print(f"Message: {msg}")
    print(f" -> Predicted: {predict_message(msg)}\n")

print("Done! Charts saved as:")
print(" - spam_class_distribution.png")
print(" - spam_message_length.png")
print(" - spam_confusion_matrix.png")
