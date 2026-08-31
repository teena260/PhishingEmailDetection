import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ✅ Load dataset (absolute path to avoid FileNotFoundError)
df = pd.read_csv(r"C:\Users\tc497\OneDrive\Desktop\PhishingEmailDetection\dataset.csv", encoding="utf-8-sig")

# ✅ Display first few rows
print("Dataset preview:\n", df.head())

# ✅ Feature extraction
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(df['email_text'])
y = df['label']

# ✅ Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

# ✅ Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# ✅ Evaluate model
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# ✅ Confusion matrix visualization
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title("Phishing Email Detection — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
