import pandas as pd
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
df = pd.read_csv("FakeNewsNet.csv")

# Use only title (since no text column)
df['content'] = df['title'].fillna('')

# Labels
df['label'] = df['real'].apply(lambda x: 'Real' if x == 1 else 'Fake')

X = df['content']
y = df['label']

# Load embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Convert text to embeddings
X_embeddings = embedder.encode(X.tolist(), show_progress_bar=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_embeddings, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(embedder, open("embedder.pkl", "wb"))

print("Model + Embedder saved successfully!")