from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Store documents and labels
docs = []
labels = []

# Accept number of documents
n = int(input("Enter number of documents: "))

# Accept documents and their categories
for i in range(n):
    docs.append(input("Enter document: "))
    labels.append(input("Enter category: "))

# Rule-Based Classification
rule_pred = []

for doc in docs:
    doc = doc.lower()

    if "contract" in doc:
        rule_pred.append("contract")
    elif "judgment" in doc:
        rule_pred.append("judgment")
    else:
        rule_pred.append("agreement")

# Calculate Rule-Based accuracy
rule_acc = accuracy_score(labels, rule_pred)

# Convert documents into vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(docs)

# Train Maximum Entropy (Logistic Regression) classifier
model = LogisticRegression(max_iter=1000)
model.fit(X, labels)

# Predict categories
ml_pred = model.predict(X)

# Calculate ML accuracy
ml_acc = accuracy_score(labels, ml_pred)

# Display results
print("\nRule-Based Accuracy:", rule_acc)
print("Maximum Entropy Accuracy:", ml_acc)