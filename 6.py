import nltk
from nltk.tokenize import word_tokenize
from sklearn.metrics import precision_score, recall_score, f1_score

# Download required NLTK tokenizer resources (only needed the first time)
nltk.download('punkt')
nltk.download('punkt_tab')

# Rule-based relation keywords
keywords = ["treats", "reduces", "controls", "helps"]

# Accept input from the user
sentence = input("Enter biomedical sentence: ")
actual = int(input("Actual Relation (1 = Yes, 0 = No): "))

# Convert sentence to lowercase and tokenize
tokens = word_tokenize(sentence.lower())

# Display tokens
print("\nTokens:")
print(tokens)

# Predict relation using rule-based approach
predicted = 0

for word in tokens:
    if word in keywords:
        predicted = 1
        break

# Display prediction
print("\nPredicted Relation:", predicted)

# Prepare actual and predicted labels
y_true = [actual]
y_pred = [predicted]

# Calculate evaluation metrics
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

# Display results
print("\nEvaluation Results")
print("------------------")
print("Precision :", precision)
print("Recall    :", recall)
print("F1-Score  :", f1)