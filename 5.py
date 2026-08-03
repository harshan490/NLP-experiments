import nltk
from nltk import word_tokenize, pos_tag

# Download the required NLTK datasets
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

# Accept legal text from the user
text = input("Enter legal text: ")

# Tokenize the input text
tokens = word_tokenize(text)

# Apply Part-of-Speech tagging
tags = pos_tag(tokens)

# Display the detected named entities
print("\nDetected Named Entities:")

count = 0

# Identify proper nouns as named entities
for word, tag in tags:
    if tag == "NNP":
        print(word, "-> ENTITY")
        count += 1

# Get the actual number of entities
actual = int(input("\nEnter actual number of entities: "))

# Calculate NER accuracy
accuracy = (min(count, actual) / max(count, actual)) * 100

# Display the results
print("\nPredicted Entities:", count)
print("NER Accuracy:", round(accuracy, 2), "%")