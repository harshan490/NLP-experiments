import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

# User input
text = input("Enter text (single sentence or multiple sentences): ")

# Character Tokenization
char_tokens = list(text)

# Sentence Tokenization
sentence_tokens = sent_tokenize(text)

# Word Tokenization
word_tokens = word_tokenize(text)

# Stemming
stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in word_tokens]

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in word_tokens]

# Display Results
print("\nOriginal Text:")
print(text)

print("\nCharacter Tokens:")
print(char_tokens)

print("\nSentence Tokens:")
print(sentence_tokens)

print("\nWord Tokens:")
print(word_tokens)

print("\nStemmed Words:")
print(stemmed_words)

print("\nLemmatized Words:")
print(lemmatized_words)

print("\nComparison:")
print("Stemming reduces words to root forms, which may not always be meaningful.")
print("Lemmatization converts words into meaningful dictionary base forms.")