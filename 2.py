
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# Download required resources
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

# Input sentence
text = input("Enter a sentence: ")

# Tokenization
tokens = word_tokenize(text)

# POS Tagging
tagged_words = pos_tag(tokens)

# Display Tokens
print("\nTokens:")
print(tokens)

# Display POS Tags
print("\nPOS Tags:")
for word, tag in tagged_words:
    print(word, "->", tag)

# Tag meanings
print("\nTag Meanings:")
print("NN  -> Noun")
print("VB  -> Verb")
print("JJ  -> Adjective")
print("RB  -> Adverb")
print("PRP -> Pronoun")
print("DT  -> Determiner")

# Total words
print("\nTotal Words:", len(tokens))