import nltk
from nltk.corpus import wordnet as wn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

# Download WordNet datasets
nltk.download('wordnet')
nltk.download('omw-1.4')

# Create an empty list to store headlines
headlines = []

# Get the number of headlines
n = int(input("Enter number of headlines: "))

# Get headlines from the user
for i in range(n):
    headlines.append(input("Enter headline: "))

# Convert headlines into TF-IDF vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(headlines)

# Calculate and display cosine similarity
print("\nCosine Similarity Matrix:")
print(cosine_similarity(X))

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=2,
    random_state=0,
    n_init=10
)

kmeans.fit(X)

# Display the headline clusters
print("\nHeadline Clusters:")

for i in range(len(headlines)):
    print(headlines[i], "-> Cluster", kmeans.labels_[i])

# Get two words from the user
w1 = input("\nEnter first word: ")
w2 = input("Enter second word: ")

# Find the WordNet synsets
s1 = wn.synsets(w1)
s2 = wn.synsets(w2)

# Calculate WordNet path similarity
if s1 and s2:
    sim = s1[0].path_similarity(s2[0])
    print("WordNet Similarity:", sim)
else:
    print("Similarity not found")



    