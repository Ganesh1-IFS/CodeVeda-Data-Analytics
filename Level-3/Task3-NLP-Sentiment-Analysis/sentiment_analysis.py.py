import pandas as pd
import nltk
import re
import matplotlib.pyplot as plt

from textblob import TextBlob
from wordcloud import WordCloud
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize

# Download NLTK resources
nltk.download("stopwords")

# 1. Load dataset
df = pd.read_csv("Level 2, Task 2/Level2,TASK3/NLP_Sentiment_Analysis/Sentiment.csv")

print("First 5 Reviews:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# 2. Remove unnecessary columns
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

# 3. Remove duplicate records
print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates().copy()

print("\nDataset Shape After Cleaning:", df.shape)

# 4. Initialize stopwords and stemmer
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# 5. Text preprocessing
def preprocess_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Tokenization
    tokens = wordpunct_tokenize(text)

    # Stopword removal and stemming
    words = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(words)


# Apply preprocessing
df["Cleaned_Text"] = df["Text"].apply(preprocess_text)

print("\nCleaned Text:")
print(df[["Text", "Cleaned_Text"]].head())

# 6. Sentiment classification using TextBlob
def analyze_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"


# Calculate polarity
df["Polarity"] = df["Text"].apply(
    lambda x: TextBlob(str(x)).sentiment.polarity
)

# Predict sentiment
df["Predicted_Sentiment"] = df["Text"].apply(
    analyze_sentiment
)

print("\nSentiment Analysis Results:")
print(df[["Text", "Predicted_Sentiment"]].head())

# 7. Sentiment distribution
counts = df["Predicted_Sentiment"].value_counts()

print("\nPredicted Sentiment Distribution:")
print(counts)

# 8. Save final results
df.to_csv("sentiment_results.csv", index=False)

print("\nResults saved successfully!")

# 9. Sentiment distribution visualization
plt.figure(figsize=(8, 5))

counts.plot(
    kind="bar",
    color=["orange", "green", "red"]
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("sentiment_distribution.png", dpi=300)
plt.show()

# 10. Generate word clouds
for sentiment in ["Positive", "Negative", "Neutral"]:

    text = " ".join(
        df.loc[
            df["Predicted_Sentiment"] == sentiment,
            "Cleaned_Text"
        ]
    )

    if not text.strip():
        continue

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="viridis"
    ).generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"{sentiment} Sentiment Word Cloud")

    plt.savefig(
        f"{sentiment.lower()}_wordcloud.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

print("\nSentiment Analysis Completed!")