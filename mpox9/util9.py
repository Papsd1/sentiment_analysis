import pandas as pd
import re
import requests
from textblob import TextBlob

# Clean tweet text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^A-Za-z0-9 ]+', '', text)
    return text.strip()

# Sentiment analyzer using TextBlob
def analyze_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        sentiment = "Positive"
    elif polarity < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"
    return sentiment, polarity

# Detect misinformation keywords
def detect_misinformation(text):
    keywords = {
        "vaccine": "Vaccine misinformation",
        "con": "Conspiracy Theory",
        "hoax": "Denial or hoax claims",
        "bioweapon": "Conspiracy Theory",
        "lab-made": "Conspiracy Theory",
        "fake": "Denies authenticity of the virus",
        "lie": "Denies authenticity of the virus",
        "plandemic": "Conspiracy Theory"
    }
    for key, reason in keywords.items():
        if key in text:
            return True, reason
    return False, "Legitimate"

# Fetch tweets with error handling and limits
def fetch_tweets(query, count):
    BEARER_TOKEN = "AAAAAAAAAAAAAAAAAAAAAGKN0AEAAAAAn6iS%2FjPrVcIuZQf4f6Ld5FJ5WI0%3D9bE7rA7JoszRyFhkemhnZvYekH6FxoDnsPpvoY0p85xaPNTYtC"
    headers = {"Authorization": f"Bearer {BEARER_TOKEN}"}

    tweets = []
    max_results = 20
    total_tweets = 120
    pages = min(total_tweets // max_results, count // max_results)

    next_token = None
    for _ in range(pages):
        params = {
            "query": query,
            "max_results": max_results,
            "tweet.fields": "created_at",
        }
        if next_token:
            params["next_token"] = next_token

        url = "https://api.twitter.com/2/tweets/search/recent"
        response = requests.get(url, headers=headers, params=params)

        if response.status_code == 429:
            raise Exception("❌ Rate limit exceeded. You’ve reached your free-tier tweet limit.")
        elif response.status_code == 401:
            raise Exception("❌ Unauthorized. Check your Bearer Token.")
        elif response.status_code != 200:
            raise Exception(f"Twitter API error: {response.status_code}\n{response.text}")

        data = response.json()
        tweets += data.get("data", [])

        if "next_token" not in data.get("meta", {}):
            break
        next_token = data["meta"]["next_token"]

    if not tweets:
        raise Exception("❌ No tweets found for the given query.")

    df = pd.DataFrame(tweets)
    df.rename(columns={"text": "tweet", "created_at": "date"}, inplace=True)
    return df
