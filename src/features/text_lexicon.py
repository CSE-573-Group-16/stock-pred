"""Text sentiment and lexicon features using VADER and finance wordlists."""

import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from typing import Optional

# Download VADER lexicon if not present
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

# Minimal finance wordlists (extendable)
POSITIVE_WORDS = [
    "profit", "gain", "growth", "surge", "rally", "soar", "jump", "rise",
    "beat", "exceed", "strong", "positive", "bullish", "upgrade", "buy"
]

NEGATIVE_WORDS = [
    "loss", "decline", "fall", "drop", "plunge", "crash", "miss", "weak",
    "negative", "bearish", "downgrade", "sell", "concern", "risk", "worry"
]

UNCERTAIN_WORDS = [
    "uncertain", "volatile", "unclear", "maybe", "perhaps", "might", "could",
    "possibly", "speculation", "rumor", "unpredictable", "mixed"
]


def _get_vader_analyzer() -> SentimentIntensityAnalyzer:
    """Get or create VADER sentiment analyzer."""
    return SentimentIntensityAnalyzer()


def compute_lexicon_features(title: str, body: str) -> dict:
    """
    Compute lexicon-based features from title and body text.
    
    Args:
        title: Article title
        body: Article body text (first 500 chars used)
        
    Returns:
        Dictionary with features:
            - vader_compound: VADER compound score
            - pos_count: Count of positive words
            - neg_count: Count of negative words
            - uncertain_count: Count of uncertain words
    """
    # Combine title and body (limit body to 500 chars)
    text = f"{title}. {body[:500]}"
    text_lower = text.lower()
    
    # VADER sentiment
    analyzer = _get_vader_analyzer()
    vader_scores = analyzer.polarity_scores(text)
    vader_compound = vader_scores["compound"]
    
    # Word counts
    pos_count = sum(1 for word in POSITIVE_WORDS if word.lower() in text_lower)
    neg_count = sum(1 for word in NEGATIVE_WORDS if word.lower() in text_lower)
    uncertain_count = sum(1 for word in UNCERTAIN_WORDS if word.lower() in text_lower)
    
    return {
        "vader_compound": vader_compound,
        "pos_count": pos_count,
        "neg_count": neg_count,
        "uncertain_count": uncertain_count
    }


def add_lexicon_features(df_news: pd.DataFrame) -> pd.DataFrame:
    """
    Add lexicon features to news dataframe.
    
    Args:
        df_news: DataFrame with columns: title, body
        
    Returns:
        DataFrame with lexicon features added (prefixed with "lex_")
    """
    df = df_news.copy()
    
    # Handle empty dataframe
    if len(df) == 0:
        # Return empty dataframe with lexicon feature columns
        df["lex_vader_compound"] = pd.Series(dtype=float)
        df["lex_pos_count"] = pd.Series(dtype=int)
        df["lex_neg_count"] = pd.Series(dtype=int)
        df["lex_uncertain_count"] = pd.Series(dtype=int)
        return df
    
    # Compute features for each row
    features_list = []
    for idx, row in df.iterrows():
        features = compute_lexicon_features(
            str(row.get("title", "")),
            str(row.get("body", ""))
        )
        features_list.append(features)
    
    # Add as columns
    for key, values in zip(features_list[0].keys(), zip(*[f.values() for f in features_list])):
        df[f"lex_{key}"] = list(values)
    
    return df

