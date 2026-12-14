"""Extract fixed Turkish phrase counts and select weighted word features."""
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import r_regression
from sklearn.utils.validation import check_is_fitted
from sklearn.feature_extraction.text import TfidfVectorizer


# The source language is Turkish. Translating these matching strings changes predictions.
POSITIVE = (
    "güçlü", "başarılı", "yüksek", "sağlam", "etkileyici", "mükemmel",
    "dikkat çekici", "dikkat çekiyor", "dikkat çeken", "dikkate değer",
    "öne çıkıyor", "öne çıkan", "takdire değer", "potansiyeli büyük",
)


# The contrast word meaning “however” is a heuristic marker of criticism.
NEGATIVE = (
    "ancak", "düşük", "yetersiz", "eksik", "zayıf", "sınırlı", "gelişmekte",
    "çalışması gerekiyor", "geliştirmesi gerekiyor", "geliştirilmesi gereken",
    "geliştirilmesi gerektiği", "daha fazla çalışma", "daha fazla pratik",
    "daha fazla deneyim", "gelişime açık", "gelişim alanları",
)

# Count potential separately even when it overlaps with praise.
POTENTIAL = (
    "potansiyel", "potansiyeli", "potansiyelin", "potansiyelini", "potansiyeline",
    "potansiyeliniz", "potansiyelinizin", "potansiyele", "potansiyelinin",
    "umut verici", "gelecek vaat eden", "gelecek vadediyor", "gelecek vadeden",
)
STOP_WORDS = sorted({
    "bir", "bu", "şu", "o", "ve", "ile", "için", "olarak", "olan", "de", "da",
    "çok", "oldukça", "gibi", "ise", "hem", "özellikle", "onun", "ki",
})
SENTIMENT_COLUMNS = ["positive_count", "negative_count", "potential_count",
                     "sentiment_score", "positive_ratio"]


def turkish_lower(text):
    if pd.isna(text):
        return ""
    # Normalize Unicode before lowercasing dotted and dotless Turkish letters.
    normalized = unicodedata.normalize("NFC", text)
    return normalized.translate(str.maketrans({"I": "ı", "İ": "i"})).lower()


def _phrase_pattern(phrases, *, allow_negation=False):
    alternatives = [r"\s+".join(re.escape(word) for word in phrase.split())
                    for phrase in sorted(phrases, key=len, reverse=True)]
    ending = r"(?:\s+(?P<negated>değil(?:di|dir)?))?" if allow_negation else ""
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)" + ending + r"(?!\w)")


_POSITIVE = _phrase_pattern(POSITIVE, allow_negation=True)
_NEGATIVE = _phrase_pattern(NEGATIVE)
_POTENTIAL = _phrase_pattern(POTENTIAL)


# Count fixed Turkish phrases. Negated praise counts as criticism.
def sentiment_features(series):
    rows = []
    for text in series.map(turkish_lower):
        positive = negative = 0
        for match in _POSITIVE.finditer(text):
            if match.group("negated"):
                negative += 1
            else:
                positive += 1
        negative += len(_NEGATIVE.findall(text))
        potential = len(_POTENTIAL.findall(text))
        polar = positive + negative
        rows.append((positive, negative, potential, positive - negative,
                     positive / polar if polar else 0.0))
    return pd.DataFrame(rows, index=series.index, columns=SENTIMENT_COLUMNS)


def mentor_word_vectorizer():
    return TfidfVectorizer(
        preprocessor=turkish_lower, lowercase=False, stop_words=STOP_WORDS,
        ngram_range=(1, 2), min_df=3,
    )


# Rank terms by absolute training Pearson correlation and reuse fitted indices.
class MentorTermSelector(TransformerMixin, BaseEstimator):
    def __init__(self, max_terms=100):
        self.max_terms = max_terms
    def fit(self, X, y):
        self.fit_transform(X, y)
        return self
    def fit_transform(self, X, y):
        self.vectorizer_ = mentor_word_vectorizer()
        try:
            matrix = self.vectorizer_.fit_transform(X)
        except ValueError as error:
            empty_vocabulary = ("empty vocabulary", "After pruning, no terms remain",
                                "max_df corresponds to < documents than min_df")
            if not any(reason in str(error) for reason in empty_vocabulary):
                raise
            self.indices_ = np.array([], dtype=int)
            self.terms_ = np.array([], dtype=object)
            self.idf_ = np.array([], dtype=float)
            return csr_matrix((len(X), 0))
        if y is None:
            raise ValueError("Term selection requires training scores.")
        target = np.asarray(y, dtype=float)
        if target.size != matrix.shape[0] or not np.isfinite(target).all():
            raise ValueError("Each comment requires one finite training score.")
        # Use a stable order to break equal correlations, including constant targets.
        scores = np.zeros(matrix.shape[1])
        if np.ptp(target) > 0:
            scores = np.abs(r_regression(matrix, target, force_finite=True))
        order = np.argsort(-scores, kind="stable")
        # Retain vocabulary order so training and inference columns match.
        self.indices_ = np.sort(order[:self.max_terms])
        self.terms_ = self.vectorizer_.get_feature_names_out()[self.indices_]
        self.idf_ = self.vectorizer_.idf_[self.indices_]
        return matrix[:, self.indices_]
    def transform(self, X):
        check_is_fitted(self, "indices_")
        if not self.indices_.size:
            return csr_matrix((len(X), 0))
        return self.vectorizer_.transform(X)[:, self.indices_]
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "terms_")
        return self.terms_.copy()


def mentor_vectorizer():
    return MentorTermSelector()
