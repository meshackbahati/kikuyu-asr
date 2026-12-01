"""Text normalization and character coverage checks for Kikuyu transcripts.

Normalization is shared by training, evaluation and reference scoring so that
a model is never penalised for a difference in punctuation or spacing that the
vocabulary cannot express. The 35-token Kikuyu vocabulary of
``facebook/mms-1b-all`` (``vocabs/kik.txt``) contains letters, a hyphen, two
apostrophe forms, the blank token ``|`` and digits 0, 1, 2 and 4 only, so
sentence punctuation is removed and curly quotation marks are mapped to their
ASCII equivalents.
"""

import re
import unicodedata
from collections import Counter

# Apostrophe variants which are not part of the Kikuyu vocabulary are mapped to
# the ASCII form, which is. The modifier-letter apostrophe U+02BC is left
# untouched because it is itself a vocabulary token.
_APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "`": "'", "´": "'"})

# En and em dashes are mapped to the hyphen token rather than discarded.
_DASHES = str.maketrans({"–": "-", "—": "-", "‐": "-", "‑": "-", "‒": "-", "―": "-"})

_PUNCTUATION = re.compile(r"[.,?!;:\"“”„«»()\[\]{}<>/\\@#$%^&*_+=~|]")

_WHITESPACE = re.compile(r"\s+")

BLANK_TOKEN = "|"


def normalize_text(text):
    """Return a lower-cased, punctuation-free, single-spaced form of ``text``."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_APOSTROPHES)
    text = text.translate(_DASHES)
    text = text.lower()
    text = _PUNCTUATION.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text


def out_of_vocabulary(text, vocab):
    """Return sorted characters in ``text`` which the tokenizer cannot express."""
    return sorted({ch for ch in text if ch != " " and ch not in vocab})


def has_out_of_vocabulary(text, vocab):
    """Return True when a transcript contains characters absent from ``vocab``."""
    return bool(out_of_vocabulary(text, vocab))


def strip_out_of_vocabulary(text, vocab):
    """Remove out-of-vocabulary characters and collapse the resulting space."""
    kept = [ch for ch in text if ch == " " or ch in vocab]
    return _WHITESPACE.sub(" ", "".join(kept)).strip()


def character_coverage(texts, vocab):
    """Count how many characters of ``texts`` the vocabulary cannot represent.

    Returns a dictionary with the total number of non-space characters, the
    count of out-of-vocabulary characters, the out-of-vocabulary rate, and a
    ``missing`` mapping from character to occurrence count.
    """
    missing = Counter()
    total = 0
    for text in texts:
        for ch in normalize_text(text):
            if ch == " ":
                continue
            total += 1
            if ch not in vocab:
                missing[ch] += 1
    missing_total = sum(missing.values())
    return {
        "total_characters": total,
        "out_of_vocabulary_characters": missing_total,
        "out_of_vocabulary_rate": (missing_total / total) if total else 0.0,
        "missing": dict(missing.most_common()),
    }
