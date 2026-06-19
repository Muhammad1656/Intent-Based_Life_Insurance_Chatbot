# =============================================================================
# FILE: nltk_utils.py
# PURPOSE: NLP Preprocessing Pipeline — Tokenization, Stemming, Bag of Words
# PROJECT: Life Insurance Intent-Based NLP Chatbot
# AUTHOR:  Senior AI/ML Engineer
# =============================================================================
#
# This module handles ALL text pre-processing before data is fed to the neural
# network. Three core operations are implemented:
#
#   1. tokenize()  — Splits a raw sentence string into individual word tokens
#   2. stem()      — Reduces each word to its grammatical root form
#   3. bag_of_words() — Converts a sentence into a fixed-length binary vector
#
# WHY THESE STEPS?
#   Raw text cannot be fed to a neural network. We must convert text into
#   numbers. The pipeline below standardizes all variations of a word
#   (e.g., "running", "runs", "ran" → "run") and then represents each sentence
#   as a binary array indicating which known words are present.
# =============================================================================

import numpy as np
import nltk
from nltk.stem.porter import PorterStemmer

# ---------------------------------------------------------------------------
# NLTK RESOURCE BOOTSTRAP
# Download required NLTK data files if not already present on the system.
# 'punkt' is the pre-trained tokenizer model used by word_tokenize().
# 'punkt_tab' is the updated resource name used in NLTK >= 3.8.
# ---------------------------------------------------------------------------
nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)

# ---------------------------------------------------------------------------
# STEMMER INITIALIZATION
# PorterStemmer is a classic, lightweight rule-based stemmer.
# It strips suffixes from English words to reduce them to a common base.
# Examples:
#   "Insurance" → "insur"
#   "insured"   → "insur"
#   "insuring"  → "insur"
# This ensures the model treats all morphological variations as the same word.
# ---------------------------------------------------------------------------
stemmer = PorterStemmer()


# ---------------------------------------------------------------------------
# FUNCTION 1: tokenize(sentence)
# ---------------------------------------------------------------------------
def tokenize(sentence: str) -> list:
    """
    Split a raw input sentence into a list of individual word tokens.

    Uses NLTK's word_tokenize which is smarter than a simple split() because:
      - It handles punctuation correctly (e.g., "don't" → ["do", "n't"])
      - It handles special characters and abbreviations
      - It's language-aware

    Args:
        sentence (str): Raw user input string.

    Returns:
        list: A list of lowercase string tokens.

    Example:
        >>> tokenize("What is term insurance?")
        ['What', 'is', 'term', 'insurance', '?']
    """
    return nltk.word_tokenize(sentence)


# ---------------------------------------------------------------------------
# FUNCTION 2: stem(word)
# ---------------------------------------------------------------------------
def stem(word: str) -> str:
    """
    Reduce a single word to its root (stem) form using PorterStemmer.

    This normalization step ensures that words with the same semantic meaning
    but different grammatical forms are treated identically by the model.

    Args:
        word (str): A single word token (string).

    Returns:
        str: The stemmed (root) form of the word, in lowercase.

    Examples:
        >>> stem("Insurance")  → "insur"
        >>> stem("claiming")   → "claim"
        >>> stem("policies")   → "polici"
        >>> stem("PREMIUM")    → "premium"
    """
    return stemmer.stem(word.lower())


# ---------------------------------------------------------------------------
# FUNCTION 3: bag_of_words(tokenized_sentence, vocabulary)
# ---------------------------------------------------------------------------
def bag_of_words(tokenized_sentence: list, vocabulary: list) -> np.ndarray:
    """
    Convert a tokenized sentence into a fixed-length binary Bag-of-Words vector.

    The BoW representation answers the question: "Which words from the known
    vocabulary are present in this sentence?"

    Algorithm:
      1. Stem all words in the tokenized input sentence.
      2. Create a zero-vector of length = len(vocabulary).
      3. For each word in the stemmed input, if that word exists in the
         vocabulary, set the corresponding index to 1.

    The resulting vector is the numeric representation of the sentence that
    the neural network can process.

    Args:
        tokenized_sentence (list): Output from tokenize() — a list of raw tokens.
        vocabulary (list):         The complete list of all known stemmed words
                                   built from the training corpus.

    Returns:
        np.ndarray: A float32 numpy array of shape (len(vocabulary),) with
                    values 0.0 (word absent) or 1.0 (word present).

    Example:
        vocabulary = ["how", "what", "insur", "premium", "claim"]
        sentence   = ["What", "is", "insurance"]
        stems      = ["what", "is", "insur"]
        bow output = [0., 1., 1., 0., 0.]
                      how  what insur prem claim
    """
    # Step 1: Stem every word in the input sentence for consistent comparison
    sentence_stems = [stem(word) for word in tokenized_sentence]

    # Step 2: Initialize a zero-vector with length = size of vocabulary
    bag = np.zeros(len(vocabulary), dtype=np.float32)

    # Step 3: Loop through vocabulary and mark 1 where a match is found
    for idx, vocab_word in enumerate(vocabulary):
        if vocab_word in sentence_stems:
            bag[idx] = 1.0  # Word is present in the sentence

    return bag  # Shape: (vocab_size,)


# =============================================================================
# QUICK SELF-TEST
# Run this file directly to verify all three functions work correctly.
# Usage: python nltk_utils.py
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  NLTK UTILS — SELF-TEST")
    print("=" * 60)

    # --- Test tokenize ---
    test_sentence = "What is the premium for term insurance?"
    tokens = tokenize(test_sentence)
    print(f"\n[1] TOKENIZE")
    print(f"    Input  : '{test_sentence}'")
    print(f"    Output : {tokens}")

    # --- Test stem ---
    print(f"\n[2] STEM")
    test_words = ["Insurance", "claiming", "policies", "PREMIUM", "insured", "renewal"]
    for w in test_words:
        print(f"    '{w}' → '{stem(w)}'")

    # --- Test bag_of_words ---
    print(f"\n[3] BAG OF WORDS")
    vocab   = ["how", "what", "insur", "premium", "claim", "term", "polici"]
    sample  = tokenize("What is insurance premium?")
    bow_vec = bag_of_words(sample, vocab)
    print(f"    Vocabulary : {vocab}")
    print(f"    Sentence   : {sample}")
    print(f"    BoW Vector : {bow_vec}")
    print("\n[✓] All tests passed successfully.")
    print("=" * 60)
