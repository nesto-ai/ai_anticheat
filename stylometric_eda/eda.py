"""
Stylometric EDA for AI vs Human essay detection.
Computes writing-style features and visualizes distributions.

Usage: python stylometric_eda/eda.py
"""

import os
import re
import string
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import nltk
from nltk.tokenize import sent_tokenize

# ── paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "data" / "ml_dataset_13200.csv"
FEATURES_PATH = ROOT / "features.csv"
PLOTS_DIR = ROOT / "plots"

# ── common words list (top ~1000) ──────────────────────────────────────
# Use nltk stopwords + manually extend with high-frequency English words.
# This is a rough proxy — good enough for EDA.
_STOPWORDS = set(nltk.corpus.stopwords.words("english"))
_COMMON_EXTRAS = {
    "said", "would", "could", "also", "one", "two", "three", "make", "like",
    "time", "just", "know", "take", "people", "come", "think", "good", "new",
    "first", "last", "long", "great", "little", "right", "old", "big", "high",
    "small", "large", "next", "early", "young", "important", "few", "public",
    "bad", "much", "many", "way", "back", "day", "man", "woman", "thing",
    "use", "get", "go", "see", "look", "find", "give", "tell", "say", "work",
    "call", "try", "ask", "need", "feel", "become", "leave", "put", "mean",
    "keep", "let", "begin", "seem", "help", "show", "hear", "play", "run",
    "move", "live", "believe", "happen", "write", "provide", "read", "stand",
    "lose", "pay", "meet", "include", "continue", "set", "learn", "change",
    "lead", "understand", "watch", "follow", "stop", "create", "speak",
    "allow", "add", "grow", "open", "walk", "win", "offer", "remember",
    "love", "consider", "appear", "buy", "wait", "serve", "die", "send",
    "expect", "build", "stay", "fall", "cut", "reach", "kill", "remain",
    "suggest", "raise", "pass", "sell", "require", "report", "decide",
    "pull", "develop", "place", "world", "hand", "part", "school", "year",
    "every", "program", "city", "student", "family", "fact", "child",
    "game", "night", "life", "point", "home", "water", "room", "mother",
    "area", "money", "story", "state", "book", "word", "food", "body",
    "country", "father", "head", "friend", "problem", "side", "house",
    "kind", "name", "line", "question", "job", "group", "number", "end",
    "company", "war", "power", "girl", "boy", "car", "idea", "face",
    "business", "case", "week", "month", "system", "plan", "table",
    "need", "want", "even", "still", "well", "never", "really", "always",
    "often", "away", "sure", "hard", "already", "enough", "quite", "pretty",
    "since", "ago", "around", "ever", "yet", "almost", "perhaps", "together",
    "anything", "nothing", "everything", "something", "someone", "everyone",
    "another", "being", "going", "having", "doing", "getting", "making",
    "coming", "looking", "trying", "lot", "got", "went", "done", "made",
    "came", "told", "took", "thought", "gave", "saw", "found", "knew",
    "left", "started", "called", "asked", "used", "wanted", "needed",
    "because", "however", "although", "though", "while", "until", "after",
    "before", "during", "about", "through", "between", "under", "over",
    "very", "really", "too", "more", "most", "less", "least", "better",
    "best", "worse", "worst", "able", "human", "different", "same", "other",
}
COMMON_WORDS = _STOPWORDS | _COMMON_EXTRAS  # ~1000 words


# ── feature extraction ─────────────────────────────────────────────────

def _words(text: str) -> list[str]:
    """Split text into lowercase alpha words."""
    return re.findall(r"[a-zA-Z]+", text.lower())


def _count_mid_sentence_caps(text: str, sentences: list[str]) -> int:
    """Count words that are capitalised but are NOT the first word of a sentence."""
    count = 0
    for sent in sentences:
        words = sent.split()
        for w in words[1:]:  # skip first word
            stripped = w.strip(string.punctuation)
            if stripped and stripped[0].isupper() and not stripped.isupper():
                count += 1
    return count


def extract_features(text: str) -> dict:
    """Extract all stylometric features from a single essay."""
    features = {}

    # Sentence-level
    sentences = sent_tokenize(text)
    n_sent = len(sentences) if sentences else 1
    features["sentence_count"] = n_sent

    sent_word_lens = [len(s.split()) for s in sentences]
    sent_char_lens = [len(s) for s in sentences]

    features["sent_len_words_mean"] = np.mean(sent_word_lens) if sent_word_lens else 0
    features["sent_len_words_std"] = np.std(sent_word_lens, ddof=1) if len(sent_word_lens) > 1 else 0
    features["sent_len_words_skew"] = float(stats.skew(sent_word_lens)) if len(sent_word_lens) > 2 else 0
    features["sent_len_chars_mean"] = np.mean(sent_char_lens) if sent_char_lens else 0
    features["sent_len_chars_std"] = np.std(sent_char_lens, ddof=1) if len(sent_char_lens) > 1 else 0

    # Word-level
    words = _words(text)
    n_words = len(words) if words else 1
    word_lengths = [len(w) for w in words]

    features["word_count"] = n_words
    features["avg_word_length"] = np.mean(word_lengths) if word_lengths else 0
    features["word_length_std"] = np.std(word_lengths, ddof=1) if len(word_lengths) > 1 else 0
    features["pct_short_words"] = sum(1 for l in word_lengths if l <= 3) / n_words
    features["pct_long_words"] = sum(1 for l in word_lengths if l >= 8) / n_words

    # Vocabulary richness
    unique_words = set(words)
    n_unique = len(unique_words) if unique_words else 1
    features["ttr"] = n_unique / n_words

    word_counts = Counter(words)
    hapax = sum(1 for c in word_counts.values() if c == 1)
    features["hapax_ratio"] = hapax / n_unique

    sophisticated = sum(1 for w in words if w not in COMMON_WORDS)
    features["vocab_sophistication"] = sophisticated / n_words

    # Punctuation & formatting
    features["comma_rate"] = text.count(",") / n_sent
    n_period = text.count(".")
    n_excl = text.count("!")
    n_quest = text.count("?")
    total_end = n_period + n_excl + n_quest
    total_end = total_end if total_end > 0 else 1
    features["period_ratio"] = n_period / total_end
    features["exclamation_ratio"] = n_excl / total_end
    features["question_ratio"] = n_quest / total_end

    features["ellipsis_count"] = len(re.findall(r"\.{3}", text))
    features["quote_count"] = text.count('"') + text.count("'") + text.count("\u201c") + text.count("\u201d")
    features["irregular_caps"] = _count_mid_sentence_caps(text, sentences)

    # Repetition & structure
    if len(words) >= 2:
        bigrams = list(zip(words, words[1:]))
        bigram_counts = Counter(bigrams)
        repeated_bigrams = sum(c - 1 for c in bigram_counts.values() if c > 1)
        features["bigram_repeat_rate"] = repeated_bigrams / len(bigrams) if bigrams else 0
    else:
        features["bigram_repeat_rate"] = 0

    if len(words) >= 3:
        trigrams = list(zip(words, words[1:], words[2:]))
        trigram_counts = Counter(trigrams)
        repeated_trigrams = sum(c - 1 for c in trigram_counts.values() if c > 1)
        features["trigram_repeat_rate"] = repeated_trigrams / len(trigrams) if trigrams else 0
    else:
        features["trigram_repeat_rate"] = 0

    first_words = set()
    for s in sentences:
        w = s.split()
        if w:
            first_words.add(w[0].lower().strip(string.punctuation))
    features["sent_start_diversity"] = len(first_words) / n_sent

    features["paragraph_count"] = len(re.split(r"\n\s*\n", text.strip())) if text.strip() else 1

    return features


# ── main pipeline ──────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} essays loaded.")

    # Extract features
    print("Extracting stylometric features...")
    records = []
    for i, row in df.iterrows():
        text = str(row["input"]) if pd.notna(row["input"]) else ""
        feat = extract_features(text)
        feat["id"] = row["id"]
        feat["label"] = row["label"]
        feat["source"] = row["source"]
        records.append(feat)
        if (i + 1) % 2000 == 0:
            print(f"  processed {i + 1}/{len(df)}")

    feat_df = pd.DataFrame(records)

    # Reorder: id, features..., source, label
    feature_cols = [c for c in feat_df.columns if c not in ("id", "label", "source")]
    feat_df = feat_df[["id"] + feature_cols + ["source", "label"]]
    feat_df.to_csv(FEATURES_PATH, index=False)
    print(f"Features saved to {FEATURES_PATH}")

    # ── separability table ─────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("FEATURE SEPARABILITY: Human (label=0) vs AI (label=1)")
    print("=" * 80)

    human = feat_df[feat_df["label"] == 0]
    ai = feat_df[feat_df["label"] == 1]

    sep_rows = []
    for col in feature_cols:
        h = human[col].dropna()
        a = ai[col].dropna()
        # Cohen's d
        pooled_std = np.sqrt(((len(h) - 1) * h.std()**2 + (len(a) - 1) * a.std()**2) / (len(h) + len(a) - 2))
        d = (a.mean() - h.mean()) / pooled_std if pooled_std > 0 else 0
        # KS statistic
        ks_stat, ks_p = stats.ks_2samp(h, a)
        sep_rows.append({
            "feature": col,
            "human_mean": h.mean(),
            "ai_mean": a.mean(),
            "cohens_d": d,
            "abs_d": abs(d),
            "ks_stat": ks_stat,
            "ks_pvalue": ks_p,
        })

    sep_df = pd.DataFrame(sep_rows).sort_values("abs_d", ascending=False)

    print(f"\n{'Feature':<28} {'Human Mean':>12} {'AI Mean':>12} {'Cohen d':>10} {'|d|':>8} {'KS stat':>10} {'KS p':>12}")
    print("-" * 94)
    for _, r in sep_df.iterrows():
        print(f"{r['feature']:<28} {r['human_mean']:>12.4f} {r['ai_mean']:>12.4f} {r['cohens_d']:>10.4f} {r['abs_d']:>8.4f} {r['ks_stat']:>10.4f} {r['ks_pvalue']:>12.2e}")

    # ── plots ──────────────────────────────────────────────────────────
    print("\nGenerating plots...")

    # Color palette
    label_colors = {"Human": "#4C72B0", "AI": "#DD8452"}
    source_colors = {
        "human": "#4C72B0",
        "codex": "#C44E52",
        "claude": "#55A868",
        "human_like_ai": "#8172B3",
        "proofread_ai": "#CCB974",
    }

    feat_df["label_str"] = feat_df["label"].map({0: "Human", 1: "AI"})

    for col in feature_cols:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: Human vs AI violin
        ax = axes[0]
        data_human = feat_df.loc[feat_df["label"] == 0, col].dropna()
        data_ai = feat_df.loc[feat_df["label"] == 1, col].dropna()

        parts = ax.violinplot([data_human, data_ai], positions=[0, 1], showmeans=True, showmedians=True)
        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(list(label_colors.values())[i])
            pc.set_alpha(0.7)
        for key in ("cmeans", "cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_color("black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Human", "AI"])
        ax.set_title(f"{col} — Human vs AI")
        ax.set_ylabel(col)

        # Right: breakdown by source
        ax2 = axes[1]
        sources = ["human", "codex", "claude", "human_like_ai", "proofread_ai"]
        source_data = []
        source_labels = []
        for src in sources:
            d = feat_df.loc[feat_df["source"] == src, col].dropna()
            if len(d) > 0:
                source_data.append(d)
                source_labels.append(src)

        if source_data:
            parts2 = ax2.violinplot(source_data, positions=range(len(source_data)), showmeans=True, showmedians=True)
            for i, pc in enumerate(parts2["bodies"]):
                pc.set_facecolor(source_colors.get(source_labels[i], "#999999"))
                pc.set_alpha(0.7)
            for key in ("cmeans", "cmedians", "cmins", "cmaxes", "cbars"):
                if key in parts2:
                    parts2[key].set_color("black")
            ax2.set_xticks(range(len(source_labels)))
            ax2.set_xticklabels(source_labels, rotation=30, ha="right")
        ax2.set_title(f"{col} — by source")
        ax2.set_ylabel(col)

        plt.tight_layout()
        fig.savefig(PLOTS_DIR / f"{col}.png", dpi=100)
        plt.close(fig)

    # Correlation heatmap
    print("Generating correlation heatmap...")
    corr = feat_df[feature_cols].corr()
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(feature_cols)))
    ax.set_yticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(feature_cols, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=100)
    plt.close(fig)

    print(f"\nPlots saved to {PLOTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
