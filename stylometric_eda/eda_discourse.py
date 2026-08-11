"""
Discourse & Coherence EDA for AI vs Human essay detection.
Computes discourse markers, function word fingerprints, sentence coherence,
Zipf's law, and sentence start patterns.

Usage: python stylometric_eda/eda_discourse.py
"""

import os
import re
import string
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.tokenize import sent_tokenize

# ── paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "data" / "ml_dataset_13200.csv"
FEATURES_PATH = ROOT / "discourse_features.csv"
PLOTS_DIR = ROOT / "plots_discourse"

# ── discourse marker lists ─────────────────────────────────────────────
DISCOURSE_MARKERS = {
    "additive": ["also", "furthermore", "moreover", "in addition", "besides"],
    "adversative": ["however", "but", "although", "nevertheless", "on the other hand"],
    "causal": ["because", "therefore", "so", "thus", "consequently", "as a result"],
    "sequential": ["first", "then", "next", "finally", "after that", "in conclusion"],
}
ALL_MARKERS = []
for markers in DISCOURSE_MARKERS.values():
    ALL_MARKERS.extend(markers)

# ── top 50 function words ─────────────────────────────────────────────
FUNCTION_WORDS = [
    "the", "a", "an", "is", "was", "are", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "with", "by", "from", "of", "about",
    "and", "or", "but", "not", "no", "if", "that", "this", "it", "its",
    "he", "she", "they", "we", "i", "you", "me", "him", "her", "us",
    "my", "his", "our", "your", "their", "has", "have", "had", "do", "does",
]

# ── simple POS heuristics (no spacy) ──────────────────────────────────
PRONOUNS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those",
    "what", "which", "who", "whom", "whose",
}
CONJUNCTIONS = {
    "and", "but", "or", "nor", "for", "yet", "so",
    "although", "because", "since", "while", "if", "when",
    "however", "therefore", "moreover", "furthermore", "nevertheless",
    "meanwhile", "otherwise", "instead", "besides", "consequently",
}
ARTICLES = {"a", "an", "the"}
PREPOSITIONS = {
    "in", "on", "at", "to", "for", "with", "by", "from", "of", "about",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "under", "over", "around", "among", "across", "against",
}
ADVERBS = {
    "also", "just", "then", "now", "here", "there", "always", "never",
    "often", "sometimes", "already", "still", "very", "really", "too",
    "quite", "rather", "perhaps", "certainly", "finally", "first",
}


def _words(text: str) -> list[str]:
    """Split text into lowercase alpha words."""
    return re.findall(r"[a-zA-Z]+", text.lower())


def _classify_first_word(word: str) -> str:
    """Classify a word into a rough POS category using heuristics."""
    w = word.lower().strip(string.punctuation)
    if not w:
        return "other"
    if w in PRONOUNS:
        return "pronoun"
    if w in CONJUNCTIONS:
        return "conjunction"
    if w in ARTICLES:
        return "article"
    if w in PREPOSITIONS:
        return "preposition"
    if w in ADVERBS:
        return "adverb"
    # Rough noun/verb heuristic: words ending in common verb suffixes
    if w.endswith(("ing", "ed", "ize", "ise", "ify", "ate")):
        return "verb"
    return "noun_or_other"


# ── feature extraction ─────────────────────────────────────────────────

def extract_features(text: str) -> dict:
    """Extract discourse and coherence features from a single essay."""
    features = {}
    text_lower = text.lower()
    words = _words(text)
    n_words = len(words) if words else 1
    sentences = sent_tokenize(text)
    n_sent = len(sentences) if sentences else 1

    # ── Discourse Markers ──────────────────────────────────────────────
    category_counts = {}
    total_markers = 0
    unique_markers_found = set()

    for category, markers in DISCOURSE_MARKERS.items():
        count = 0
        for marker in markers:
            # Use word boundary matching for multi-word markers
            occurrences = len(re.findall(r'\b' + re.escape(marker) + r'\b', text_lower))
            count += occurrences
            if occurrences > 0:
                unique_markers_found.add(marker)
        category_counts[category] = count
        total_markers += count
        features[f"dm_{category}_count"] = count

    features["dm_total_rate"] = total_markers / n_sent
    features["dm_diversity"] = len(unique_markers_found) / total_markers if total_markers > 0 else 0

    total_markers_safe = total_markers if total_markers > 0 else 1
    for category in DISCOURSE_MARKERS:
        features[f"dm_{category}_ratio"] = category_counts[category] / total_markers_safe

    # ── Function Word Fingerprint ──────────────────────────────────────
    word_counts = Counter(words)
    fw_counts = []
    total_fw = 0
    for fw in FUNCTION_WORDS:
        c = word_counts.get(fw, 0)
        features[f"fw_{fw}"] = c / n_words
        fw_counts.append(c)
        total_fw += c

    # Function word entropy
    fw_total = sum(fw_counts)
    if fw_total > 0:
        probs = [c / fw_total for c in fw_counts if c > 0]
        features["fw_entropy"] = -sum(p * math.log2(p) for p in probs)
    else:
        features["fw_entropy"] = 0.0

    # Function-to-content word ratio
    content_words = n_words - total_fw
    features["fw_to_content_ratio"] = total_fw / content_words if content_words > 0 else 0.0

    # ── Sentence-level Coherence ───────────────────────────────────────
    # Jaccard similarity between consecutive sentences
    sent_word_sets = [set(_words(s)) for s in sentences]
    jaccard_sims = []
    for i in range(len(sent_word_sets) - 1):
        a, b = sent_word_sets[i], sent_word_sets[i + 1]
        union = a | b
        if len(union) > 0:
            jaccard_sims.append(len(a & b) / len(union))
        else:
            jaccard_sims.append(0.0)

    features["coherence_jaccard_mean"] = np.mean(jaccard_sims) if jaccard_sims else 0.0
    features["coherence_jaccard_std"] = np.std(jaccard_sims, ddof=1) if len(jaccard_sims) > 1 else 0.0
    features["coherence_jaccard_min"] = np.min(jaccard_sims) if jaccard_sims else 0.0

    # TF-IDF cosine similarity between consecutive sentences
    if len(sentences) >= 2:
        try:
            tfidf = TfidfVectorizer()
            tfidf_matrix = tfidf.fit_transform(sentences)
            cos_sims = []
            for i in range(tfidf_matrix.shape[0] - 1):
                sim = cosine_similarity(tfidf_matrix[i:i+1], tfidf_matrix[i+1:i+2])[0, 0]
                cos_sims.append(sim)
            features["coherence_tfidf_cos_mean"] = np.mean(cos_sims) if cos_sims else 0.0
            features["coherence_tfidf_cos_std"] = np.std(cos_sims, ddof=1) if len(cos_sims) > 1 else 0.0
        except ValueError:
            features["coherence_tfidf_cos_mean"] = 0.0
            features["coherence_tfidf_cos_std"] = 0.0
    else:
        features["coherence_tfidf_cos_mean"] = 0.0
        features["coherence_tfidf_cos_std"] = 0.0

    # Sentence length coefficient of variation
    sent_word_lens = [len(s.split()) for s in sentences]
    mean_sl = np.mean(sent_word_lens) if sent_word_lens else 1
    std_sl = np.std(sent_word_lens, ddof=1) if len(sent_word_lens) > 1 else 0
    features["sent_len_cv"] = std_sl / mean_sl if mean_sl > 0 else 0.0

    # ── Zipf's Law Analysis ────────────────────────────────────────────
    if len(word_counts) >= 3:
        sorted_freqs = sorted(word_counts.values(), reverse=True)
        ranks = np.arange(1, len(sorted_freqs) + 1, dtype=float)
        log_ranks = np.log(ranks)
        log_freqs = np.log(np.array(sorted_freqs, dtype=float))
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_freqs)
        features["zipf_slope"] = slope
        features["zipf_r_squared"] = r_value ** 2
        features["zipf_deviation"] = abs(slope - (-1.0))
    else:
        features["zipf_slope"] = 0.0
        features["zipf_r_squared"] = 0.0
        features["zipf_deviation"] = 1.0

    # ── Sentence Start Patterns ────────────────────────────────────────
    first_words_raw = []
    first_bigrams = []
    for s in sentences:
        ws = s.split()
        if ws:
            fw = ws[0].lower().strip(string.punctuation)
            first_words_raw.append(fw)
            if len(ws) >= 2:
                sw = ws[1].lower().strip(string.punctuation)
                first_bigrams.append((fw, sw))

    # POS distribution of first words
    pos_counts = Counter(_classify_first_word(w) for w in first_words_raw)
    for pos in ["pronoun", "conjunction", "article", "preposition", "adverb", "verb", "noun_or_other"]:
        features[f"sent_start_{pos}_rate"] = pos_counts.get(pos, 0) / n_sent

    # Sentence opener diversity (unique first bigrams / total sentences)
    unique_bigrams = len(set(first_bigrams))
    features["opener_bigram_diversity"] = unique_bigrams / n_sent if n_sent > 0 else 0.0

    # Repeated opener rate (% of sentences starting with most common first word)
    if first_words_raw:
        fw_counter = Counter(first_words_raw)
        most_common_count = fw_counter.most_common(1)[0][1]
        features["repeated_opener_rate"] = most_common_count / n_sent
    else:
        features["repeated_opener_rate"] = 0.0

    return features


# ── main pipeline ──────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} essays loaded.")

    # Extract features
    print("Extracting discourse & coherence features...")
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
    # Exclude individual function word frequencies from summary table (too many)
    summary_cols = [c for c in feature_cols if not c.startswith("fw_") or c in ("fw_entropy", "fw_to_content_ratio")]

    print("\n" + "=" * 100)
    print("FEATURE SEPARABILITY: Human (label=0) vs AI (label=1)")
    print("=" * 100)

    human = feat_df[feat_df["label"] == 0]
    ai = feat_df[feat_df["label"] == 1]

    sep_rows = []
    for col in summary_cols:
        h = human[col].dropna()
        a = ai[col].dropna()
        pooled_std = np.sqrt(((len(h) - 1) * h.std()**2 + (len(a) - 1) * a.std()**2) / (len(h) + len(a) - 2))
        d = (a.mean() - h.mean()) / pooled_std if pooled_std > 0 else 0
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

    print(f"\n{'Feature':<32} {'Human Mean':>12} {'AI Mean':>12} {'Cohen d':>10} {'|d|':>8} {'KS stat':>10} {'KS p':>12}")
    print("-" * 98)
    for _, r in sep_df.iterrows():
        print(f"{r['feature']:<32} {r['human_mean']:>12.4f} {r['ai_mean']:>12.4f} {r['cohens_d']:>10.4f} {r['abs_d']:>8.4f} {r['ks_stat']:>10.4f} {r['ks_pvalue']:>12.2e}")

    # ── plots ──────────────────────────────────────────────────────────
    print("\nGenerating plots...")

    label_colors = {"Human": "#4C72B0", "AI": "#DD8452"}
    source_colors = {
        "human": "#4C72B0",
        "codex": "#C44E52",
        "claude": "#55A868",
        "human_like_ai": "#8172B3",
        "proofread_ai": "#CCB974",
    }

    feat_df["label_str"] = feat_df["label"].map({0: "Human", 1: "AI"})

    # Plot summary features (not individual fw_ features)
    for col in summary_cols:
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
    corr = feat_df[summary_cols].corr()
    fig, ax = plt.subplots(figsize=(18, 16))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(summary_cols)))
    ax.set_yticks(range(len(summary_cols)))
    ax.set_xticklabels(summary_cols, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(summary_cols, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Discourse & Coherence Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=100)
    plt.close(fig)

    print(f"\nPlots saved to {PLOTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
