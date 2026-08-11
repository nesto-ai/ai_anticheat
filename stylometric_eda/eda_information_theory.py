"""
Information Theory & Distribution Shape EDA for AI vs Human essay detection.

Features: entropy measures, vocabulary distribution shape, burstiness,
text predictability, and distribution tests.

Usage: python stylometric_eda/eda_information_theory.py
"""

import gzip
import math
import os
import re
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
FEATURES_PATH = ROOT / "features_information_theory.csv"
PLOTS_DIR = ROOT / "plots_information_theory"

_STOPWORDS = set(nltk.corpus.stopwords.words("english"))


# ── helpers ────────────────────────────────────────────────────────────

def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+", text.lower())


def _entropy(counts: list[int]) -> float:
    """Shannon entropy from a list of counts."""
    total = sum(counts)
    if total == 0:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    return -sum(p * math.log2(p) for p in probs)


def _lz_complexity(text: str) -> int:
    """Lempel-Ziv complexity: number of distinct substrings in sequential decomposition."""
    n = len(text)
    if n == 0:
        return 0
    i = 0
    complexity = 0
    seen = set()
    current = ""
    while i < n:
        current += text[i]
        if current not in seen:
            seen.add(current)
            complexity += 1
            current = ""
        i += 1
    if current:
        complexity += 1
    return complexity


def _max_repeated_substring_ratio(words: list[str]) -> float:
    """Ratio of longest repeated substring length to total word count."""
    n = len(words)
    if n < 2:
        return 0.0
    text = " ".join(words)
    text_len = len(text)
    # Binary search on length; use suffix-based approach for efficiency
    # For essay-length texts (~200 words), a simple approach is fine
    best = 0
    # Check substrings of words rather than characters for speed
    for length in range(1, n // 2 + 1):
        found = False
        seen = set()
        for start in range(n - length + 1):
            sub = tuple(words[start:start + length])
            if sub in seen:
                best = length
                found = True
                break
            seen.add(sub)
        if not found and length > best + 5:
            break
    return best / n if n > 0 else 0.0


# ── feature extraction ─────────────────────────────────────────────────

def extract_features(text: str) -> dict:
    features = {}
    words = _words(text)
    n_words = len(words) if words else 1
    word_counts = Counter(words)
    sentences = sent_tokenize(text)
    n_sent = len(sentences) if sentences else 1

    # ── Entropy Measures ───────────────────────────────────────────────
    # Word unigram entropy
    features["unigram_entropy"] = _entropy(list(word_counts.values()))

    # Word bigram entropy
    if len(words) >= 2:
        bigrams = list(zip(words, words[1:]))
        bigram_counts = Counter(bigrams)
        features["bigram_entropy"] = _entropy(list(bigram_counts.values()))
    else:
        features["bigram_entropy"] = 0.0

    # Per-sentence entropy stats
    sent_entropies = []
    for sent in sentences:
        sent_words = _words(sent)
        if sent_words:
            sc = Counter(sent_words)
            sent_entropies.append(_entropy(list(sc.values())))
    if sent_entropies:
        features["sent_entropy_mean"] = np.mean(sent_entropies)
        features["sent_entropy_std"] = np.std(sent_entropies, ddof=1) if len(sent_entropies) > 1 else 0.0
        features["sent_entropy_min"] = np.min(sent_entropies)
        features["sent_entropy_max"] = np.max(sent_entropies)
    else:
        features["sent_entropy_mean"] = 0.0
        features["sent_entropy_std"] = 0.0
        features["sent_entropy_min"] = 0.0
        features["sent_entropy_max"] = 0.0

    # Entropy rate: bigram - unigram (conditional entropy proxy)
    features["entropy_rate"] = features["bigram_entropy"] - features["unigram_entropy"]

    # ── Vocabulary Distribution Shape ──────────────────────────────────
    N = n_words
    V = len(word_counts)

    # Yule's K: K = 10^4 * (sum(i^2 * V(i)) - N) / N^2
    freq_spectrum = Counter(word_counts.values())  # V(i) = number of words appearing i times
    sum_i2_vi = sum(i * i * vi for i, vi in freq_spectrum.items())
    features["yules_k"] = 1e4 * (sum_i2_vi - N) / (N * N) if N > 0 else 0.0

    # Simpson's Diversity Index: 1 - sum(n_i * (n_i - 1)) / (N * (N - 1))
    if N > 1:
        sum_ni_ni1 = sum(c * (c - 1) for c in word_counts.values())
        features["simpsons_d"] = 1.0 - sum_ni_ni1 / (N * (N - 1))
    else:
        features["simpsons_d"] = 0.0

    # Brunet's W: W = N^(V^(-0.172))
    if N > 0 and V > 0:
        features["brunets_w"] = N ** (V ** -0.172)
    else:
        features["brunets_w"] = 0.0

    # Honoré's R: R = 100 * log(N) / (1 - V1/V) where V1 = hapax legomena count
    V1 = freq_spectrum.get(1, 0)
    if V > 0 and V1 < V and N > 1:
        features["honores_r"] = 100.0 * math.log(N) / (1.0 - V1 / V)
    else:
        features["honores_r"] = 0.0

    # Sichel's S: proportion of vocabulary appearing exactly twice
    V2 = freq_spectrum.get(2, 0)
    features["sichels_s"] = V2 / V if V > 0 else 0.0

    # ── Burstiness Measures ────────────────────────────────────────────
    # Word burstiness: inter-arrival time variance vs uniform for top-20 content words
    content_words = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    content_counts = Counter(content_words)
    top_content = [w for w, _ in content_counts.most_common(20) if content_counts[w] >= 2]

    burstiness_scores = []
    for word in top_content:
        positions = [i for i, w in enumerate(words) if w == word]
        if len(positions) < 2:
            continue
        inter_arrival = np.diff(positions).astype(float)
        if len(inter_arrival) > 1:
            # Burstiness = (std - mean) / (std + mean), ranges from -1 (periodic) to 1 (bursty)
            mu = np.mean(inter_arrival)
            sigma = np.std(inter_arrival, ddof=1)
            if mu + sigma > 0:
                burstiness_scores.append((sigma - mu) / (sigma + mu))
    features["word_burstiness"] = np.mean(burstiness_scores) if burstiness_scores else 0.0

    # Sentence length burstiness: autocorrelation at lag 1, 2, 3
    sent_lens = np.array([len(s.split()) for s in sentences], dtype=float)
    if len(sent_lens) > 3 and np.std(sent_lens) > 0:
        centered = sent_lens - np.mean(sent_lens)
        var = np.sum(centered ** 2)
        for lag in [1, 2, 3]:
            if len(centered) > lag and var > 0:
                ac = np.sum(centered[:-lag] * centered[lag:]) / var
                features[f"sent_len_autocorr_lag{lag}"] = ac
            else:
                features[f"sent_len_autocorr_lag{lag}"] = 0.0
    else:
        for lag in [1, 2, 3]:
            features[f"sent_len_autocorr_lag{lag}"] = 0.0

    # Vocabulary introduction rate: log fit slope of new-word accumulation curve
    if len(words) > 5:
        seen = set()
        new_word_curve = []
        for i, w in enumerate(words):
            seen.add(w)
            new_word_curve.append(len(seen))
        x = np.log(np.arange(1, len(words) + 1))
        y = np.array(new_word_curve, dtype=float)
        # Linear regression of new_words ~ log(position)
        slope, _, _, _, _ = stats.linregress(x, y)
        features["vocab_intro_rate"] = slope
    else:
        features["vocab_intro_rate"] = 0.0

    # ── Text Predictability ────────────────────────────────────────────
    # Compression ratio (gzip)
    text_bytes = text.encode("utf-8")
    if len(text_bytes) > 0:
        compressed = gzip.compress(text_bytes)
        features["compression_ratio"] = len(compressed) / len(text_bytes)
    else:
        features["compression_ratio"] = 1.0

    # Repetition entropy: entropy of gap sizes between repeated words
    word_positions: dict[str, list[int]] = {}
    for i, w in enumerate(words):
        word_positions.setdefault(w, []).append(i)
    all_gaps = []
    for positions in word_positions.values():
        if len(positions) >= 2:
            gaps = [positions[j+1] - positions[j] for j in range(len(positions) - 1)]
            all_gaps.extend(gaps)
    if all_gaps:
        gap_counts = Counter(all_gaps)
        features["repetition_entropy"] = _entropy(list(gap_counts.values()))
    else:
        features["repetition_entropy"] = 0.0

    # Maximum repeated substring length / text length
    features["max_repeated_substr_ratio"] = _max_repeated_substring_ratio(words)

    # LZ complexity
    word_text = " ".join(words)
    features["lz_complexity"] = _lz_complexity(word_text)

    # Normalized LZ complexity (by text length)
    features["lz_complexity_norm"] = features["lz_complexity"] / len(word_text) if word_text else 0.0

    # ── Distribution Tests ─────────────────────────────────────────────
    # Word frequency distribution normality (Shapiro-Wilk on top-50 word frequencies)
    sorted_freqs = sorted(word_counts.values(), reverse=True)[:50]
    if len(sorted_freqs) >= 3:
        try:
            _, p_val = stats.shapiro(sorted_freqs)
            features["word_freq_shapiro_p"] = p_val
        except Exception:
            features["word_freq_shapiro_p"] = 0.0
    else:
        features["word_freq_shapiro_p"] = 0.0

    # Sentence length distribution kurtosis
    sent_word_lens = [len(s.split()) for s in sentences]
    if len(sent_word_lens) > 3:
        features["sent_len_kurtosis"] = float(stats.kurtosis(sent_word_lens))
    else:
        features["sent_len_kurtosis"] = 0.0

    # Word length distribution kurtosis
    word_lengths = [len(w) for w in words]
    if len(word_lengths) > 3:
        features["word_len_kurtosis"] = float(stats.kurtosis(word_lengths))
    else:
        features["word_len_kurtosis"] = 0.0

    return features


# ── main pipeline ──────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} essays loaded.")

    print("Extracting information theory features...")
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

    print(f"\n{'Feature':<30} {'Human Mean':>12} {'AI Mean':>12} {'Cohen d':>10} {'|d|':>8} {'KS stat':>10} {'KS p':>12}")
    print("-" * 96)
    for _, r in sep_df.iterrows():
        print(f"{r['feature']:<30} {r['human_mean']:>12.4f} {r['ai_mean']:>12.4f} {r['cohens_d']:>10.4f} {r['abs_d']:>8.4f} {r['ks_stat']:>10.4f} {r['ks_pvalue']:>12.2e}")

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
    ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(feature_cols, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Information Theory Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=100)
    plt.close(fig)

    print(f"\nPlots saved to {PLOTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
