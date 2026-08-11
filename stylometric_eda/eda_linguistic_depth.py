"""
Linguistic depth EDA using spaCy.
Extracts POS, dependency, readability, and named-entity features.

Usage: python stylometric_eda/eda_linguistic_depth.py
"""

import os
import re
from collections import Counter
from math import log2
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import spacy

# ── paths ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "data" / "ml_dataset_13200.csv"
FEATURES_PATH = ROOT / "features_linguistic.csv"
PLOTS_DIR = ROOT / "plots_linguistic"

# ── spacy setup ────────────────────────────────────────────────────────
nlp = spacy.load("en_core_web_sm")

MAJOR_POS = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP", "CONJ", "PUNCT", "NUM"]
CONJ_TAGS = {"CONJ", "CCONJ", "SCONJ"}
SIMPLE_ROOT_VERBS = {"be", "have", "do", "go", "get", "is", "are", "was", "were",
                     "am", "has", "had", "does", "did", "goes", "went", "gone",
                     "gets", "got", "gotten"}


# ── helpers ────────────────────────────────────────────────────────────

def _count_syllables(word: str) -> int:
    """Approximate syllable count via vowel-group heuristic."""
    word = word.lower().strip()
    if not word:
        return 0
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # silent-e heuristic
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def _tree_depth(token):
    """Depth of a token in the dependency tree (root=0)."""
    depth = 0
    current = token
    while current.head != current:
        depth += 1
        current = current.head
    return depth


# ── feature extraction ─────────────────────────────────────────────────

def extract_pos_features(docs, texts):
    """Extract POS tag distribution features using spacy with parser/ner disabled."""
    all_features = []
    for doc in docs:
        feats = {}
        tokens = [t for t in doc if not t.is_space]
        n_tokens = len(tokens) if tokens else 1

        # POS percentages
        pos_counts = Counter(t.pos_ for t in tokens)
        for pos in MAJOR_POS:
            if pos == "CONJ":
                # spaCy splits conjunctions across coordinating/subordinating tags.
                count = sum(pos_counts.get(tag, 0) for tag in CONJ_TAGS)
            else:
                count = pos_counts.get(pos, 0)
            feats[f"pct_{pos.lower()}"] = count / n_tokens

        # POS bigram entropy
        pos_tags = [t.pos_ for t in tokens]
        if len(pos_tags) >= 2:
            bigrams = list(zip(pos_tags, pos_tags[1:]))
            bigram_counts = Counter(bigrams)
            total = sum(bigram_counts.values())
            entropy = 0.0
            for c in bigram_counts.values():
                p = c / total
                if p > 0:
                    entropy -= p * log2(p)
            feats["pos_bigram_entropy"] = entropy
        else:
            feats["pos_bigram_entropy"] = 0.0

        # Ratios
        n_nouns = pos_counts.get("NOUN", 0)
        n_verbs = pos_counts.get("VERB", 0)
        n_adj = pos_counts.get("ADJ", 0)
        n_adv = pos_counts.get("ADV", 0)
        feats["adj_noun_ratio"] = n_adj / n_nouns if n_nouns > 0 else 0.0
        feats["adv_verb_ratio"] = n_adv / n_verbs if n_verbs > 0 else 0.0

        all_features.append(feats)
    return all_features


def extract_dep_features(docs, texts):
    """Extract dependency parse features with ner disabled."""
    all_features = []
    for doc in docs:
        feats = {}
        sents = list(doc.sents)
        n_sents = len(sents) if sents else 1

        # Tree depth per sentence
        sent_depths = []
        for sent in sents:
            depths = [_tree_depth(t) for t in sent if not t.is_space]
            if depths:
                sent_depths.append(max(depths))
        feats["mean_tree_depth"] = np.mean(sent_depths) if sent_depths else 0.0
        feats["max_tree_depth"] = max(sent_depths) if sent_depths else 0.0

        # Arc distance
        arc_dists = []
        for t in doc:
            if not t.is_space and t.head != t:
                arc_dists.append(abs(t.i - t.head.i))
        feats["mean_arc_distance"] = np.mean(arc_dists) if arc_dists else 0.0

        # % simple root verbs
        root_count = 0
        simple_root_count = 0
        for t in doc:
            if t.dep_ == "ROOT" and t.pos_ == "VERB":
                root_count += 1
                if t.lemma_.lower() in SIMPLE_ROOT_VERBS or t.text.lower() in SIMPLE_ROOT_VERBS:
                    simple_root_count += 1
        feats["pct_simple_root_verbs"] = simple_root_count / root_count if root_count > 0 else 0.0

        all_features.append(feats)
    return all_features


def extract_readability_features(docs, texts):
    """Extract readability features. Uses raw text + spacy tokenization."""
    all_features = []
    for doc, text in zip(docs, texts):
        feats = {}
        sents = list(doc.sents)
        n_sents = len(sents) if sents else 1

        words = [t for t in doc if not t.is_space and not t.is_punct]
        n_words = len(words) if words else 1
        word_texts = [t.text for t in words]

        # Syllables
        syllable_counts = [_count_syllables(w) for w in word_texts]
        total_syllables = sum(syllable_counts) if syllable_counts else 1
        avg_syl = total_syllables / n_words

        feats["avg_syllables_per_word"] = avg_syl

        # Flesch-Kincaid Grade Level
        feats["flesch_kincaid_grade"] = (
            0.39 * (n_words / n_sents) + 11.8 * (total_syllables / n_words) - 15.59
        )

        # Coleman-Liau Index
        n_chars = sum(len(w) for w in word_texts)
        L = (n_chars / n_words) * 100  # avg letters per 100 words
        S = (n_sents / n_words) * 100   # avg sentences per 100 words
        feats["coleman_liau_index"] = 0.0588 * L - 0.296 * S - 15.8

        # Automated Readability Index
        total_chars = sum(len(w) for w in word_texts)
        feats["ari"] = (
            4.71 * (total_chars / n_words) + 0.5 * (n_words / n_sents) - 21.43
        )

        all_features.append(feats)
    return all_features


def extract_ner_features(docs, texts):
    """Extract named entity features with parser disabled."""
    all_features = []
    for doc in docs:
        feats = {}
        sents = list(doc.sents)
        n_sents = len(sents) if sents else 1

        ents = list(doc.ents)
        feats["entity_count"] = len(ents)

        ent_types = Counter(e.label_ for e in ents)
        feats["entity_person"] = ent_types.get("PERSON", 0)
        feats["entity_gpe"] = ent_types.get("GPE", 0)
        feats["entity_org"] = ent_types.get("ORG", 0)

        feats["entity_density"] = len(ents) / n_sents

        all_features.append(feats)
    return all_features


# ── main pipeline ──────────────────────────────────────────────────────

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} essays loaded.")

    texts = [str(row) if pd.notna(row) else "" for row in df["input"]]

    # ── Pass 1: POS features (disable parser + ner) ───────────────────
    print("Pass 1/4: POS features...")
    pos_docs = list(nlp.pipe(texts, batch_size=100, disable=["parser", "ner"]))
    pos_features = extract_pos_features(pos_docs, texts)
    del pos_docs
    print("  done.")

    # ── Pass 2: Dependency features (disable ner) ─────────────────────
    print("Pass 2/4: Dependency features...")
    dep_docs = list(nlp.pipe(texts, batch_size=100, disable=["ner"]))
    dep_features = extract_dep_features(dep_docs, texts)
    # Reuse dep_docs for readability (it has sentence boundaries)
    print("  done.")

    # ── Pass 3: Readability features (reuse dep docs) ─────────────────
    print("Pass 3/4: Readability features...")
    read_features = extract_readability_features(dep_docs, texts)
    del dep_docs
    print("  done.")

    # ── Pass 4: NER features (disable parser) ─────────────────────────
    print("Pass 4/4: NER features...")
    ner_docs = list(nlp.pipe(texts, batch_size=100, disable=["tagger", "lemmatizer"]))
    ner_features = extract_ner_features(ner_docs, texts)
    del ner_docs
    print("  done.")

    # ── Combine features ──────────────────────────────────────────────
    print("Combining features...")
    records = []
    for i in range(len(df)):
        feat = {"id": df.iloc[i]["id"]}
        feat.update(pos_features[i])
        feat.update(dep_features[i])
        feat.update(read_features[i])
        feat.update(ner_features[i])
        feat["source"] = df.iloc[i]["source"]
        feat["label"] = df.iloc[i]["label"]
        records.append(feat)

    feat_df = pd.DataFrame(records)
    feature_cols = [c for c in feat_df.columns if c not in ("id", "label", "source")]
    feat_df = feat_df[["id"] + feature_cols + ["source", "label"]]
    feat_df.to_csv(FEATURES_PATH, index=False)
    print(f"Features saved to {FEATURES_PATH}")

    # ── separability table ────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("FEATURE SEPARABILITY: Human (label=0) vs AI (label=1)")
    print("=" * 80)

    human = feat_df[feat_df["label"] == 0]
    ai = feat_df[feat_df["label"] == 1]

    sep_rows = []
    for col in feature_cols:
        h = human[col].dropna()
        a = ai[col].dropna()
        pooled_std = np.sqrt(
            ((len(h) - 1) * h.std()**2 + (len(a) - 1) * a.std()**2)
            / (len(h) + len(a) - 2)
        )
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

    print(f"\n{'Feature':<28} {'Human Mean':>12} {'AI Mean':>12} {'Cohen d':>10} {'|d|':>8} {'KS stat':>10} {'KS p':>12}")
    print("-" * 94)
    for _, r in sep_df.iterrows():
        print(
            f"{r['feature']:<28} {r['human_mean']:>12.4f} {r['ai_mean']:>12.4f} "
            f"{r['cohens_d']:>10.4f} {r['abs_d']:>8.4f} {r['ks_stat']:>10.4f} {r['ks_pvalue']:>12.2e}"
        )

    # ── plots ─────────────────────────────────────────────────────────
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

        parts = ax.violinplot(
            [data_human, data_ai], positions=[0, 1],
            showmeans=True, showmedians=True
        )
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

        # Right: by source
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
            parts2 = ax2.violinplot(
                source_data, positions=range(len(source_data)),
                showmeans=True, showmedians=True
            )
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

    print(f"\nPlots saved to {PLOTS_DIR}/")
    print("Done!")


if __name__ == "__main__":
    main()
