"""
Flow & spike EDA for AI vs Human essay detection.

This script explores three trajectory signals:
1. token-level surprisal from a lightweight human-trained trigram language model
2. sentence-level surprisal by scoring each sentence independently
3. reformulation surprisal from similarity to prior sentences (a paraphrase proxy)

The similarity-based signal is converted to surprisal so all three levels share
the same predictability/spike scale.

Usage:
    conda run -n dev python stylometric_eda/eda_flow_spikes.py
    conda run -n dev python stylometric_eda/eda_flow_spikes.py --limit 50 --train-limit 500
"""

from __future__ import annotations

import argparse
import math
import re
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
FEATURES_PATH = ROOT / "features_flow_spikes.csv"
SEPARABILITY_PATH = ROOT / "features_flow_spikes_separability.csv"
PLOTS_DIR = ROOT / "plots_flow_spikes"

# ── tokenization ───────────────────────────────────────────────────────
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+")
BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = [s.strip() for s in sentences if s and s.strip()]
    return cleaned or [text]


def _tokenize_words(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN_RE.findall(text):
        tokens.append("<num>" if raw.isdigit() else raw.lower())
    return tokens


# ── numerical helpers ──────────────────────────────────────────────────
def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if values.size > 1 else 0.0


def _safe_slope(values: np.ndarray) -> float:
    if values.size < 2 or np.allclose(values, values[0]):
        return 0.0
    x = np.linspace(0.0, 1.0, values.size)
    slope, _, _, _, _ = stats.linregress(x, values)
    return float(slope) if np.isfinite(slope) else 0.0


def _direction_change_rate(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    signs = np.sign(values)
    signs = signs[signs != 0]
    if signs.size < 2:
        return 0.0
    changes = np.sum(signs[1:] * signs[:-1] < 0)
    return float(changes / (signs.size - 1))


def _early_late_delta(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    window = max(1, values.size // 4)
    return float(values[-window:].mean() - values[:window].mean())


def _robust_spike_metrics(values: np.ndarray, z_threshold: float) -> tuple[float, float, float]:
    if values.size == 0:
        return 0.0, 0.0, 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        scale = _safe_std(values)
    if scale <= 1e-12:
        scale = 1.0
    robust_z = (values - median) / scale
    spike_mask = robust_z >= z_threshold
    spike_rate = float(spike_mask.mean())
    spike_max = float(np.max(robust_z))
    spike_area = float(np.clip(robust_z - z_threshold, 0.0, None).mean())
    return spike_rate, spike_max, spike_area


def _resample_sequence(values: list[float], bins: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.zeros(bins, dtype=float)
    if arr.size == 1:
        return np.full(bins, float(arr[0]), dtype=float)
    x_old = np.linspace(0.0, 1.0, arr.size)
    x_new = np.linspace(0.0, 1.0, bins)
    return np.interp(x_new, x_old, arr)


def _similarity_to_surprisal(values: list[float]) -> list[float]:
    if not values:
        return []
    arr = np.clip(np.asarray(values, dtype=float), 0.0, 1.0 - 1e-12)
    surprisal = -np.log2(np.clip(1.0 - arr, 1e-12, 1.0))
    return surprisal.tolist()


def _trajectory_features(values: list[float], prefix: str, spike_z: float) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    group = prefix.split("_", 1)[0]
    features: dict[str, float] = {
        f"{prefix}_mean": 0.0,
        f"{prefix}_std": 0.0,
        f"{prefix}_cv": 0.0,
        f"{prefix}_slope": 0.0,
        f"{prefix}_diff_abs_mean": 0.0,
        f"{prefix}_diff_abs_max": 0.0,
        f"{prefix}_direction_change_rate": 0.0,
        f"{prefix}_spike_rate": 0.0,
        f"{prefix}_spike_max": 0.0,
        f"{prefix}_spike_area": 0.0,
        f"{prefix}_early_late_delta": 0.0,
        f"{group}_perplexity": 0.0,
    }
    if arr.size == 0:
        return features

    mean = float(arr.mean())
    std = _safe_std(arr)
    diffs = np.diff(arr)
    abs_diffs = np.abs(diffs)
    spike_rate, spike_max, spike_area = _robust_spike_metrics(arr, spike_z)

    features[f"{prefix}_mean"] = mean
    features[f"{prefix}_std"] = std
    features[f"{prefix}_cv"] = std / mean if mean > 0 else 0.0
    features[f"{prefix}_slope"] = _safe_slope(arr)
    features[f"{prefix}_diff_abs_mean"] = float(abs_diffs.mean()) if abs_diffs.size else 0.0
    features[f"{prefix}_diff_abs_max"] = float(abs_diffs.max()) if abs_diffs.size else 0.0
    features[f"{prefix}_direction_change_rate"] = _direction_change_rate(diffs)
    features[f"{prefix}_spike_rate"] = spike_rate
    features[f"{prefix}_spike_max"] = spike_max
    features[f"{prefix}_spike_area"] = spike_area
    features[f"{prefix}_early_late_delta"] = _early_late_delta(arr)
    features[f"{group}_perplexity"] = float(2 ** mean)
    return features


def _cohen_d(human: pd.Series, ai: pd.Series) -> float:
    if len(human) < 2 or len(ai) < 2:
        return 0.0
    pooled_var = (
        (len(human) - 1) * float(human.std(ddof=1)) ** 2
        + (len(ai) - 1) * float(ai.std(ddof=1)) ** 2
    ) / (len(human) + len(ai) - 2)
    if pooled_var <= 0:
        return 0.0
    return float((ai.mean() - human.mean()) / math.sqrt(pooled_var))


def _ks_safe(human: pd.Series, ai: pd.Series) -> tuple[float, float]:
    if len(human) == 0 or len(ai) == 0:
        return 0.0, 1.0
    stat, p_value = stats.ks_2samp(human, ai)
    return float(stat), float(p_value)


# ── language model ─────────────────────────────────────────────────────
class InterpolatedTrigramLM:
    def __init__(
        self,
        alpha: float = 0.5,
        lambda_tri: float = 0.55,
        lambda_bi: float = 0.30,
        lambda_uni: float = 0.15,
    ) -> None:
        self.alpha = alpha
        self.lambda_tri = lambda_tri
        self.lambda_bi = lambda_bi
        self.lambda_uni = lambda_uni
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.bigram_context_counts: Counter[str] = Counter()
        self.trigram_counts: Counter[tuple[str, str, str]] = Counter()
        self.trigram_context_counts: Counter[tuple[str, str]] = Counter()
        self.vocab: set[str] = {UNK, EOS}
        self.total_unigrams = 0

    def fit(self, texts: list[str]) -> "InterpolatedTrigramLM":
        for text in texts:
            for sentence in _split_sentences(text):
                tokens = _tokenize_words(sentence)
                if not tokens:
                    continue
                for token in tokens:
                    self.vocab.add(token)
                seq = [BOS, BOS] + tokens + [EOS]
                for idx in range(2, len(seq)):
                    prev2, prev1, token = seq[idx - 2], seq[idx - 1], seq[idx]
                    self.unigram_counts[token] += 1
                    self.total_unigrams += 1
                    self.bigram_counts[(prev1, token)] += 1
                    self.bigram_context_counts[prev1] += 1
                    self.trigram_counts[(prev2, prev1, token)] += 1
                    self.trigram_context_counts[(prev2, prev1)] += 1
        return self

    def to_state_dict(self) -> dict[str, object]:
        return {
            "alpha": float(self.alpha),
            "lambda_tri": float(self.lambda_tri),
            "lambda_bi": float(self.lambda_bi),
            "lambda_uni": float(self.lambda_uni),
            "unigram_counts": dict(self.unigram_counts),
            "bigram_counts": [[prev, token, int(count)] for (prev, token), count in self.bigram_counts.items()],
            "bigram_context_counts": dict(self.bigram_context_counts),
            "trigram_counts": [
                [prev2, prev1, token, int(count)]
                for (prev2, prev1, token), count in self.trigram_counts.items()
            ],
            "trigram_context_counts": [
                [prev2, prev1, int(count)]
                for (prev2, prev1), count in self.trigram_context_counts.items()
            ],
            "vocab": sorted(self.vocab),
            "total_unigrams": int(self.total_unigrams),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "InterpolatedTrigramLM":
        lm = cls(
            alpha=float(state["alpha"]),
            lambda_tri=float(state["lambda_tri"]),
            lambda_bi=float(state["lambda_bi"]),
            lambda_uni=float(state["lambda_uni"]),
        )
        lm.unigram_counts = Counter({str(token): int(count) for token, count in dict(state["unigram_counts"]).items()})
        lm.bigram_counts = Counter(
            {(str(prev), str(token)): int(count) for prev, token, count in list(state["bigram_counts"])}
        )
        lm.bigram_context_counts = Counter(
            {str(prev): int(count) for prev, count in dict(state["bigram_context_counts"]).items()}
        )
        lm.trigram_counts = Counter(
            {
                (str(prev2), str(prev1), str(token)): int(count)
                for prev2, prev1, token, count in list(state["trigram_counts"])
            }
        )
        lm.trigram_context_counts = Counter(
            {(str(prev2), str(prev1)): int(count) for prev2, prev1, count in list(state["trigram_context_counts"])}
        )
        lm.vocab = {str(token) for token in list(state["vocab"])}
        lm.total_unigrams = int(state["total_unigrams"])
        return lm

    def _normalize_token(self, token: str) -> str:
        if token in self.vocab:
            return token
        return UNK

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _p_unigram(self, token: str) -> float:
        token = self._normalize_token(token)
        count = self.unigram_counts.get(token, 0)
        denom = self.total_unigrams + self.alpha * self.vocab_size
        return (count + self.alpha) / denom if denom > 0 else 1.0 / self.vocab_size

    def _p_bigram(self, prev: str, token: str) -> float:
        token = self._normalize_token(token)
        prev = prev if prev in {BOS, EOS} else self._normalize_token(prev)
        count = self.bigram_counts.get((prev, token), 0)
        denom = self.bigram_context_counts.get(prev, 0) + self.alpha * self.vocab_size
        return (count + self.alpha) / denom if denom > 0 else 1.0 / self.vocab_size

    def _p_trigram(self, prev2: str, prev1: str, token: str) -> float:
        token = self._normalize_token(token)
        prev1 = prev1 if prev1 in {BOS, EOS} else self._normalize_token(prev1)
        prev2 = prev2 if prev2 in {BOS, EOS} else self._normalize_token(prev2)
        count = self.trigram_counts.get((prev2, prev1, token), 0)
        denom = self.trigram_context_counts.get((prev2, prev1), 0) + self.alpha * self.vocab_size
        return (count + self.alpha) / denom if denom > 0 else 1.0 / self.vocab_size

    def score_tokens(self, tokens: list[str]) -> list[float]:
        if not tokens:
            return []
        seq = [BOS, BOS] + [self._normalize_token(token) for token in tokens] + [EOS]
        surprisals: list[float] = []
        for idx in range(2, len(seq)):
            prev2, prev1, token = seq[idx - 2], seq[idx - 1], seq[idx]
            p_tri = self._p_trigram(prev2, prev1, token)
            p_bi = self._p_bigram(prev1, token)
            p_uni = self._p_unigram(token)
            prob = self.lambda_tri * p_tri + self.lambda_bi * p_bi + self.lambda_uni * p_uni
            surprisals.append(-math.log2(max(prob, 1e-12)))
        return surprisals

    def score_text(self, text: str) -> list[float]:
        surprisals: list[float] = []
        for sentence in _split_sentences(text):
            surprisals.extend(self.score_tokens(_tokenize_words(sentence)))
        return surprisals

    def score_sentence_means(self, text: str) -> list[float]:
        sentence_means: list[float] = []
        for sentence in _split_sentences(text):
            token_surprisals = self.score_tokens(_tokenize_words(sentence))
            sentence_means.append(float(np.mean(token_surprisals)) if token_surprisals else 0.0)
        return sentence_means


# ── reformulation proxy ─────────────────────────────────────────────────
def _sentence_reformulation_sequence(sentences: list[str]) -> list[float]:
    if not sentences:
        return []
    if len(sentences) == 1:
        return [0.0]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b",
    )
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return [0.0 for _ in sentences]

    similarity_matrix = cosine_similarity(matrix)
    sequence = [0.0]
    for idx in range(1, len(sentences)):
        prior_max = float(np.max(similarity_matrix[idx, :idx])) if idx > 0 else 0.0
        sequence.append(float(np.clip(prior_max, 0.0, 1.0)))
    return sequence


def _plot_mean_trajectories(
    trajectory_store: dict[str, dict[int, list[np.ndarray]]],
    bins: int,
    out_path: Path,
) -> None:
    groups = [
        ("token_surprisal", "Token surprisal"),
        ("sentence_surprisal", "Sentence surprisal"),
        ("reformulation_surprisal", "Reformulation surprisal"),
    ]
    label_names = {0: "Human", 1: "AI"}
    label_colors = {0: "#4C72B0", 1: "#DD8452"}
    x = np.linspace(0.0, 1.0, bins)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True)
    for ax, (group, title) in zip(axes, groups):
        for label in (0, 1):
            curves = trajectory_store[group][label]
            if not curves:
                continue
            stack = np.vstack(curves)
            mean_curve = stack.mean(axis=0)
            std_curve = stack.std(axis=0)
            ax.plot(x, mean_curve, color=label_colors[label], lw=2, label=label_names[label])
            ax.fill_between(
                x,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=label_colors[label],
                alpha=0.18,
            )
        ax.set_title(title)
        ax.set_xlabel("Normalized position")
        ax.set_ylabel("Surprisal (bits)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)

    fig.suptitle("Human vs AI trajectory flow/spike signals", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flow/spike EDA for AI vs Human essays.")
    parser.add_argument("--limit", type=int, default=None, help="Limit evaluation rows for a smoke run.")
    parser.add_argument(
        "--sample-per-label",
        type=int,
        default=None,
        help="Balanced evaluation sample size per label (0=human, 1=AI).",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Limit the number of human essays used to train the n-gram LM.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed used for balanced sampling.")
    parser.add_argument("--bins", type=int, default=30, help="Number of bins used when resampling trajectories.")
    parser.add_argument("--spike-z", type=float, default=1.5, help="Robust z-score threshold for spike detection.")
    parser.add_argument("--output-csv", default=str(FEATURES_PATH), help="Where to write the feature table.")
    parser.add_argument(
        "--separability-csv",
        default=str(SEPARABILITY_PATH),
        help="Where to write the feature separability table.",
    )
    parser.add_argument("--plots-dir", default=str(PLOTS_DIR), help="Where to write plots.")
    args = parser.parse_args()

    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    required_columns = {"id", "input", "label", "source"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    print(f"  {len(df)} essays loaded.")

    if args.sample_per_label is not None:
        human_df = df[df["label"] == 0]
        ai_df = df[df["label"] == 1]
        n_sample = args.sample_per_label
        if len(human_df) < n_sample or len(ai_df) < n_sample:
            raise ValueError(
                f"Not enough rows for balanced sampling: human={len(human_df)}, ai={len(ai_df)}, "
                f"requested={n_sample}"
            )
        human_eval = human_df.sample(n=n_sample, random_state=args.seed)
        ai_eval = ai_df.sample(n=n_sample, random_state=args.seed)
        eval_df = (
            pd.concat([human_eval, ai_eval], axis=0)
            .sample(frac=1, random_state=args.seed)
            .reset_index(drop=True)
        )
    else:
        eval_df = df.head(args.limit).copy() if args.limit is not None else df.copy()

    train_df = df[df["label"] == 0].copy()
    if args.sample_per_label is not None:
        train_df = train_df.drop(index=human_eval.index, errors="ignore")
    if args.train_limit is not None:
        train_df = train_df.sample(
            n=min(args.train_limit, len(train_df)),
            random_state=args.seed,
        ).copy()
    if train_df.empty:
        train_df = df.copy()

    print(
        f"Training lightweight LM on {len(train_df)} human essays "
        f"and scoring {len(eval_df)} essays..."
    )
    lm = InterpolatedTrigramLM().fit(train_df["input"].fillna("").astype(str).tolist())

    print("Extracting flow/spike features...")
    rows: list[dict[str, float | int | str]] = []
    trajectory_store: dict[str, dict[int, list[np.ndarray]]] = {
        "token_surprisal": {0: [], 1: []},
        "sentence_surprisal": {0: [], 1: []},
        "reformulation_surprisal": {0: [], 1: []},
    }

    for idx, row in eval_df.iterrows():
        text = str(row["input"]) if pd.notna(row["input"]) else ""
        label = int(row["label"])

        sentences = _split_sentences(text)
        token_surprisals = lm.score_text(text)
        sentence_surprisals = lm.score_sentence_means(text)
        reformulation_similarity = _sentence_reformulation_sequence(sentences)
        reformulation_surprisals = _similarity_to_surprisal(reformulation_similarity)

        record: dict[str, float | int | str] = {
            "id": row["id"],
            "label": label,
            "source": row["source"],
            "token_count": len(token_surprisals),
            "sentence_count": len(sentence_surprisals),
            "reformulation_count": len(reformulation_surprisals),
            "reformulation_similarity_mean": float(np.mean(reformulation_similarity))
            if reformulation_similarity
            else 0.0,
            "reformulation_similarity_std": _safe_std(np.asarray(reformulation_similarity, dtype=float))
            if reformulation_similarity
            else 0.0,
        }
        record.update(_trajectory_features(token_surprisals, "token_surprisal", args.spike_z))
        record.update(_trajectory_features(sentence_surprisals, "sentence_surprisal", args.spike_z))
        record.update(_trajectory_features(reformulation_surprisals, "reformulation_surprisal", args.spike_z))
        rows.append(record)

        if token_surprisals:
            trajectory_store["token_surprisal"][label].append(_resample_sequence(token_surprisals, args.bins))
        if sentence_surprisals:
            trajectory_store["sentence_surprisal"][label].append(_resample_sequence(sentence_surprisals, args.bins))
        if reformulation_surprisals:
            trajectory_store["reformulation_surprisal"][label].append(
                _resample_sequence(reformulation_surprisals, args.bins)
            )

        if (len(rows) % 1000) == 0:
            print(f"  processed {len(rows)}/{len(eval_df)}")

    feat_df = pd.DataFrame(rows)
    feature_cols = [c for c in feat_df.columns if c not in {"id", "label", "source"}]
    feat_df = feat_df[["id"] + feature_cols + ["source", "label"]]
    feat_df.to_csv(args.output_csv, index=False)
    print(f"Features saved to {args.output_csv}")

    print("\n" + "=" * 88)
    print("FEATURE SEPARABILITY: Human (label=0) vs AI (label=1)")
    print("=" * 88)

    human = feat_df[feat_df["label"] == 0]
    ai = feat_df[feat_df["label"] == 1]

    sep_rows = []
    for col in feature_cols:
        h = human[col].dropna()
        a = ai[col].dropna()
        d = _cohen_d(h, a)
        ks_stat, ks_p = _ks_safe(h, a)
        sep_rows.append(
            {
                "feature": col,
                "human_mean": float(h.mean()) if len(h) else 0.0,
                "ai_mean": float(a.mean()) if len(a) else 0.0,
                "cohens_d": d,
                "abs_d": abs(d),
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
            }
        )

    sep_df = pd.DataFrame(sep_rows).sort_values("abs_d", ascending=False)
    sep_df.to_csv(args.separability_csv, index=False)
    print(f"Separability table saved to {args.separability_csv}")

    print(
        f"\n{'Feature':<36} {'Human Mean':>12} {'AI Mean':>12} "
        f"{'Cohen d':>10} {'|d|':>8} {'KS stat':>10} {'KS p':>12}"
    )
    print("-" * 116)
    for _, r in sep_df.head(15).iterrows():
        print(
            f"{r['feature']:<36} {r['human_mean']:>12.4f} {r['ai_mean']:>12.4f} "
            f"{r['cohens_d']:>10.4f} {r['abs_d']:>8.4f} {r['ks_stat']:>10.4f} {r['ks_pvalue']:>12.2e}"
        )

    print("\nGenerating trajectory plots...")
    _plot_mean_trajectories(
        trajectory_store=trajectory_store,
        bins=args.bins,
        out_path=plots_dir / "mean_trajectories.png",
    )

    print(f"Plots saved to {plots_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()
