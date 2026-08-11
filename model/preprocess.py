"""Runtime text preprocessing for the fixed BNN bundle."""

from __future__ import annotations

import warnings

import pandas as pd

from stylometric_eda.eda import extract_features as extract_stylometric_features
from stylometric_eda.eda_discourse import extract_features as extract_discourse_features
from stylometric_eda.eda_flow_spikes import (
    InterpolatedTrigramLM,
    _sentence_reformulation_sequence,
    _similarity_to_surprisal,
    _split_sentences,
    _trajectory_features,
)
from stylometric_eda.eda_information_theory import extract_features as extract_information_features
from stylometric_eda.eda_linguistic_depth import extract_readability_features, nlp


def _extract_linguistic_readability(texts: list[str]) -> list[dict[str, float]]:
    docs = list(nlp.pipe(texts, batch_size=100, disable=["ner"]))
    return extract_readability_features(docs, texts)


def extract_flow_features_with_lm(
    texts: list[str],
    flow_lm: InterpolatedTrigramLM,
    spike_z: float,
) -> list[dict[str, float]]:
    records: list[dict[str, float]] = []
    for text in texts:
        sentences = _split_sentences(text)
        token_surprisals = flow_lm.score_text(text)
        sentence_surprisals = flow_lm.score_sentence_means(text)
        reformulation_similarity = _sentence_reformulation_sequence(sentences)
        reformulation_surprisals = _similarity_to_surprisal(reformulation_similarity)

        record: dict[str, float] = {}
        record.update(_trajectory_features(token_surprisals, "token_surprisal", spike_z))
        record.update(_trajectory_features(sentence_surprisals, "sentence_surprisal", spike_z))
        record.update(_trajectory_features(reformulation_surprisals, "reformulation_surprisal", spike_z))
        records.append(record)
    return records


def build_feature_table(
    extracted_df: pd.DataFrame,
    shortlist: pd.DataFrame,
    *,
    flow_lm: InterpolatedTrigramLM | None,
    spike_z: float,
) -> pd.DataFrame:
    texts = extracted_df["input"].fillna("").astype(str).tolist()
    family_frames: list[pd.DataFrame] = []

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"scipy\.stats\.shapiro: Input data has range zero\. The results may not be accurate\.",
            category=UserWarning,
            module=r"scipy\.stats\._axis_nan_policy",
        )
        for family, family_rows in shortlist.groupby("family", sort=False):
            feature_cols = family_rows["feature"].tolist()
            rename_map = {row.feature: row.qualified_feature for row in family_rows.itertuples(index=False)}

            if family == "stylometric":
                records = [extract_stylometric_features(text) for text in texts]
            elif family == "discourse":
                records = [extract_discourse_features(text) for text in texts]
            elif family == "information_theory":
                records = [extract_information_features(text) for text in texts]
            elif family == "linguistic_depth":
                records = _extract_linguistic_readability(texts)
            elif family == "flow_spikes":
                if flow_lm is None:
                    raise ValueError("flow_lm is required for flow_spikes feature extraction.")
                records = extract_flow_features_with_lm(texts, flow_lm, spike_z)
            else:
                raise ValueError(f"Unsupported family for runtime feature extraction: {family}")

            family_df = pd.DataFrame(records)
            missing = sorted(set(feature_cols) - set(family_df.columns))
            if missing:
                raise ValueError(f"Missing extracted features for family {family}: {missing}")
            family_frames.append(family_df[feature_cols].rename(columns=rename_map))

    feature_df = pd.concat(family_frames, axis=1)
    feature_df.insert(0, "id", extracted_df["id"].to_numpy())
    feature_df["source"] = extracted_df["source"].to_numpy()
    feature_df["label"] = extracted_df["label"].to_numpy()
    ordered_cols = ["id"] + shortlist["qualified_feature"].tolist() + ["source", "label"]
    return feature_df[ordered_cols]


def build_single_text_feature_table(
    text: str,
    shortlist: pd.DataFrame,
    *,
    flow_lm: InterpolatedTrigramLM | None,
    spike_z: float,
    text_id: str = "cli:0",
    source: str = "cli",
    label: int = 0,
) -> pd.DataFrame:
    extracted_df = pd.DataFrame(
        [{"id": text_id, "input": text, "label": int(label), "source": source}]
    )
    return build_feature_table(
        extracted_df=extracted_df,
        shortlist=shortlist,
        flow_lm=flow_lm,
        spike_z=spike_z,
    )
