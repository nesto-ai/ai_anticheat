"""Runtime bundle loading and text prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from model.artifacts import load_bundle_payload
from model.network import BayesianMLP, make_loader, predict_mc
from model.preprocess import build_single_text_feature_table
from model.shortlist import load_shortlist
from stylometric_eda.eda_flow_spikes import InterpolatedTrigramLM


@dataclass
class LoadedModel:
    bundle_path: Path
    payload: dict[str, object]
    feature_names: list[str]
    shortlist: pd.DataFrame
    flow_lm: InterpolatedTrigramLM | None
    model: BayesianMLP
    batch_size: int
    mc_samples_eval: int
    spike_z: float


def _resolve_shortlist_path(payload: dict[str, object], bundle_path: Path) -> Path:
    candidates = []
    local_shortlist = payload.get("local_shortlist_path")
    if local_shortlist:
        candidates.append(Path(str(local_shortlist)))
    shortlist_path = payload.get("shortlist_path")
    if shortlist_path:
        candidates.append(Path(str(shortlist_path)))
    candidates.append(bundle_path.with_suffix("").with_suffix("").with_name("shortlist.csv"))
    candidates.append(bundle_path.with_name("shortlist.csv"))

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(f"Could not resolve shortlist path for bundle: {bundle_path}")


def _load_flow_train_texts(payload: dict[str, object]) -> list[str]:
    raw_dataset_path = Path(str(payload["inference_raw_dataset_path"])).resolve()
    if not raw_dataset_path.exists():
        raise FileNotFoundError(f"Inference raw dataset not found: {raw_dataset_path}")
    label_value = int(payload.get("inference_flow_lm_label", 0))
    raw_df = pd.read_csv(raw_dataset_path, usecols=["label", "input"], low_memory=False)
    return raw_df.loc[raw_df["label"] == label_value, "input"].fillna("").astype(str).tolist()


def _load_flow_lm(payload: dict[str, object]) -> InterpolatedTrigramLM | None:
    flow_lm_state = payload.get("flow_lm_state")
    if flow_lm_state is not None:
        return InterpolatedTrigramLM.from_state_dict(flow_lm_state)

    if any(str(name).startswith("flow_spikes.") for name in payload["feature_names"]):
        return InterpolatedTrigramLM().fit(_load_flow_train_texts(payload))
    return None


def _scale_features(feature_df: pd.DataFrame, loaded_model: LoadedModel) -> np.ndarray:
    feature_names = loaded_model.feature_names
    X = feature_df[feature_names].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)

    mean = np.asarray(loaded_model.payload["scaler_mean"], dtype=np.float32)
    scale = np.asarray(loaded_model.payload["scaler_scale"], dtype=np.float32)
    if len(mean) != len(feature_names) or len(scale) != len(feature_names):
        raise ValueError("Bundle scaler statistics do not match feature count.")

    safe_scale = np.where(scale == 0, 1.0, scale)
    return (X - mean) / safe_scale


def load_bundle(path: str | Path) -> LoadedModel:
    bundle_path = Path(path).resolve()
    if not bundle_path.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    payload = load_bundle_payload(bundle_path)
    feature_names = list(payload["feature_names"])
    shortlist = load_shortlist(_resolve_shortlist_path(payload, bundle_path))
    shortlist = shortlist.set_index("qualified_feature").loc[feature_names].reset_index()
    flow_lm = _load_flow_lm(payload)

    model = BayesianMLP(
        input_dim=len(feature_names),
        hidden_dims=tuple(int(x) for x in payload["hidden_dims"]),
        prior_sigma=float(payload["prior_sigma"]),
        dropout=float(payload["dropout"]),
    ).to("cpu")
    model.load_state_dict(payload["state_dict"])

    return LoadedModel(
        bundle_path=bundle_path,
        payload=payload,
        feature_names=feature_names,
        shortlist=shortlist,
        flow_lm=flow_lm,
        model=model,
        batch_size=int(payload.get("batch_size", 256)),
        mc_samples_eval=int(payload.get("mc_samples_eval", 30)),
        spike_z=float(payload.get("flow_spike_z", 1.5)),
    )


def predict_text(
    text: str,
    loaded_model: LoadedModel,
    *,
    mc_samples: int | None = None,
) -> dict[str, float]:
    feature_df = build_single_text_feature_table(
        text=text,
        shortlist=loaded_model.shortlist,
        flow_lm=loaded_model.flow_lm,
        spike_z=loaded_model.spike_z,
    )
    X_scaled = _scale_features(feature_df, loaded_model)
    dummy_y = np.zeros(len(feature_df), dtype=np.float32)
    loader = make_loader(X_scaled, dummy_y, loaded_model.batch_size)
    prob_ai, _, _ = predict_mc(
        loaded_model.model,
        loader,
        device="cpu",
        mc_samples=int(mc_samples or loaded_model.mc_samples_eval),
    )

    ai_percent = float(prob_ai[0]) * 100.0
    return {
        "human_percent": 100.0 - ai_percent,
        "ai_percent": ai_percent,
    }
