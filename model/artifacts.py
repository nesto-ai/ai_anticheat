"""Bundle naming, save, load, and publish helpers for runtime artifacts."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch


ARTIFACT_VERSION = 2
RUNTIME_ARTIFACT_ROOT = Path(__file__).resolve().parent / "runtime_artifacts"
_LARGE_PAYLOAD_KEYS = {"state_dict", "scaler_mean", "scaler_scale", "feature_names", "flow_lm_state"}


@dataclass(frozen=True)
class BundlePaths:
    stem: str
    bundle_path: Path
    meta_path: Path


def sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "unknown"


def build_bundle_stem(profile: str, regime: str, seed: int) -> str:
    return f"model_{sanitize_name(profile)}_{sanitize_name(regime)}_seed{int(seed)}"


def build_bundle_paths(output_dir: str | Path, profile: str, regime: str, seed: int) -> BundlePaths:
    output_path = Path(output_dir).resolve()
    stem = build_bundle_stem(profile, regime, seed)
    return BundlePaths(
        stem=stem,
        bundle_path=output_path / f"{stem}.bundle.pt",
        meta_path=output_path / f"{stem}.meta.json",
    )


def infer_artifact_profile(
    feature_names: list[str],
    shortlist_path: str | Path | None = None,
    explicit: str | None = None,
) -> str:
    if explicit:
        return sanitize_name(explicit)
    if len(feature_names) == 26:
        return "fixed26"
    if shortlist_path is not None:
        return sanitize_name(Path(shortlist_path).stem)
    return f"features{len(feature_names)}"


def infer_artifact_regime(
    *,
    disable_holdout_regimes: bool,
    holdout_human_domains: list[str],
    holdout_ai_sources: list[str],
    valid_size: float,
    test_size: float,
    output_dir_name: str,
    explicit: str | None = None,
) -> str:
    if explicit:
        return sanitize_name(explicit)

    train_pct = int(round((1.0 - valid_size - test_size) * 100))
    valid_pct = int(round(valid_size * 100))
    test_pct = int(round(test_size * 100))
    human_domains = [item for item in holdout_human_domains if item]
    ai_sources = [item for item in holdout_ai_sources if item]

    if disable_holdout_regimes:
        if test_pct == 0:
            return f"all_trainvalid{train_pct}_{valid_pct}"
        return f"all_split{train_pct}_{valid_pct}_{test_pct}"

    if len(human_domains) == 1 and not ai_sources and test_pct == 0:
        return f"leaveout_{sanitize_name(human_domains[0])}_trainvalid{train_pct}_{valid_pct}"
    if len(ai_sources) == 1 and not human_domains and test_pct == 0:
        return f"leaveoutai_{sanitize_name(ai_sources[0])}_trainvalid{train_pct}_{valid_pct}"
    return sanitize_name(output_dir_name)


def build_meta_from_payload(payload: dict[str, object], bundle_path: str | Path) -> dict[str, object]:
    meta = {key: value for key, value in payload.items() if key not in _LARGE_PAYLOAD_KEYS}
    meta["feature_count"] = len(payload.get("feature_names", []))
    meta["artifact_path"] = str(Path(bundle_path).resolve())
    flow_lm_state = payload.get("flow_lm_state")
    meta["has_flow_lm_state"] = flow_lm_state is not None
    if flow_lm_state is not None:
        meta["flow_lm_vocab_size"] = len(flow_lm_state["vocab"])
        meta["flow_lm_total_unigrams"] = int(flow_lm_state["total_unigrams"])
    return meta


def save_bundle(
    *,
    output_dir: str | Path,
    payload: dict[str, object],
    profile: str,
    regime: str,
    seed: int,
) -> BundlePaths:
    paths = build_bundle_paths(output_dir, profile, regime, seed)
    paths.bundle_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, paths.bundle_path)
    meta = build_meta_from_payload(payload, paths.bundle_path)
    paths.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return paths


def load_bundle_payload(bundle_path: str | Path) -> dict[str, object]:
    return torch.load(Path(bundle_path).resolve(), map_location="cpu")


def _bundle_base_name(bundle_path: str | Path) -> str:
    name = Path(bundle_path).name
    if name.endswith(".bundle.pt"):
        return name[: -len(".bundle.pt")]
    return Path(bundle_path).stem


def publish_runtime_artifact(
    *,
    bundle_path: str | Path,
    meta_path: str | Path,
    shortlist_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    publish_dir: str | Path | None = None,
) -> Path:
    bundle_path = Path(bundle_path).resolve()
    meta_path = Path(meta_path).resolve()
    target_dir = Path(publish_dir).resolve() if publish_dir is not None else RUNTIME_ARTIFACT_ROOT / _bundle_base_name(bundle_path)
    target_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(bundle_path, target_dir / bundle_path.name)
    shutil.copy2(meta_path, target_dir / meta_path.name)

    if shortlist_path is not None:
        shortlist_path = Path(shortlist_path).resolve()
        if shortlist_path.exists():
            shutil.copy2(shortlist_path, target_dir / shortlist_path.name)

    if summary_path is not None:
        summary_path = Path(summary_path).resolve()
        if summary_path.exists():
            shutil.copy2(summary_path, target_dir / summary_path.name)

    return target_dir
