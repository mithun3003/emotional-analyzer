from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.features.audio_features import extract_split_audio_features
from src.features.text_features import extract_text_embeddings
from src.utils import get_logger, load_config, set_seed

logger = get_logger("extract_features")


def _build_split_keys_and_filenames(df: pd.DataFrame) -> List[Tuple[Tuple[int, int], str]]:
    items: List[Tuple[Tuple[int, int], str]] = []
    for idx, row in df.iterrows():
        dia_id = int(row.get("Dialogue_ID", 0))
        utt_id = int(row.get("Utterance_ID", idx))
        items.append(((dia_id, utt_id), f"dia{dia_id}_utt{utt_id}.mp4"))
    return items


def extract_and_cache_features(
    config_path: str = "configs/default.yaml",
    limit: int | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    config = load_config(config_path)
    set_seed(config["train"]["seed"])

    raw_dir = Path(config["data"]["raw_dir"])
    interim_dir = Path(config["data"]["interim_dir"])
    features_dir = Path(config["data"]["features_dir"])
    metrics_dir = Path(config["outputs"]["metrics_dir"])

    for d in [interim_dir, features_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    target_text_dim = int(config["model"]["text_dim"])
    audio_dim = int(config["model"]["audio_dim"])
    video_dim = int(config["model"]["video_dim"])
    max_text_len = int(config["data"].get("max_text_len", 50))
    sample_rate = int(config["data"].get("sample_rate", 16000))

    suffix = f"_limit{limit}" if limit else ""
    train_cache = features_dir / f"train_features{suffix}.pt"
    dev_cache = features_dir / f"dev_features{suffix}.pt"
    test_cache = features_dir / f"test_features{suffix}.pt"

    if (
        not force_recompute
        and train_cache.exists()
        and dev_cache.exists()
        and test_cache.exists()
    ):
        logger.info("Found cached features for train, dev, and test. Checking compatibility...")
        train_data = torch.load(train_cache, weights_only=False)
        dev_data = torch.load(dev_cache, weights_only=False)
        test_data = torch.load(test_cache, weights_only=False)
        sample_item = next(iter(train_data.values()))
        if (
            sample_item["text"].shape[0] == target_text_dim
            and sample_item["audio"].shape[0] == audio_dim
            and sample_item["video"].shape[0] == video_dim
        ):
            logger.info(f"Loaded: train={len(train_data)}, dev={len(dev_data)}, test={len(test_data)}")
            return {"train": train_data, "dev": dev_data, "test": test_data}
        logger.warning("Cached feature dimensions differ from config; recomputing features...")

    logger.info("Reading MELD CSV splits...")
    df_train = pd.read_csv(config["data"]["train_csv"]).reset_index(drop=True)
    df_dev = pd.read_csv(config["data"]["dev_csv"]).reset_index(drop=True)
    df_test = pd.read_csv(config["data"]["test_csv"]).reset_index(drop=True)

    for df in [df_train, df_dev, df_test]:
        df.columns = [c.strip() for c in df.columns]

    if limit is not None:
        logger.info(f"Applying limit={limit} utterances per split...")
        df_train = df_train.head(limit).copy()
        df_dev = df_dev.head(limit).copy()
        df_test = df_test.head(limit).copy()

    # 1. Text Features (BERT bert-base-uncased [CLS] 768-d, cached per split)
    text_splits: Dict[str, torch.Tensor] = {}
    for split_name, df_split in [("train", df_train), ("dev", df_dev), ("test", df_test)]:
        t_cache = interim_dir / f"text_{split_name}{suffix}.pt"
        if not force_recompute and t_cache.exists():
            t_tensor = torch.load(t_cache, weights_only=False)
            if t_tensor.shape == (len(df_split), target_text_dim):
                logger.info(f"Loaded cached BERT text features for '{split_name}': {t_tensor.shape}")
                text_splits[split_name] = t_tensor
                continue
        logger.info(f"Extracting BERT [CLS] text features for '{split_name}' ({len(df_split)} utterances)...")
        t_tensor = extract_text_embeddings(
            texts=df_split["Utterance"].fillna("").tolist(),
            target_dim=target_text_dim,
            seed=config["train"]["seed"],
            max_length=max_text_len,
            use_bert=True,
        )
        torch.save(t_tensor, t_cache)
        text_splits[split_name] = t_tensor

    # 2. Audio Features (16 kHz mono WAV -> 80-d MFCC + 88-d eGeMAPS = 168-d)
    raw_audio_maps: Dict[str, Dict[Tuple[int, int], Tuple[np.ndarray, bool]]] = {}
    for split_name, df_split in [("train", df_train), ("dev", df_dev), ("test", df_test)]:
        keys_names = _build_split_keys_and_filenames(df_split)
        mp4_dir = raw_dir / split_name
        wav_dir = interim_dir / "wav" / split_name
        a_cache = interim_dir / f"audio_{split_name}{suffix}.pt"
        raw_audio_maps[split_name] = extract_split_audio_features(
            keys_and_names=keys_names,
            mp4_dir=mp4_dir,
            wav_dir=wav_dir,
            cache_path=a_cache,
            sample_rate=sample_rate,
            audio_dim=audio_dim,
            force_recompute=force_recompute,
        )

    # Fit StandardScaler strictly on non-missing TRAIN audio features (no dev/test leakage)
    train_keys = _build_split_keys_and_filenames(df_train)
    train_valid_vecs = [
        raw_audio_maps["train"][k][0]
        for k, _ in train_keys
        if not raw_audio_maps["train"][k][1]
    ]
    scaler: StandardScaler | None = None
    if len(train_valid_vecs) > 1:
        scaler = StandardScaler()
        scaler.fit(np.stack(train_valid_vecs))
        logger.info(f"Fitted audio StandardScaler on {len(train_valid_vecs)} non-missing train utterances.")

    emotions = config["model"]["emotions"]
    emotion_to_idx = {emo.lower(): idx for idx, emo in enumerate(emotions)}

    def build_split_dict(
        split_name: str,
        df: pd.DataFrame,
        text_feats: torch.Tensor,
        audio_map: Dict[Tuple[int, int], Tuple[np.ndarray, bool]],
    ) -> Dict[Tuple[int, int], Dict[str, Any]]:
        split_dict: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for idx, row in df.iterrows():
            dia_id = int(row.get("Dialogue_ID", 0))
            utt_id = int(row.get("Utterance_ID", idx))
            key = (dia_id, utt_id)

            t_vec = text_feats[idx].clone()

            a_np, missing_audio = audio_map[key]
            if not missing_audio and scaler is not None:
                a_np = scaler.transform(a_np.reshape(1, -1)).reshape(-1).astype(np.float32)
            a_vec = torch.tensor(a_np, dtype=torch.float32)

            # Video skipped per configuration (use_video=false) -> zero placeholder + mask
            v_vec = torch.zeros(video_dim, dtype=torch.float32)
            missing_video = True

            emo_str = str(row.get("Emotion", "neutral")).strip().lower()
            emo_idx = emotion_to_idx.get(emo_str, 4)

            split_dict[key] = {
                "dialogue_id": dia_id,
                "utterance_id": utt_id,
                "text": t_vec,
                "audio": a_vec,
                "video": v_vec,
                "missing_audio": missing_audio,
                "missing_video": missing_video,
                "speaker": str(row.get("Speaker", "Unknown")),
                "emotion": emo_str,
                "emotion_idx": emo_idx,
                "utterance": str(row.get("Utterance", "")),
                "sentiment": str(row.get("Sentiment", "neutral")),
            }
        return split_dict

    train_data = build_split_dict("train", df_train, text_splits["train"], raw_audio_maps["train"])
    dev_data = build_split_dict("dev", df_dev, text_splits["dev"], raw_audio_maps["dev"])
    test_data = build_split_dict("test", df_test, text_splits["test"], raw_audio_maps["test"])

    logger.info(f"Saving cached features to {features_dir}...")
    torch.save(train_data, train_cache)
    torch.save(dev_data, dev_cache)
    torch.save(test_data, test_cache)

    report = {
        "modalities": config["model"].get("modalities", "T+A"),
        "text_encoder": "bert-base-uncased [CLS]",
        "audio_encoder": "40-d MFCC (mean+std) + 88-d eGeMAPS (StandardScaler on train)",
        "video_status": "skipped (missing_video=True)",
        "train": {
            "total_utterances": len(train_data),
            "missing_audio_count": sum(1 for v in train_data.values() if v["missing_audio"]),
            "missing_video_count": sum(1 for v in train_data.values() if v["missing_video"]),
            "text_dim": target_text_dim,
            "audio_dim": audio_dim,
            "video_dim": video_dim,
        },
        "dev": {
            "total_utterances": len(dev_data),
            "missing_audio_count": sum(1 for v in dev_data.values() if v["missing_audio"]),
            "missing_video_count": sum(1 for v in dev_data.values() if v["missing_video"]),
            "text_dim": target_text_dim,
            "audio_dim": audio_dim,
            "video_dim": video_dim,
        },
        "test": {
            "total_utterances": len(test_data),
            "missing_audio_count": sum(1 for v in test_data.values() if v["missing_audio"]),
            "missing_video_count": sum(1 for v in test_data.values() if v["missing_video"]),
            "text_dim": target_text_dim,
            "audio_dim": audio_dim,
            "video_dim": video_dim,
        },
    }

    if limit is None:
        report_path = metrics_dir / "feature_extraction_report.json"
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved feature extraction report to {report_path}")

    return {"train": train_data, "dev": dev_data, "test": test_data, "report": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and cache multimodal features")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    extract_and_cache_features(config_path=args.config, limit=args.limit, force_recompute=args.force)
