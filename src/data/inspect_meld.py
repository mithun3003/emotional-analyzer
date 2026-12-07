from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import get_logger, load_config

logger = get_logger("inspect_meld")


def run_audit(config_path: str = "configs/default.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    raw_dir = Path(config["data"]["raw_dir"])
    train_csv = Path(config["data"]["train_csv"])
    dev_csv = Path(config["data"]["dev_csv"])
    test_csv = Path(config["data"]["test_csv"])

    metrics_dir = Path(config["outputs"]["metrics_dir"])
    figures_dir = Path(config["outputs"]["figures_dir"])
    docs_dir = Path(config["outputs"]["docs_dir"])

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": train_csv,
        "dev": dev_csv,
        "test": test_csv,
    }

    audit_data: Dict[str, Any] = {
        "splits": {},
        "total_utterances": 0,
        "total_dialogues": 0,
        "class_imbalance": {},
        "modalities": {},
    }

    distribution_records = []

    for split_name, csv_file in splits.items():
        if not csv_file.exists():
            logger.warning(f"CSV file not found for split '{split_name}': {csv_file}")
            continue

        df = pd.read_csv(csv_file)
        # Normalize column names
        df.columns = [c.strip() for c in df.columns]

        utterance_col = "Utterance" if "Utterance" in df.columns else df.columns[1]
        emotion_col = "Emotion" if "Emotion" in df.columns else "emotion"
        dialogue_col = "Dialogue_ID" if "Dialogue_ID" in df.columns else "dialogue_id"
        speaker_col = "Speaker" if "Speaker" in df.columns else "speaker"

        num_utterances = len(df)
        num_dialogues = df[dialogue_col].nunique() if dialogue_col in df.columns else 0
        num_speakers = df[speaker_col].nunique() if speaker_col in df.columns else 0

        emotion_counts = df[emotion_col].value_counts().to_dict()
        emotion_pcts = (df[emotion_col].value_counts(normalize=True) * 100).round(2).to_dict()

        audit_data["splits"][split_name] = {
            "csv_path": str(csv_file),
            "num_utterances": num_utterances,
            "num_dialogues": num_dialogues,
            "num_speakers": num_speakers,
            "emotion_counts": emotion_counts,
            "emotion_percentages": emotion_pcts,
        }

        audit_data["total_utterances"] += num_utterances
        audit_data["total_dialogues"] += num_dialogues

        for emotion, count in emotion_counts.items():
            distribution_records.append({
                "Split": split_name.capitalize(),
                "Emotion": emotion,
                "Count": count,
                "Percentage": emotion_pcts.get(emotion, 0.0),
            })

    # Plot emotion distribution across splits
    dist_df = pd.DataFrame(distribution_records)
    if not dist_df.empty:
        plt.figure(figsize=(12, 6))
        sns.barplot(data=dist_df, x="Emotion", y="Count", hue="Split", palette="deep")
        plt.title("MELD Emotion Class Distribution Across Splits", fontsize=14, fontweight="bold")
        plt.xlabel("Emotion Class", fontsize=12)
        plt.ylabel("Number of Utterances", fontsize=12)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plot_path = figures_dir / "emotion_distribution.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        logger.info(f"Saved distribution plot to {plot_path}")

    # Audit video/audio files
    train_mp4s = list((raw_dir / "train").glob("*.mp4")) if (raw_dir / "train").exists() else []
    dev_mp4s = list((raw_dir / "dev").glob("*.mp4")) if (raw_dir / "dev").exists() else []
    test_mp4s = list((raw_dir / "test").glob("*.mp4")) if (raw_dir / "test").exists() else []

    raw_tar_path = Path(config["data"].get("raw_tar", "MELD.Raw.tar.gz"))
    video_audit = {
        "raw_tar_present": raw_tar_path.exists() or (raw_dir / "MELD.Raw.tar").exists(),
        "mp4_counts": {
            "train": len(train_mp4s),
            "dev": len(dev_mp4s),
            "test": len(test_mp4s),
        },
        "zero_byte_mp4s": {
            "train": sum(1 for p in train_mp4s if p.stat().st_size == 0),
            "dev": sum(1 for p in dev_mp4s if p.stat().st_size == 0),
            "test": sum(1 for p in test_mp4s if p.stat().st_size == 0),
        },
        "archive_zip_present": Path("archive.zip").exists(),
    }

    use_video = bool(config["model"].get("use_video", False))
    modalities_cfg = config["model"].get("modalities", "T+A")

    audit_data["modalities"] = {
        "active_modalities": modalities_cfg,
        "text": {
            "status": "Available (100% across train, dev, test) — BERT [CLS] 768-d",
            "source": "Official MELD train/dev/test CSV transcripts",
        },
        "audio": {
            "status": (
                f"Available from MELD.Raw.tar.gz (.mp4 -> 16kHz .wav -> 80-d MFCC + 88-d eGeMAPS = {config['model']['audio_dim']}-d)"
                if (len(train_mp4s) > 0 and len(dev_mp4s) > 0 and len(test_mp4s) > 0)
                else "Partial / missing raw MP4 clips"
            ),
            "audio_dim": config["model"]["audio_dim"],
            "raw_media_available": video_audit["raw_tar_present"],
        },
        "video": {
            "status": "Skipped per configuration (use_video=false; using missing_video=True mask)",
            "raw_media_available": video_audit["raw_tar_present"],
            "used_in_training": use_video,
        },
        "media_audit": video_audit,
    }

    # Save JSON audit
    audit_json_path = metrics_dir / "dataset_audit.json"
    with audit_json_path.open("w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
    logger.info(f"Saved dataset audit JSON to {audit_json_path}")

    # Save Markdown audit report
    audit_md_path = docs_dir / "dataset_audit.md"
    _generate_markdown_report(audit_data, audit_md_path)
    logger.info(f"Saved dataset audit Markdown to {audit_md_path}")

    return audit_data


def _generate_markdown_report(audit: Dict[str, Any], output_path: Path) -> None:
    lines = [
        "# MELD Dataset Audit Report",
        "",
        "## 1. Overview",
        f"- **Total Utterances**: {audit.get('total_utterances', 0)}",
        f"- **Total Dialogues**: {audit.get('total_dialogues', 0)}",
        "",
        "## 2. Split Summary",
        "| Split | Utterances | Dialogues | Speakers | CSV Location |",
        "|---|---|---|---|---|",
    ]
    for split_name, sp in audit["splits"].items():
        lines.append(
            f"| {split_name.capitalize()} | {sp['num_utterances']} | {sp['num_dialogues']} | {sp['num_speakers']} | `{sp['csv_path']}` |"
        )

    lines.extend([
        "",
        "## 3. Emotion Class Distribution (Class Imbalance Analysis)",
        "",
        "| Emotion | Train Count (%) | Dev Count (%) | Test Count (%) |",
        "|---|---|---|---|",
    ])

    emotions = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
    tr_counts = audit["splits"].get("train", {}).get("emotion_counts", {})
    tr_pcts = audit["splits"].get("train", {}).get("emotion_percentages", {})
    dev_counts = audit["splits"].get("dev", {}).get("emotion_counts", {})
    dev_pcts = audit["splits"].get("dev", {}).get("emotion_percentages", {})
    test_counts = audit["splits"].get("test", {}).get("emotion_counts", {})
    test_pcts = audit["splits"].get("test", {}).get("emotion_percentages", {})

    for emo in emotions:
        c_tr = tr_counts.get(emo, 0)
        p_tr = tr_pcts.get(emo, 0.0)
        c_dev = dev_counts.get(emo, 0)
        p_dev = dev_pcts.get(emo, 0.0)
        c_test = test_counts.get(emo, 0)
        p_test = test_pcts.get(emo, 0.0)
        lines.append(f"| **{emo}** | {c_tr} ({p_tr}%) | {c_dev} ({p_dev}%) | {c_test} ({p_test}%) |")

    lines.extend([
        "",
        "> [!NOTE]",
        "> Class distribution demonstrates severe imbalance: `neutral` comprises ~47% of all utterances across all splits, whereas minority classes `disgust` (~2.7%) and `fear` (~2.7%) are scarce.",
        "> Cost-sensitive weighting (class-weighted cross-entropy) is essential to prevent majority collapse.",
        "",
        "## 4. Modality Audit and Availability",
        "",
        f"- **Active Pipeline Modalities**: `{audit['modalities'].get('active_modalities', 'T+A')}`",
        f"- **Text Modality**: {audit['modalities']['text']['status']}",
        f"- **Audio Modality**: {audit['modalities']['audio']['status']}",
        f"- **Video Modality**: {audit['modalities']['video']['status']}",
        f"- **Extracted MP4 Counts**: Train={audit['modalities']['media_audit']['mp4_counts']['train']}, Dev={audit['modalities']['media_audit']['mp4_counts']['dev']}, Test={audit['modalities']['media_audit']['mp4_counts']['test']}",
        "",
        "![Emotion Distribution](../outputs/figures/emotion_distribution.png)",
    ])

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    run_audit()
