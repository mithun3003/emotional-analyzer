from __future__ import annotations

import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from src.utils import get_logger, load_config

logger = get_logger("setup_data")

MELD_DEV_URL = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv"
MELD_TEST_URL = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv"


def _extract_mp4s_from_split_tar(tar_path: Path, dest_dir: Path) -> int:
    """Extract valid .mp4 clips from a MELD split .tar.gz into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name.startswith("._") or not name.lower().endswith(".mp4"):
                continue
            target_file = dest_dir / name
            if target_file.exists() and target_file.stat().st_size == member.size:
                count += 1
                continue
            src_f = tf.extractfile(member)
            if src_f is None:
                continue
            with src_f, target_file.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            count += 1
    return count


def prepare_raw_data(config_path: str = "configs/default.yaml") -> None:
    config = load_config(config_path)
    raw_path = Path(config["data"]["raw_dir"])
    interim_path = Path(config["data"]["interim_dir"])
    features_path = Path(config["data"]["features_dir"])
    checkpoints_dir = Path(config["outputs"]["checkpoints_dir"])
    metrics_dir = Path(config["outputs"]["metrics_dir"])
    figures_dir = Path(config["outputs"]["figures_dir"])

    for p in [raw_path, interim_path, features_path, checkpoints_dir, metrics_dir, figures_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # 1. Extract train_sent_emo.csv from archive.zip if needed
    archive_zip = Path(config["data"].get("archive_zip", "archive.zip"))
    target_train_csv = Path(config["data"]["train_csv"])
    if not target_train_csv.exists() and archive_zip.exists():
        logger.info(f"Extracting train_sent_emo.csv from {archive_zip}...")
        with zipfile.ZipFile(archive_zip, "r") as z:
            if "train_sent_emo.csv" in z.namelist():
                content = z.read("train_sent_emo.csv")
                with target_train_csv.open("wb") as f:
                    f.write(content)
                logger.info(f"Extracted train_sent_emo.csv ({len(content)} bytes) to {target_train_csv}")
    elif target_train_csv.exists():
        logger.info(f"train_sent_emo.csv already exists at {target_train_csv}")

    # 2. Check MELD.Raw.tar.gz (extract CSVs + train/dev/test mp4 clips)
    raw_tar_gz = Path(config["data"].get("raw_tar", "MELD.Raw.tar.gz"))
    split_dirs = {
        "train": (raw_path / "train", "MELD.Raw/train.tar.gz"),
        "dev": (raw_path / "dev", "MELD.Raw/dev.tar.gz"),
        "test": (raw_path / "test", "MELD.Raw/test.tar.gz"),
    }

    needs_extract = [
        (split, d, tar_member)
        for split, (d, tar_member) in split_dirs.items()
        if not d.exists() or len(list(d.glob("*.mp4"))) == 0
    ]

    if raw_tar_gz.exists() and needs_extract:
        logger.info(f"Extracting MELD media splits from {raw_tar_gz} (this may take a few minutes)...")
        wanted_members = {tar_member: split for split, _, tar_member in needs_extract}
        csv_members = {
            "MELD.Raw/dev_sent_emo.csv": Path(config["data"]["dev_csv"]),
            "MELD.Raw/test_sent_emo.csv": Path(config["data"]["test_csv"]),
        }

        with tarfile.open(raw_tar_gz, "r|gz") as outer_tf:
            for member in outer_tf:
                if not member.isfile():
                    continue
                if member.name in csv_members and not csv_members[member.name].exists():
                    src_f = outer_tf.extractfile(member)
                    if src_f is not None:
                        with src_f, csv_members[member.name].open("wb") as out_f:
                            shutil.copyfileobj(src_f, out_f)
                        logger.info(f"Extracted {csv_members[member.name]}")
                elif member.name in wanted_members:
                    split = wanted_members[member.name]
                    tmp_split_tar = raw_path / f"_{split}_tmp.tar.gz"
                    logger.info(f"Streaming {member.name} ({member.size / (1024**3):.2f} GB) to temporary tarball...")
                    src_f = outer_tf.extractfile(member)
                    if src_f is not None:
                        with src_f, tmp_split_tar.open("wb") as out_f:
                            shutil.copyfileobj(src_f, out_f, length=4 * 1024 * 1024)
                    logger.info(f"Unpacking {split} .mp4 clips into {split_dirs[split][0]}...")
                    extracted_count = _extract_mp4s_from_split_tar(tmp_split_tar, split_dirs[split][0])
                    tmp_split_tar.unlink(missing_ok=True)
                    logger.info(f"Extracted {extracted_count} .mp4 clips for split '{split}'.")
    elif not raw_tar_gz.exists():
        logger.warning(f"{raw_tar_gz} not found; skipping raw media extraction.")
    else:
        for split, (d, _) in split_dirs.items():
            logger.info(f"Split '{split}' clips already present ({len(list(d.glob('*.mp4')))} .mp4 files).")

    # 3. Fallback download for dev/test CSVs if still missing
    for split_name, csv_path, url in [
        ("dev", Path(config["data"]["dev_csv"]), MELD_DEV_URL),
        ("test", Path(config["data"]["test_csv"]), MELD_TEST_URL),
    ]:
        if not csv_path.exists():
            logger.info(f"Downloading official MELD {split_name} split from {url}...")
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    data = resp.read()
                    with csv_path.open("wb") as f:
                        f.write(data)
                logger.info(f"Downloaded {csv_path} ({len(data)} bytes)")
            except Exception as e:
                logger.error(f"Failed to download {csv_path}: {e}")

    logger.info("Raw data setup completed.")


if __name__ == "__main__":
    prepare_raw_data()
