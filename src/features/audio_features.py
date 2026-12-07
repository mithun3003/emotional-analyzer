from __future__ import annotations

import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg
import librosa
import numpy as np
import opensmile
import torch
from tqdm import tqdm

from src.utils import get_logger

logger = get_logger("audio_features")

_WORKER_SMILE: opensmile.Smile | None = None


def _get_ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_wav_from_mp4(
    mp4_path: Path, wav_path: Path, sample_rate: int = 16000, ffmpeg_exe: str | None = None
) -> bool:
    """Extract mono 16kHz WAV from an MP4 clip using ffmpeg. Resumable if WAV already exists."""
    if wav_path.exists() and wav_path.stat().st_size > 100:
        return True
    if not mp4_path.exists() or mp4_path.stat().st_size == 0:
        return False

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_exe or _get_ffmpeg_exe()
    cmd = [
        exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(wav_path),
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 100
    except Exception:
        return False


def _build_smile() -> opensmile.Smile:
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )


def _init_audio_worker() -> None:
    global _WORKER_SMILE
    _WORKER_SMILE = _build_smile()


def extract_mfcc_egemaps_from_wav(
    wav_path: Path,
    smile: opensmile.Smile,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
) -> np.ndarray:
    """Extract 80-d MFCC (mean + std) + 88-d eGeMAPS = 168-d acoustic feature vector."""
    y, sr = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    if y is None or len(y) < int(0.05 * sample_rate):
        raise ValueError(f"Audio too short or empty ({0 if y is None else len(y)} samples)")

    if len(y) < 2048:
        y_mfcc = np.pad(y, (0, 2048 - len(y)))
    else:
        y_mfcc = y

    mfcc = librosa.feature.mfcc(y=y_mfcc, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = mfcc.mean(axis=1).astype(np.float32)
    mfcc_std = mfcc.std(axis=1).astype(np.float32)

    egemaps_df = smile.process_file(str(wav_path))
    egemaps = egemaps_df.to_numpy(dtype=np.float32).reshape(-1)
    if egemaps.shape[0] != 88:
        raise ValueError(f"Expected 88 eGeMAPS features, got {egemaps.shape[0]}")

    vec = np.concatenate([mfcc_mean, mfcc_std, egemaps], axis=0)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _worker_extract_one(args: Tuple[Tuple[int, int], str, int, int]) -> Tuple[Tuple[int, int], np.ndarray, bool, str | None]:
    key, wav_str, sample_rate, audio_dim = args
    global _WORKER_SMILE
    if _WORKER_SMILE is None:
        _WORKER_SMILE = _build_smile()
    try:
        vec = extract_mfcc_egemaps_from_wav(Path(wav_str), smile=_WORKER_SMILE, sample_rate=sample_rate, n_mfcc=40)
        return key, vec, False, None
    except Exception as e:
        return key, np.zeros(audio_dim, dtype=np.float32), True, str(e)


def extract_split_audio_features(
    keys_and_names: List[Tuple[Tuple[int, int], str]],
    mp4_dir: Path,
    wav_dir: Path,
    cache_path: Path,
    sample_rate: int = 16000,
    audio_dim: int = 168,
    max_workers: int | None = None,
    force_recompute: bool = False,
) -> Dict[Tuple[int, int], Tuple[np.ndarray, bool]]:
    """Extract and cache audio features for a split: key -> (vec [168], missing_audio)."""
    if not force_recompute and cache_path.exists():
        cached: Dict[Tuple[int, int], Tuple[np.ndarray, bool]] = torch.load(cache_path, weights_only=False)
        if all(k in cached for k, _ in keys_and_names):
            logger.info(f"Loaded cached audio features from {cache_path} ({len(keys_and_names)} items).")
            return {k: cached[k] for k, _ in keys_and_names}
    else:
        cached = {}

    wav_dir.mkdir(parents=True, exist_ok=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _get_ffmpeg_exe()
    io_workers = max_workers or min(8, max(2, (os.cpu_count() or 4)))
    cpu_workers = min(4, max(2, (os.cpu_count() or 4) // 2))

    # Step 1: Extract WAV files in parallel
    pending_wavs: List[Tuple[Tuple[int, int], Path, Path]] = []
    for key, fname in keys_and_names:
        if key not in cached:
            pending_wavs.append((key, mp4_dir / fname, wav_dir / f"{Path(fname).stem}.wav"))

    wav_ok: Dict[Tuple[int, int], Path | None] = {}
    if pending_wavs:
        logger.info(f"Extracting WAVs from MP4s for {len(pending_wavs)} utterances using {io_workers} workers...")
        with ThreadPoolExecutor(max_workers=io_workers) as ex:
            fut_map = {
                ex.submit(extract_wav_from_mp4, mp4_p, wav_p, sample_rate, ffmpeg_exe): (key, wav_p)
                for key, mp4_p, wav_p in pending_wavs
            }
            for fut in tqdm(as_completed(fut_map), total=len(fut_map), desc="FFmpeg WAV"):
                key, wav_p = fut_map[fut]
                wav_ok[key] = wav_p if fut.result() else None

    # Step 2: Extract MFCC + eGeMAPS features in parallel processes with periodic checkpointing
    tasks: List[Tuple[Tuple[int, int], str, int, int]] = []
    for key, _ in keys_and_names:
        if key in cached:
            continue
        wav_p = wav_ok.get(key)
        if wav_p is None:
            cached[key] = (np.zeros(audio_dim, dtype=np.float32), True)
        else:
            tasks.append((key, str(wav_p), sample_rate, audio_dim))

    if tasks:
        logger.info(f"Extracting MFCC+eGeMAPS for {len(tasks)} WAVs using {cpu_workers} processes...")
        if len(tasks) <= 20:
            smile = _build_smile()
            for key, wav_str, sr, adim in tqdm(tasks, desc="MFCC+eGeMAPS"):
                try:
                    vec = extract_mfcc_egemaps_from_wav(Path(wav_str), smile=smile, sample_rate=sr, n_mfcc=40)
                    cached[key] = (vec, False)
                except Exception as e:
                    logger.warning(f"Audio extraction failed for {key}: {e}")
                    cached[key] = (np.zeros(adim, dtype=np.float32), True)
        else:
            done_since_save = 0
            with ProcessPoolExecutor(max_workers=cpu_workers, initializer=_init_audio_worker) as pool:
                for key, vec, is_miss, err_msg in tqdm(
                    pool.map(_worker_extract_one, tasks, chunksize=16),
                    total=len(tasks),
                    desc="MFCC+eGeMAPS",
                ):
                    cached[key] = (vec, is_miss)
                    if err_msg:
                        logger.warning(f"Audio extraction failed for {key}: {err_msg}")
                    done_since_save += 1
                    if done_since_save >= 1000:
                        torch.save(cached, cache_path)
                        done_since_save = 0

    missing_count = sum(1 for k, _ in keys_and_names if cached[k][1])
    torch.save(cached, cache_path)
    logger.info(
        f"Saved split audio cache to {cache_path}: total={len(keys_and_names)}, missing={missing_count}"
    )
    return {k: cached[k] for k, _ in keys_and_names}


def extract_audio_placeholder(num_samples: int, audio_dim: int = 168) -> torch.Tensor:
    """Generate audio placeholder tensor when raw audio is unavailable."""
    return torch.zeros(num_samples, audio_dim, dtype=torch.float32)
