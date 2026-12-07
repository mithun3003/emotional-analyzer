from __future__ import annotations

from typing import Dict

import torch


def compute_modality_importance(
    modality_weights: torch.Tensor,
    ablation_deltas: Dict[str, float] | None = None,
) -> Dict[str, float]:
    """Compute normalized percentage contributions across Text, Audio, Video.

    Combines Text-Enhanced Attention weights with optional modality-ablation deltas
    (probability drop when each modality is masked/zeroed).
    """
    weights = modality_weights.detach().cpu().numpy()
    attn_total = max(1e-6, float(weights.sum()))
    attn_pcts = weights / attn_total * 100.0

    result: Dict[str, float] = {
        "text_percent": round(float(attn_pcts[0]), 1),
        "audio_percent": round(float(attn_pcts[1]), 1),
        "video_percent": round(float(attn_pcts[2]), 1),
    }

    if ablation_deltas is not None:
        dt = max(0.0, float(ablation_deltas.get("text", 0.0)))
        da = max(0.0, float(ablation_deltas.get("audio", 0.0)))
        dv = max(0.0, float(ablation_deltas.get("video", 0.0)))
        delta_sum = dt + da + dv
        if delta_sum > 1e-6:
            result["ablation_text_percent"] = round(dt / delta_sum * 100.0, 1)
            result["ablation_audio_percent"] = round(da / delta_sum * 100.0, 1)
            result["ablation_video_percent"] = round(dv / delta_sum * 100.0, 1)
        else:
            result["ablation_text_percent"] = result["text_percent"]
            result["ablation_audio_percent"] = result["audio_percent"]
            result["ablation_video_percent"] = result["video_percent"]

    return result
