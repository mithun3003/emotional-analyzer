from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.dataset import DialogueSample, MELDDialogueDataset, extract_and_cache_features
from src.explain.context_importance import trace_context_influences
from src.explain.modality_importance import compute_modality_importance
from src.explain.token_attribution import build_occluded_texts, compute_token_attributions
from src.models.classifier import MultimodalEmotionModel
from src.utils import get_device, get_logger, load_config

logger = get_logger("explain")


class EmotionExplainer:
    """Interpretable explanation engine for conversational emotion predictions.

    Provides three levels of attribution:
        1. Modality Attribution: TE attention weights + modality-ablation probability deltas.
        2. Token Attribution: Leave-one-word-out occlusion via BERT + model re-scoring.
        3. Context Attribution: Graph attention edge weights tracing influential utterances.
    """

    def __init__(
        self,
        model: MultimodalEmotionModel,
        config: Dict[str, Any],
        device: torch.device | None = None,
        confidence_threshold: float = 0.5,
        use_bert_occlusion: bool = True,
    ):
        self.config = config
        self.device = device or get_device(config.get("train", {}).get("device", "auto"))
        self.model = model.to(self.device).eval()
        self.emotions = config["model"]["emotions"]
        self.confidence_threshold = confidence_threshold
        self.use_bert_occlusion = use_bert_occlusion
        self._bert_tokenizer: Any = None
        self._bert_model: Any = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str = "outputs/checkpoints/best_model.pt",
        config_path: str = "configs/default.yaml",
        use_bert_occlusion: bool = True,
    ) -> EmotionExplainer:
        config = load_config(config_path)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        device = get_device(config.get("train", {}).get("device", "auto"))

        model = MultimodalEmotionModel(
            text_dim=config["model"]["text_dim"],
            audio_dim=config["model"]["audio_dim"],
            video_dim=config["model"]["video_dim"],
            d_model=config["model"]["d_model"],
            n_heads=config["model"]["n_heads"],
            num_classes=config["model"]["num_classes"],
            dropout=config["model"]["dropout"],
            use_te_attention=ckpt.get("use_te_attention", True),
            use_dialogue_graph=ckpt.get("use_dialogue_graph", True),
            modalities=ckpt.get("modalities", config["model"].get("modalities", "T+A")),
        )
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        return cls(
            model=model,
            config=config,
            device=device,
            use_bert_occlusion=use_bert_occlusion,
        )

    def _ensure_bert(self) -> bool:
        if not self.use_bert_occlusion:
            return False
        if self._bert_model is not None and self._bert_tokenizer is not None:
            return True
        try:
            from transformers import AutoModel, AutoTokenizer

            try:
                self._bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
                self._bert_model = AutoModel.from_pretrained("bert-base-uncased", local_files_only=True).to(self.device)
            except Exception:
                self._bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
                self._bert_model = AutoModel.from_pretrained("bert-base-uncased").to(self.device)
            self._bert_model.eval()
            return True
        except Exception as e:
            logger.warning(f"Could not load bert-base-uncased for token occlusion ({e}); using fallback.")
            return False

    def encode_texts(self, texts: List[str]) -> torch.Tensor | None:
        if not self._ensure_bert():
            return None
        max_len = int(self.config.get("data", {}).get("max_text_len", 50))
        cleaned = [t if t.strip() else "[EMPTY]" for t in texts]
        with torch.inference_mode():
            enc = self._bert_tokenizer(
                cleaned,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(self.device)
            out = self._bert_model(**enc)
            return out.last_hidden_state[:, 0, :].detach()

    def _compute_modality_ablation_deltas(
        self,
        tf: torch.Tensor,
        af: torch.Tensor,
        vf: torch.Tensor,
        ei: torch.Tensor,
        et: torch.Tensor,
        ma: torch.Tensor,
        mv: torch.Tensor,
        utterance_idx: int,
        pred_idx: int,
        base_prob: float,
    ) -> Dict[str, float]:
        """Zero/mask each modality individually and measure predicted probability drop."""
        deltas = {"text": 0.0, "audio": 0.0, "video": 0.0}
        with torch.no_grad():
            # 1. Zero text for target utterance
            tf_zero = tf.clone()
            tf_zero[utterance_idx] = 0.0
            p_no_t = float(self.model(tf_zero, af, vf, ei, et, ma, mv)["probs"][utterance_idx, pred_idx].item())
            deltas["text"] = max(0.0, round(abs(base_prob - p_no_t), 4))

            # 2. Mask/zero audio if not already missing
            if not bool(ma[utterance_idx].item()) and "A" in self.model.modalities:
                af_zero = af.clone()
                af_zero[utterance_idx] = 0.0
                ma_mask = ma.clone()
                ma_mask[utterance_idx] = True
                p_no_a = float(self.model(tf, af_zero, vf, ei, et, ma_mask, mv)["probs"][utterance_idx, pred_idx].item())
                deltas["audio"] = max(0.0, round(abs(base_prob - p_no_a), 4))

            # 3. Mask/zero video if not already missing
            if not bool(mv[utterance_idx].item()) and "V" in self.model.modalities:
                vf_zero = vf.clone()
                vf_zero[utterance_idx] = 0.0
                mv_mask = mv.clone()
                mv_mask[utterance_idx] = True
                p_no_v = float(self.model(tf, af, vf_zero, ei, et, ma, mv_mask)["probs"][utterance_idx, pred_idx].item())
                deltas["video"] = max(0.0, round(abs(base_prob - p_no_v), 4))

        return deltas

    def _compute_real_token_occlusion(
        self,
        target_text: str,
        tf: torch.Tensor,
        af: torch.Tensor,
        vf: torch.Tensor,
        ei: torch.Tensor,
        et: torch.Tensor,
        ma: torch.Tensor,
        mv: torch.Tensor,
        utterance_idx: int,
        pred_idx: int,
        base_prob: float,
        top_k_words: int,
    ) -> List[Dict[str, Any]]:
        pairs = build_occluded_texts(target_text)
        if not pairs:
            return []

        occluded_strings = [occ for _, occ in pairs]
        occluded_embs = self.encode_texts(occluded_strings)
        if occluded_embs is None:
            return compute_token_attributions(target_text, top_k=top_k_words)

        scores: List[Dict[str, Any]] = []
        with torch.no_grad():
            for (word, _), occ_emb in zip(pairs, occluded_embs):
                tf_mod = tf.clone()
                tf_mod[utterance_idx] = occ_emb
                out_mod = self.model(tf_mod, af, vf, ei, et, ma, mv)
                p_occ = float(out_mod["probs"][utterance_idx, pred_idx].item())
                drop = max(0.0, base_prob - p_occ)
                abs_change = abs(base_prob - p_occ)
                scores.append({
                    "word": word,
                    "importance_score": round(max(drop, abs_change * 0.5), 4),
                    "prob_delta": round(base_prob - p_occ, 4),
                })

        scores = sorted(scores, key=lambda x: x["importance_score"], reverse=True)[:top_k_words]
        return scores

    def explain_utterance(
        self, dialogue: DialogueSample, utterance_idx: int, top_k_words: int = 5
    ) -> Dict[str, Any]:
        """Produce structured, multi-level explanations for a single utterance in a dialogue."""
        assert 0 <= utterance_idx < dialogue.num_utterances, f"Invalid utterance index {utterance_idx}"

        self.model.eval()
        tf = dialogue.text_feats.to(self.device)
        af = dialogue.audio_feats.to(self.device)
        vf = dialogue.video_feats.to(self.device)
        ei = dialogue.edge_index.to(self.device)
        et = dialogue.edge_type.to(self.device)
        ma = dialogue.missing_audio.to(self.device)
        mv = dialogue.missing_video.to(self.device)

        with torch.no_grad():
            out = self.model(
                text_feats=tf,
                audio_feats=af,
                video_feats=vf,
                edge_index=ei,
                edge_type=et,
                missing_audio=ma,
                missing_video=mv,
            )

        probs = out["probs"][utterance_idx].cpu().numpy()
        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx])
        pred_emotion = self.emotions[pred_idx]
        is_low_confidence = confidence < self.confidence_threshold

        # 1. Modality Attribution (TE attention + modality ablation check)
        ablation_deltas = self._compute_modality_ablation_deltas(
            tf, af, vf, ei, et, ma, mv, utterance_idx, pred_idx, confidence
        )
        modality_attribution = compute_modality_importance(
            out["modality_weights"][utterance_idx], ablation_deltas=ablation_deltas
        )

        # 2. Context Attribution
        context_influences = trace_context_influences(
            target_idx=utterance_idx,
            edge_index=dialogue.edge_index,
            edge_type=dialogue.edge_type,
            edge_attn=out["edge_attn"],
            speakers=dialogue.speakers,
            texts=dialogue.texts,
        )

        # 3. Token Attribution via Leave-One-Word-Out Occlusion
        target_text = dialogue.texts[utterance_idx]
        token_attributions = self._compute_real_token_occlusion(
            target_text=target_text,
            tf=tf,
            af=af,
            vf=vf,
            ei=ei,
            et=et,
            ma=ma,
            mv=mv,
            utterance_idx=utterance_idx,
            pred_idx=pred_idx,
            base_prob=confidence,
            top_k_words=top_k_words,
        )

        # 4. Plain-Language Decision-Support Explanation
        summary_text = self._generate_explanation_text(
            pred_emotion=pred_emotion,
            confidence=confidence,
            modality_attr=modality_attribution,
            top_words=token_attributions,
            context_influences=context_influences,
            is_low_conf=is_low_confidence,
        )

        return {
            "dialogue_id": dialogue.dialogue_id,
            "utterance_idx": utterance_idx,
            "speaker": dialogue.speakers[utterance_idx],
            "text": target_text,
            "predicted_emotion": pred_emotion,
            "confidence": round(confidence, 4),
            "is_low_confidence": is_low_confidence,
            "modality_attribution": modality_attribution,
            "modality_ablation_deltas": ablation_deltas,
            "token_attribution": token_attributions,
            "context_influences": context_influences,
            "explanation_text": summary_text,
            "disclaimer": self.config.get("project", {}).get(
                "disclaimer",
                "Decision-support information only. Not a diagnosis or a replacement for a qualified mental-health professional.",
            ),
        }

    def _generate_explanation_text(
        self,
        pred_emotion: str,
        confidence: float,
        modality_attr: Dict[str, float],
        top_words: List[Dict[str, Any]],
        context_influences: List[Dict[str, Any]],
        is_low_conf: bool,
    ) -> str:
        conf_pct = int(confidence * 100)
        parts = [f"Predicted **{pred_emotion}** ({conf_pct}% confidence)."]

        if is_low_conf:
            parts.append("Low-confidence prediction: human specialist review advised.")

        parts.append(
            f"Main cues: text ({modality_attr['text_percent']:.0f}%), "
            f"audio ({modality_attr['audio_percent']:.0f}%), "
            f"video ({modality_attr['video_percent']:.0f}%)."
        )

        if top_words:
            words_str = ", ".join([f"'{w['word']}'" for w in top_words[:3]])
            parts.append(f"Key words: {words_str}.")

        context_earlier = [c for c in context_influences if not c.get("is_self", False)]
        if context_earlier:
            top_ctx = context_earlier[0]
            parts.append(
                f"Most influential earlier utterance: #{top_ctx['source_utterance_idx']} "
                f"by {top_ctx['source_speaker']} ({top_ctx['relation_type'].split()[0]} relation, weight={top_ctx['attention_weight']:.2f})."
            )

        return " ".join(parts)


def explain_utterance(
    dialogue: DialogueSample,
    utterance_idx: int,
    checkpoint_path: str = "outputs/checkpoints/best_model.pt",
    config_path: str = "configs/default.yaml",
) -> Dict[str, Any]:
    """Top-level helper to explain a single utterance from a DialogueSample."""
    explainer = EmotionExplainer.from_checkpoint(checkpoint_path=checkpoint_path, config_path=config_path)
    return explainer.explain_utterance(dialogue, utterance_idx)


def plot_utterance_explanation(exp: Dict[str, Any], output_path: str | Path) -> None:
    """Save a visual 3-panel explanation figure (Modality, Token, Context) to PNG."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Modality Attribution
    mod = exp["modality_attribution"]
    mods = ["Text", "Audio", "Video"]
    vals = [mod["text_percent"], mod["audio_percent"], mod["video_percent"]]
    axes[0].barh(mods, vals, color=["#1f77b4", "#2ca02c", "#9467bd"])
    axes[0].set_xlim(0, 100)
    axes[0].set_title("Modality Attention (%)", fontweight="bold")
    axes[0].invert_yaxis()
    for i, v in enumerate(vals):
        axes[0].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9)

    # Panel 2: Token Occlusion Attribution
    tokens = exp.get("token_attribution", [])
    if tokens:
        words = [t["word"] for t in tokens]
        scores = [t["importance_score"] for t in tokens]
        axes[1].barh(words, scores, color="#ff7f0e")
        axes[1].invert_yaxis()
        axes[1].set_title("Top Token Occlusion Impact", fontweight="bold")
        axes[1].set_xlabel("Probability Sensitivity")
    else:
        axes[1].text(0.5, 0.5, "No tokens", ha="center", va="center")
        axes[1].set_title("Top Token Occlusion Impact", fontweight="bold")

    # Panel 3: Context Utterance Weights
    ctxs = exp.get("context_influences", [])[:5]
    if ctxs:
        labels = [
            f"#{c['source_utterance_idx']} {c['source_speaker'][:8]} ({'self' if c['is_self'] else c['relation_type'].split('-')[0]})"
            for c in ctxs
        ]
        c_weights = [c["attention_weight"] for c in ctxs]
        axes[2].barh(labels, c_weights, color="#17becf")
        axes[2].invert_yaxis()
        axes[2].set_title("Dialogue Context Attention", fontweight="bold")
        axes[2].set_xlabel("Graph Attention Weight")
    else:
        axes[2].text(0.5, 0.5, "No context edges", ha="center", va="center")
        axes[2].set_title("Dialogue Context Attention", fontweight="bold")

    title_text = (
        f"Dialogue #{exp.get('dialogue_id', '?')} | Utterance #{exp['utterance_idx']} ({exp['speaker']}): "
        f"Predicted {exp['predicted_emotion'].upper()} ({exp['confidence']:.1%})\n"
        f"\"{exp['text'][:90]}{'...' if len(exp['text']) > 90 else ''}\""
    )
    fig.suptitle(title_text, fontsize=11, fontweight="bold")
    plt.figtext(0.5, 0.01, exp["disclaimer"], ha="center", fontsize=8, style="italic", color="#555555")
    plt.tight_layout(rect=[0, 0.05, 1, 0.88])

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=220)
    plt.close()


def generate_sample_explanations(
    config_path: str = "configs/default.yaml",
    limit: int | None = None,
    num_examples: int = 3,
) -> List[Path]:
    config = load_config(config_path)
    figures_dir = Path(config["outputs"]["figures_dir"])
    ckpt_path = Path(config["outputs"]["checkpoints_dir"]) / "best_model.pt"

    explainer = EmotionExplainer.from_checkpoint(str(ckpt_path), config_path=config_path)
    data_splits = extract_and_cache_features(config_path=config_path, limit=limit)
    test_ds = MELDDialogueDataset(
        data_splits["test"],
        past_window=config["model"]["past_window"],
        future_window=config["model"]["future_window"],
    )

    saved_paths: List[Path] = []
    for dia_idx in range(min(num_examples, len(test_ds))):
        dia = test_ds[dia_idx]
        utt_idx = min(2, dia.num_utterances - 1)
        exp = explainer.explain_utterance(dia, utt_idx)
        out_fig = figures_dir / f"explanation_dialogue_{dia.dialogue_id}_utt_{utt_idx}.png"
        plot_utterance_explanation(exp, out_fig)
        logger.info(f"Saved explanation figure: {out_fig} | {exp['explanation_text']}")
        saved_paths.append(out_fig)
    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate multimodal utterance explanation figures")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-examples", type=int, default=3)
    args = parser.parse_args()
    generate_sample_explanations(
        config_path=args.config, limit=args.limit, num_examples=args.num_examples
    )
