from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from src.data.dataset import DialogueSample, MELDDialogueDataset, collate_dialogues, extract_and_cache_features
from src.models.baselines import compute_class_weights
from src.models.classifier import MultimodalEmotionModel
from src.utils import get_device, get_logger, load_config, set_seed

logger = get_logger("train")


def evaluate_model(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader of DialogueSamples."""
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for batch in loader:
            for sample in batch:
                tf = sample.text_feats.to(device)
                af = sample.audio_feats.to(device)
                vf = sample.video_feats.to(device)
                ei = sample.edge_index.to(device)
                et = sample.edge_type.to(device)
                ma = sample.missing_audio.to(device)
                mv = sample.missing_video.to(device)

                out = model(
                    text_feats=tf,
                    audio_feats=af,
                    video_feats=vf,
                    edge_index=ei,
                    edge_type=et,
                    missing_audio=ma,
                    missing_video=mv,
                )
                preds = out["logits"].argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(sample.labels.numpy())

    preds_arr = np.array(all_preds)
    targets_arr = np.array(all_targets)

    acc = float(accuracy_score(targets_arr, preds_arr))
    weighted_f1 = float(f1_score(targets_arr, preds_arr, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(targets_arr, preds_arr, average="macro", zero_division=0))
    prec = float(precision_score(targets_arr, preds_arr, average="weighted", zero_division=0))
    rec = float(recall_score(targets_arr, preds_arr, average="weighted", zero_division=0))

    metrics = {
        "acc": round(acc, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }
    return metrics, preds_arr, targets_arr


def train_single_run(
    config: Dict[str, Any],
    config_path: str = "configs/default.yaml",
    modalities: str = "T+A+V",
    use_te_attention: bool = True,
    use_dialogue_graph: bool = True,
    past_window: int = 4,
    future_window: int = 1,
    save_checkpoint_name: str | None = "best_model.pt",
    epochs: int | None = None,
    patience: int | None = None,
    limit: int | None = None,
) -> Tuple[MultimodalEmotionModel, Dict[str, Any], List[Dict[str, Any]]]:
    seed = config["train"]["seed"]
    set_seed(seed)
    device = get_device(config["train"].get("device", "auto"))

    checkpoints_dir = Path(config["outputs"]["checkpoints_dir"])
    figures_dir = Path(config["outputs"]["figures_dir"])
    metrics_dir = Path(config["outputs"]["metrics_dir"])
    for d in [checkpoints_dir, figures_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    data_splits = extract_and_cache_features(config_path=config_path, limit=limit)
    # Re-apply run seed after feature loading since extract_and_cache_features calls set_seed(config_file_seed)
    set_seed(seed)

    train_ds = MELDDialogueDataset(data_splits["train"], past_window=past_window, future_window=future_window)
    dev_ds = MELDDialogueDataset(data_splits["dev"], past_window=past_window, future_window=future_window)
    test_ds = MELDDialogueDataset(data_splits["test"], past_window=past_window, future_window=future_window)

    b_size = config["train"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=b_size, shuffle=True, collate_fn=collate_dialogues)
    dev_loader = DataLoader(dev_ds, batch_size=b_size, shuffle=False, collate_fn=collate_dialogues)
    test_loader = DataLoader(test_ds, batch_size=b_size, shuffle=False, collate_fn=collate_dialogues)

    all_train_labels = torch.cat([d.labels for d in train_ds])
    class_weights = compute_class_weights(all_train_labels, num_classes=7).to(device)

    model = MultimodalEmotionModel(
        text_dim=config["model"]["text_dim"],
        audio_dim=config["model"]["audio_dim"],
        video_dim=config["model"]["video_dim"],
        d_model=config["model"]["d_model"],
        n_heads=config["model"]["n_heads"],
        num_classes=config["model"]["num_classes"],
        dropout=config["model"]["dropout"],
        use_te_attention=use_te_attention,
        use_dialogue_graph=use_dialogue_graph,
        modalities=modalities,
    ).to(device)

    lr = config["train"]["lr"]
    wd = config["train"]["weight_decay"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    loss_type = config["train"].get("loss_type", "weighted_ce")
    if loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported loss_type in config: {loss_type}")

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    max_epochs = epochs if epochs is not None else config["train"]["epochs"]
    max_patience = patience if patience is not None else config["train"]["early_stopping_patience"]

    best_dev_f1 = -1.0
    best_state = None
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    logger.info(
        f"Training run: modalities={modalities}, TE={use_te_attention}, GED={use_dialogue_graph}, "
        f"w={past_window}, epochs={max_epochs}, loss={loss_type}, amp={use_amp}"
    )

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        utt_count = 0

        for batch in train_loader:
            optimizer.zero_grad()
            batch_loss = torch.tensor(0.0, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                for sample in batch:
                    tf = sample.text_feats.to(device)
                    af = sample.audio_feats.to(device)
                    vf = sample.video_feats.to(device)
                    ei = sample.edge_index.to(device)
                    et = sample.edge_type.to(device)
                    ma = sample.missing_audio.to(device)
                    mv = sample.missing_video.to(device)
                    labels = sample.labels.to(device)

                    out = model(
                        text_feats=tf,
                        audio_feats=af,
                        video_feats=vf,
                        edge_index=ei,
                        edge_type=et,
                        missing_audio=ma,
                        missing_video=mv,
                    )
                    loss = criterion(out["logits"], labels)
                    batch_loss = batch_loss + loss
                    total_loss += loss.item() * len(labels)
                    utt_count += len(labels)

            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        avg_loss = total_loss / max(1, utt_count)
        dev_metrics, _, _ = evaluate_model(model, dev_loader, device)

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "dev_acc": dev_metrics["acc"],
            "dev_weighted_f1": dev_metrics["weighted_f1"],
            "dev_macro_f1": dev_metrics["macro_f1"],
        }
        history.append(rec)
        logger.info(f"  Epoch {epoch:02d}/{max_epochs:02d} | Train Loss: {avg_loss:.4f} | Dev W-F1: {dev_metrics['weighted_f1']:.4f} | Dev Acc: {dev_metrics['acc']:.4f}")

        if dev_metrics["weighted_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["weighted_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
            if save_checkpoint_name:
                ckpt_path = checkpoints_dir / save_checkpoint_name
                torch.save(
                    {
                        "model_state": best_state,
                        "config": config,
                        "epoch": epoch,
                        "dev_metrics": dev_metrics,
                        "modalities": modalities,
                        "use_te_attention": use_te_attention,
                        "use_dialogue_graph": use_dialogue_graph,
                        "past_window": past_window,
                        "future_window": future_window,
                    },
                    ckpt_path,
                )
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= max_patience:
            logger.info(f"  Early stopping at epoch {epoch}. Best Dev W-F1: {best_dev_f1:.4f}")
            break

    # Reload best dev checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    dev_metrics_final, _, _ = evaluate_model(model, dev_loader, device)
    test_metrics_final, _, _ = evaluate_model(model, test_loader, device)

    eval_summary = {
        "modalities": modalities,
        "use_te_attention": use_te_attention,
        "use_dialogue_graph": use_dialogue_graph,
        "past_window": past_window,
        "dev_acc": dev_metrics_final["acc"],
        "dev_weighted_f1": dev_metrics_final["weighted_f1"],
        "dev_macro_f1": dev_metrics_final["macro_f1"],
        "test_acc": test_metrics_final["acc"],
        "test_weighted_f1": test_metrics_final["weighted_f1"],
        "test_macro_f1": test_metrics_final["macro_f1"],
        "test_precision": test_metrics_final["precision"],
        "test_recall": test_metrics_final["recall"],
    }
    return model, eval_summary, history


def plot_training_curves(history: List[Dict[str, Any]], output_path: Path) -> None:
    df = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(df["epoch"], df["train_loss"], marker="o", color="#1f77b4", linewidth=2, label="Train Loss")
    ax1.set_title("Training Loss vs Epoch", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Cross Entropy Loss", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    ax2.plot(df["epoch"], df["dev_weighted_f1"], marker="s", color="#2ca02c", linewidth=2, label="Dev Weighted F1")
    ax2.plot(df["epoch"], df["dev_acc"], marker="^", color="#ff7f0e", linestyle="--", label="Dev Accuracy")
    ax2.set_title("Validation Metrics vs Epoch", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Score", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def verify_best_checkpoint(
    config_path: str = "configs/default.yaml", limit: int | None = None
) -> Dict[str, Any]:
    """Reload the saved best checkpoint and verify it reproduces dev metrics."""
    config = load_config(config_path)
    checkpoints_dir = Path(config["outputs"]["checkpoints_dir"])
    ckpt_path = checkpoints_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    device = get_device(config["train"].get("device", "auto"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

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
        modalities=ckpt.get("modalities", "T+A+V"),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    past_w = ckpt.get("past_window", config["model"]["past_window"])
    future_w = ckpt.get("future_window", config["model"]["future_window"])
    data_splits = extract_and_cache_features(config_path=config_path, limit=limit)
    dev_ds = MELDDialogueDataset(data_splits["dev"], past_window=past_w, future_window=future_w)
    dev_loader = DataLoader(dev_ds, batch_size=config["train"]["batch_size"], shuffle=False, collate_fn=collate_dialogues)

    dev_m, _, _ = evaluate_model(model, dev_loader, device)
    saved_dev = ckpt.get("dev_metrics", {})

    logger.info(
        f"Checkpoint epoch={ckpt.get('epoch')} | Saved Dev Metrics: {saved_dev} | Reloaded Dev Metrics: {dev_m}"
    )
    if limit is None and saved_dev:
        for k in ["acc", "weighted_f1", "macro_f1"]:
            assert abs(dev_m[k] - saved_dev[k]) < 1e-4, (
                f"Mismatch on {k}: reloaded={dev_m[k]} vs saved={saved_dev[k]}"
            )
        logger.info("Checkpoint reload verification PASSED: dev metrics match exactly.")
    return {"saved_dev_metrics": saved_dev, "reloaded_dev_metrics": dev_m, "epoch": ckpt.get("epoch")}


def run_proposed_and_ablations(
    config_path: str = "configs/default.yaml",
    limit: int | None = None,
    retrain: bool = False,
) -> None:
    config = load_config(config_path)
    metrics_dir = Path(config["outputs"]["metrics_dir"])
    figures_dir = Path(config["outputs"]["figures_dir"])
    checkpoints_dir = Path(config["outputs"]["checkpoints_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = checkpoints_dir / "best_model.pt"
    target_modalities = config["model"].get("modalities", "T+A")
    default_past_w = int(config["model"].get("past_window", 4))
    default_future_w = int(config["model"].get("future_window", 1))

    if limit is not None:
        logger.info(f"Running subset smoke test with --limit {limit} (existing artifacts will not be overwritten).")
        _, full_res, _ = train_single_run(
            config=config,
            config_path=config_path,
            modalities=target_modalities,
            use_te_attention=True,
            use_dialogue_graph=True,
            past_window=default_past_w,
            future_window=default_future_w,
            save_checkpoint_name=None,
            epochs=2,
            patience=2,
            limit=limit,
        )
        logger.info(f"Subset smoke run completed: {full_res}")
        return

    ckpt_compatible = False
    if ckpt_path.exists() and not retrain:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_audio_dim = ckpt.get("config", {}).get("model", {}).get("audio_dim")
        ckpt_text_dim = ckpt.get("config", {}).get("model", {}).get("text_dim")
        if (
            ckpt.get("modalities") == target_modalities
            and ckpt_audio_dim == config["model"]["audio_dim"]
            and ckpt_text_dim == config["model"]["text_dim"]
        ):
            ckpt_compatible = True
        else:
            logger.info(
                f"Existing checkpoint ({ckpt.get('modalities')}, audio_dim={ckpt_audio_dim}) differs from "
                f"current config ({target_modalities}, audio_dim={config['model']['audio_dim']}); retraining."
            )

    # 1. Proposed Full Model: train or reload if already completed & compatible
    if ckpt_compatible:
        logger.info(f"Existing compatible checkpoint found at {ckpt_path}. Evaluating for baseline/ablation anchor...")
        device = get_device(config["train"].get("device", "auto"))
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
            modalities=ckpt.get("modalities", target_modalities),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])

        data_splits = extract_and_cache_features(config_path=config_path)
        dev_ds = MELDDialogueDataset(data_splits["dev"], past_window=default_past_w, future_window=default_future_w)
        test_ds = MELDDialogueDataset(data_splits["test"], past_window=default_past_w, future_window=default_future_w)
        dev_loader = DataLoader(dev_ds, batch_size=config["train"]["batch_size"], shuffle=False, collate_fn=collate_dialogues)
        test_loader = DataLoader(test_ds, batch_size=config["train"]["batch_size"], shuffle=False, collate_fn=collate_dialogues)

        dev_m, _, _ = evaluate_model(model, dev_loader, device)
        test_m, _, _ = evaluate_model(model, test_loader, device)

        full_res = {
            "ablation_name": f"Proposed (Full: {target_modalities} + TE + GED)",
            "modalities": target_modalities,
            "use_te_attention": True,
            "use_dialogue_graph": True,
            "past_window": default_past_w,
            "dev_acc": dev_m["acc"],
            "dev_weighted_f1": dev_m["weighted_f1"],
            "dev_macro_f1": dev_m["macro_f1"],
            "test_acc": test_m["acc"],
            "test_weighted_f1": test_m["weighted_f1"],
            "test_macro_f1": test_m["macro_f1"],
            "test_precision": test_m["precision"],
            "test_recall": test_m["recall"],
        }
    else:
        logger.info(f">>> Training Proposed Full Model ({target_modalities} with TE and Graph Context)...")
        _, full_res, history = train_single_run(
            config=config,
            config_path=config_path,
            modalities=target_modalities,
            use_te_attention=True,
            use_dialogue_graph=True,
            past_window=default_past_w,
            future_window=default_future_w,
            save_checkpoint_name="best_model.pt",
        )
        full_res["ablation_name"] = f"Proposed (Full: {target_modalities} + TE + GED)"
        plot_training_curves(history, figures_dir / "training_curves.png")
        pd.DataFrame(history).to_csv(metrics_dir / "training_history.csv", index=False)

    # Plot training curves from existing history if PNG is missing
    history_csv = metrics_dir / "training_history.csv"
    if not (figures_dir / "training_curves.png").exists() and history_csv.exists():
        hist_df = pd.read_csv(history_csv)
        plot_training_curves(hist_df.to_dict(orient="records"), figures_dir / "training_curves.png")

    # 2. Run Ablation Suite (using epochs=6, patience=2 for fast and clear ablation comparisons)
    logger.info(">>> Running Ablation Experiments Suite...")
    ablation_experiments = [
        # Modality ablations
        {"name": "Modality: T only", "modalities": "T", "te": True, "ged": True, "w": default_past_w},
        # Architectural ablations
        {"name": "Architecture: Without Graph (no GED)", "modalities": target_modalities, "te": True, "ged": False, "w": default_past_w},
        {"name": "Architecture: Without TE Attention (no TE)", "modalities": target_modalities, "te": False, "ged": True, "w": default_past_w},
        # Context window ablations
        {"name": "Context Window: w=0", "modalities": target_modalities, "te": True, "ged": True, "w": 0},
        {"name": "Context Window: w=2", "modalities": target_modalities, "te": True, "ged": True, "w": 2},
        {"name": "Context Window: w=6", "modalities": target_modalities, "te": True, "ged": True, "w": 6},
    ]
    if target_modalities == "T+A+V":
        ablation_experiments.insert(1, {"name": "Modality: T+A", "modalities": "T+A", "te": True, "ged": True, "w": default_past_w})

    all_ablation_results = [full_res]

    for exp in ablation_experiments:
        logger.info(f">> Running Ablation: {exp['name']}...")
        _, res, _ = train_single_run(
            config=config,
            config_path=config_path,
            modalities=exp["modalities"],
            use_te_attention=exp["te"],
            use_dialogue_graph=exp["ged"],
            past_window=exp["w"],
            future_window=1,
            save_checkpoint_name=None,
            epochs=6,
            patience=2,
        )
        res["ablation_name"] = exp["name"]
        all_ablation_results.append(res)

    df_ablations = pd.DataFrame(all_ablation_results)
    ablation_csv = metrics_dir / "ablation.csv"
    df_ablations.to_csv(ablation_csv, index=False)
    logger.info(f"Ablation results saved to {ablation_csv}:")
    logger.info("\n" + df_ablations[["ablation_name", "modalities", "dev_weighted_f1", "test_weighted_f1", "test_acc"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Limit utterances per split for fast smoke test")
    parser.add_argument("--verify-checkpoint", action="store_true", help="Verify saved best checkpoint reproduces dev metrics")
    parser.add_argument("--retrain", action="store_true", help="Force retraining full model even if checkpoint exists")
    args = parser.parse_args()
    if args.verify_checkpoint:
        verify_best_checkpoint(config_path=args.config, limit=args.limit)
    else:
        run_proposed_and_ablations(config_path=args.config, limit=args.limit, retrain=args.retrain)
