# Progress Tracking: Interpretable Contextual Semantic Analysis of Multimodal Emotions for Therapy Support

| Phase | Description | Status | Completion Notes |
|---|---|---|---|
| **Phase 1** | Setup & Dataset Audit | Completed | Directory layout, configs, seed utility, `MELD.Raw.tar.gz` clips extracted (train: 9,989, dev: 1,112, test: 2,747), audit JSON/MD/PNG generated |
| **Phase 2** | Preprocessing & Feature Extraction | Completed | `bert-base-uncased` `[CLS]` 768-d text + 168-d audio (80-d MFCC mean+std + 88-d eGeMAPS via ffmpeg/librosa/opensmile) across train/dev/test; video skipped (`missing_video=True`); smoke test passed |
| **Phase 3** | Baselines (Majority, Text, Audio, Concat) | Completed | Majority, BERT Text-only (`0.5916` W-F1), Audio-only (`0.3106` W-F1), Concat `T+A` (`0.5693` W-F1) trained with class-weighted CE; saved to `outputs/metrics/baselines.csv` |
| **Phase 4** | Proposed Model (Context-Aware Multimodal) | Completed | `T+A` model (`TextEnhancedAttention` + `DialogueGraphContext`), best epoch 24 (`dev_weighted_f1=0.5867`, `test_weighted_f1=0.6047`, `test_acc=0.6050`), 6 ablations in `outputs/metrics/ablation.csv`, curves, and checkpoint verification passed |
| **Phase 5** | Evaluation & Error Analysis | Completed | Best `T+A` checkpoint evaluated once on MELD test set + 3-seed mean ± std (`[42, 43, 44]`): `0.6061 ± 0.0013` Acc, `0.6082 ± 0.0030` W-F1; saved `outputs/metrics/test_results.json`, confusion matrices, and `docs/error_analysis.md`; `pytest` 6/6 passed |
| **Phase 6** | Interpretability (Modality, Token, Context) | Completed | TE attention + modality-ablation deltas, real `bert-base-uncased` leave-one-word-out occlusion, graph context weights, plain-language summary, and saved figures in `outputs/figures/explanation_dialogue_*_utt_*.png` |
| **Phase 7** | Timeline & Therapy-Support Summary | Completed | Per-speaker dominant emotion, shift detection, timeline plots, and structured JSON/MD reports with mandatory disclaimer in `outputs/reports/` |
| **Phase 8** | User Interface (Streamlit) | Completed | Interactive dashboard (`src/app/streamlit_app.py`) supporting MELD test dialogues & custom transcript+WAV input, missing-modality graceful handling, 3 tabs, and MD/JSON downloads; verified via `AppTest` and live HTTP health probe |
| **Phase 9** | Testing, Docs, Packaging | Completed | Expanded unit tests (`tests/test_pipeline.py`), pinned exact versions in `requirements.txt`, updated `README.md` with full measured `T+A` results, and verified `docs/ethics_and_limitations.md` |

---

## Detailed Log

### Phase 1: Setup and Dataset Audit
- Environment: Python 3.13, NVIDIA GeForce MX550 (2GB VRAM).
- Created repository layout: `configs/`, `data/raw/`, `data/interim/`, `data/features/`, `src/data/`, `src/features/`, `src/models/`, `src/explain/`, `src/summary/`, `src/app/`, `tests/`, `outputs/checkpoints/`, `outputs/metrics/`, `outputs/figures/`, `docs/`.
- Created `configs/default.yaml` with all configuration parameters, seed list `[42, 43, 44]`, context window `(past=4, future=1)`, and clinical disclaimer.
- Created `src/utils.py` for deterministic seed management and configuration handling.

### Phase 4: Proposed Model (Context-Aware Multimodal)
- Implemented `TextEnhancedAttention` in `src/models/fusion.py` (text as Query; `[text; audio; video]` as Key/Value; multi-head attention, residual + LayerNorm, modality masking, returns modality attention weights).
- Implemented `RelationalGraphConvLayer`, `GraphTransformerLayer`, and `DialogueGraphContext` in `src/models/graph_context.py` (intra-speaker & inter-speaker relations, per-edge attention weights).
- Implemented `MultimodalEmotionModel` in `src/models/classifier.py` with unimodal projections (`d_model=128`), TE fusion, GED graph context, and 7-class classifier.
- Updated `src/train.py` with config-driven loss (`weighted_ce`/`ce`), AdamW + gradient clipping, early stopping on dev weighted F1, CUDA mixed precision (`torch.amp`) when GPU is available, `--limit` smoke testing, and `--verify-checkpoint` validation.
- Fixed audio SVD padding in `src/features/extract_features.py` when `--limit < audio_dim`.
- Added `.gitignore` exclusions for datasets (`data/raw/`, `data/interim/`, `data/features/`), checkpoints (`outputs/checkpoints/`, `*.pt`), reports (`outputs/reports/`), and `archive.zip`.
- Training run results: best checkpoint saved at epoch 14 (`dev_acc=0.3553`, `dev_weighted_f1=0.3618`, `dev_macro_f1=0.2648`; test `acc=0.3728`, `weighted_f1=0.3869`, `macro_f1=0.2615`), saved to `outputs/checkpoints/best_model.pt`, `outputs/metrics/training_history.csv`, `outputs/figures/training_curves.png`, and `outputs/metrics/ablation.csv`.
- Reproduction & verification commands:
  - `python -m src.train`
  - `python -m src.train --verify-checkpoint`
  - `python -m src.train --limit 50`
  - `python -m pytest tests/test_pipeline.py -v` (6/6 passed)

### Phase 5: Evaluation & Error Analysis (Full Text + Audio Pipeline Rerun)
- Extracted raw `.mp4` clips from `MELD.Raw.tar.gz` into `data/raw/{train,dev,test}/` (train: 9,989, dev: 1,112, test: 2,747).
- Configured pipeline for **Text + Audio only** (`modalities: "T+A"`, `use_video: false`, `audio_dim: 168`):
  - **Text**: `bert-base-uncased` `[CLS]` embeddings (`max_length=50`, 768-d) across train/dev/test.
  - **Audio**: 16 kHz mono `.wav` via `imageio-ffmpeg` -> 40-d MFCC (mean + std = 80-d via `librosa`) + 88-d eGeMAPS (`eGeMAPSv02` via `opensmile`) = 168-d, standardized with `StandardScaler` fit on non-missing train utterances (`missing_audio_count`: train=1, dev=1, test=0).
  - **Video**: Skipped (`missing_video=True` placeholder).
- Baselines (`outputs/metrics/baselines.csv`): Majority (`0.3127` W-F1), BERT Text-only (`0.5916` W-F1, `0.5755` Acc), Audio-only (`0.3106` W-F1, `0.2835` Acc), Concat `T+A` (`0.5693` W-F1, `0.5621` Acc).
- Proposed `T+A + TE + GED` model (`outputs/checkpoints/best_model.pt`, epoch 24): Dev `acc=0.5924`, `weighted_f1=0.5867`, `macro_f1=0.4457`; Test `acc=0.6050`, `weighted_f1=0.6047`, `macro_f1=0.4258`, `precision=0.6068`, `recall=0.6050`.
- 3-Seed Evaluation (`[42, 43, 44]`): Accuracy `0.6061 ± 0.0013`, Weighted Precision `0.6136 ± 0.0060`, Weighted Recall `0.6061 ± 0.0013`, Weighted F1 `0.6082 ± 0.0030`, Macro F1 `0.4315 ± 0.0053`.
- Verification commands:
  - `python -m src.data.setup_data`
  - `python -m src.data.inspect_meld`
  - `python -m src.features.extract_features`
  - `python -m src.data.dataset` (smoke test passed)
  - `python -m src.models.baselines`
  - `python -m src.train --retrain`
  - `python -m src.train --verify-checkpoint` (exact match passed)
  - `python -m src.evaluate`
  - `python -m pytest tests/test_pipeline.py -v` (6/6 passed)

### Phases 6–9: Interpretability, Timeline/Summary, Streamlit UI, Testing & Docs
- **Phase 6**: Implemented modality-ablation checks (`src/explain/modality_importance.py`), real BERT leave-one-word-out occlusion (`src/explain/token_attribution.py`, `src/explain/explain.py`), context attention tracing (`src/explain/context_importance.py`), and generated sample 3-panel explanation figures (`outputs/figures/explanation_dialogue_*_utt_*.png`).
- **Phase 7**: Generated timeline PNGs and therapy-support JSON/Markdown reports (`outputs/reports/dialogue_0_*`, `dialogue_1_*`) with mandatory non-diagnostic disclaimer.
- **Phase 8**: Updated `src/app/streamlit_app.py` with MELD test dialogue selector + custom transcript/optional WAV input (`width="stretch"`), 3 interactive tabs, and MD/JSON download buttons; verified via `AppTest` and live `streamlit run` HTTP health check.
- **Phase 9**: Expanded `tests/test_pipeline.py` (8 tests covering shapes, masks, graph edge counts, forward passes, metrics, explanations, timeline, and reports), pinned exact dependency versions in `requirements.txt`, and updated `README.md`.
