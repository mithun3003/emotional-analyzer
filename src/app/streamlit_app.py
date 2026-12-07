from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

# Ensure repo root is on sys.path when launched via `streamlit run src/app/streamlit_app.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st
import torch

from src.data.dataset import DialogueSample, MELDDialogueDataset, extract_and_cache_features
from src.explain.explain import EmotionExplainer
from src.features.audio_features import _build_smile, extract_mfcc_egemaps_from_wav
from src.summary.report_generator import MANDATORY_DISCLAIMER, generate_therapy_summary_report
from src.summary.timeline import analyze_dialogue_timeline, plot_emotion_timeline
from src.utils import load_config

st.set_page_config(
    page_title="Multimodal Emotion Analyzer (Therapy Support)",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .disclaimer-banner {
        background-color: #fff3cd;
        border-left: 6px solid #ffc107;
        padding: 12px 18px;
        margin-bottom: 16px;
        border-radius: 4px;
        color: #856404;
        font-weight: 500;
    }
    .privacy-badge {
        background-color: #e8f4fd;
        border-left: 6px solid #2196f3;
        padding: 10px 16px;
        margin-bottom: 15px;
        border-radius: 4px;
        color: #0d47a1;
        font-size: 0.9em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_explainer_and_data():
    config_path = "configs/default.yaml"
    config = load_config(config_path)
    ckpt_path = Path(config["outputs"]["checkpoints_dir"]) / "best_model.pt"

    if not ckpt_path.exists():
        st.error(f"Trained checkpoint not found at {ckpt_path}. Please run training first.")
        return None, None, config

    explainer = EmotionExplainer.from_checkpoint(str(ckpt_path), config_path)
    data_splits = extract_and_cache_features(config_path)
    test_ds = MELDDialogueDataset(
        data_splits["test"],
        past_window=config["model"]["past_window"],
        future_window=config["model"]["future_window"],
    )
    return explainer, test_ds, config


def _build_custom_dialogue(
    lines_text: str,
    explainer: EmotionExplainer,
    config: Dict[str, Any],
    uploaded_wav: Any = None,
    wav_target_idx: int = 0,
) -> DialogueSample | None:
    parsed: List[tuple[str, str]] = []
    for raw_line in lines_text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ":" in line:
            spk, txt = line.split(":", 1)
            parsed.append((spk.strip() or "Speaker", txt.strip()))
        else:
            parsed.append((f"Speaker {(len(parsed) % 2) + 1}", line))

    if not parsed:
        return None

    texts = [t for _, t in parsed]
    bert_embs = explainer.encode_texts(texts)
    if bert_embs is None:
        bert_embs = torch.zeros(len(texts), config["model"]["text_dim"], dtype=torch.float32)
    else:
        bert_embs = bert_embs.cpu()

    audio_dim = int(config["model"]["audio_dim"])
    video_dim = int(config["model"]["video_dim"])
    sample_rate = int(config["data"].get("sample_rate", 16000))

    optional_audio_vec: torch.Tensor | None = None
    if uploaded_wav is not None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(uploaded_wav.read())
                tmp_path = Path(tmp.name)
            smile = _build_smile()
            vec = extract_mfcc_egemaps_from_wav(tmp_path, smile=smile, sample_rate=sample_rate, n_mfcc=40)
            tmp_path.unlink(missing_ok=True)
            optional_audio_vec = torch.tensor(vec, dtype=torch.float32)
        except Exception as e:
            st.warning(f"Could not extract audio from uploaded WAV ({e}); falling back to text-only mode.")

    utterances: List[Dict[str, Any]] = []
    for idx, (spk, txt) in enumerate(parsed):
        if optional_audio_vec is not None and idx == wav_target_idx:
            a_vec = optional_audio_vec
            miss_a = False
        else:
            a_vec = torch.zeros(audio_dim, dtype=torch.float32)
            miss_a = True

        utterances.append({
            "dialogue_id": 9999,
            "utterance_id": idx,
            "text": bert_embs[idx],
            "audio": a_vec,
            "video": torch.zeros(video_dim, dtype=torch.float32),
            "missing_audio": miss_a,
            "missing_video": True,
            "speaker": spk,
            "emotion": "unknown",
            "emotion_idx": 4,
            "utterance": txt,
        })

    return DialogueSample(
        dialogue_id=9999,
        utterances=utterances,
        past_window=config["model"]["past_window"],
        future_window=config["model"]["future_window"],
    )


def main():
    st.title("🧠 Interpretable Multimodal Emotion Analyzer")
    st.subheader("Conversational Affect Progression for Reflective Therapy Decision-Support")

    st.markdown(
        f"""
        <div class="disclaimer-banner">
            ⚠️ <strong>DECISION-SUPPORT NOTICE ONLY</strong>: {MANDATORY_DISCLAIMER}
            This tool does <strong>NOT</strong> provide diagnoses, medical claims, or autonomous clinical decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="privacy-badge">
            🔒 <strong>Privacy Assurance</strong>: All text and audio features are processed locally on this machine.
            No dialogue transcripts or recordings are uploaded to external APIs or stored persistently by default.
        </div>
        """,
        unsafe_allow_html=True,
    )

    explainer, test_ds, config = load_explainer_and_data()
    if explainer is None or test_ds is None:
        st.stop()

    st.sidebar.header("Input Source")
    input_mode = st.sidebar.radio(
        "Choose input mode",
        ["MELD Test Dialogue", "Custom Transcript (+ optional WAV)"],
    )

    dialogue: DialogueSample | None = None
    has_ground_truth = True

    if input_mode == "MELD Test Dialogue":
        selected_dia_idx = st.sidebar.selectbox(
            "Select MELD Test Dialogue",
            range(len(test_ds)),
            format_func=lambda i: f"Dialogue #{test_ds[i].dialogue_id} ({test_ds[i].num_utterances} utterances)",
        )
        dialogue = test_ds[selected_dia_idx]
    else:
        has_ground_truth = False
        default_text = (
            "Participant: Honestly, this week felt exhausting at work.\n"
            "Supporter: That sounds heavy. What felt most draining about it?\n"
            "Participant: Everyone kept piling deadlines on me and I couldn't catch a break.\n"
            "Participant: Talking it through right now helps a bit though."
        )
        custom_lines = st.sidebar.text_area("Conversation turns (`Speaker: text`)", value=default_text, height=160)
        uploaded_wav = st.sidebar.file_uploader("Optional WAV audio for an utterance", type=["wav"])
        wav_target_idx = 0
        if uploaded_wav is not None:
            num_lines = max(1, len([ln for ln in custom_lines.splitlines() if ln.strip()]))
            wav_target_idx = int(
                st.sidebar.number_input("Utterance index for uploaded WAV", min_value=0, max_value=num_lines - 1, value=0)
            )
        dialogue = _build_custom_dialogue(custom_lines, explainer, config, uploaded_wav, wav_target_idx)
        if dialogue is None:
            st.warning("Enter at least one utterance in the sidebar to analyze.")
            st.stop()

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Dialogue ID**: #{dialogue.dialogue_id}")
    st.sidebar.markdown(f"**Utterance Count**: {dialogue.num_utterances}")
    st.sidebar.markdown(f"**Unique Speakers**: {len(set(dialogue.speakers))}")
    missing_a_cnt = int(dialogue.missing_audio.sum().item())
    st.sidebar.markdown(f"**Audio Available**: {dialogue.num_utterances - missing_a_cnt}/{dialogue.num_utterances} turns")
    st.sidebar.markdown("**Video Modality**: Masked / Text+Audio mode")

    with st.spinner("Computing multimodal predictions and attributions..."):
        explanations: List[Dict[str, Any]] = []
        predictions: List[str] = []
        confidences: List[float] = []
        for i in range(dialogue.num_utterances):
            exp = explainer.explain_utterance(dialogue, i)
            explanations.append(exp)
            predictions.append(exp["predicted_emotion"])
            confidences.append(exp["confidence"])

        timeline_data = analyze_dialogue_timeline(dialogue, predictions, confidences)

    tab1, tab2, tab3 = st.tabs([
        "💬 Dialogue & Attributions",
        "📈 Emotion Progression & Timeline",
        "📄 Therapy-Support Summary Report",
    ])

    with tab1:
        st.markdown("### Utterance Sequence & Predictions")
        table_rows = []
        for i, exp in enumerate(explanations):
            row: Dict[str, Any] = {
                "Index": i,
                "Speaker": exp["speaker"],
                "Utterance": exp["text"],
                "Predicted Emotion": exp["predicted_emotion"].capitalize(),
                "Confidence": f"{exp['confidence']:.1%}",
                "Audio": "Present" if not bool(dialogue.missing_audio[i].item()) else "Masked (Text-only)",
            }
            if has_ground_truth:
                true_label = dialogue.emotions[i]
                row["True Label"] = true_label.capitalize()
                row["Match"] = "✅" if exp["predicted_emotion"] == true_label else "❌"
            table_rows.append(row)

        st.dataframe(pd.DataFrame(table_rows), width="stretch")

        selected_utt_idx = st.selectbox(
            "Select an utterance for detailed attribution inspection:",
            range(dialogue.num_utterances),
            format_func=lambda i: f"#{i} - {dialogue.speakers[i]}: \"{dialogue.texts[i][:55]}{'...' if len(dialogue.texts[i]) > 55 else ''}\"",
        )

        selected_exp = explanations[selected_utt_idx]
        st.markdown("---")
        st.markdown(f"#### 🔍 Deep Attribution Analysis for Utterance #{selected_utt_idx}")
        st.info(selected_exp["explanation_text"])

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 1. Modality Cue Contributions")
            mod_data = pd.DataFrame([
                {"Modality": "Text", "Percentage": selected_exp["modality_attribution"]["text_percent"]},
                {"Modality": "Audio", "Percentage": selected_exp["modality_attribution"]["audio_percent"]},
                {"Modality": "Video", "Percentage": selected_exp["modality_attribution"]["video_percent"]},
            ])
            chart = (
                alt.Chart(mod_data)
                .mark_bar()
                .encode(
                    x=alt.X("Percentage:Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Modality:N", sort=["Text", "Audio", "Video"]),
                    color=alt.Color("Modality:N", scale=alt.Scale(scheme="category10")),
                )
                .properties(height=210)
            )
            st.altair_chart(chart, width="stretch")

        with col2:
            st.markdown("##### 2. Key Lexical Tokens (Leave-One-Out)")
            token_data = pd.DataFrame(selected_exp["token_attribution"])
            if not token_data.empty:
                t_chart = (
                    alt.Chart(token_data)
                    .mark_bar(color="#ff7f0e")
                    .encode(
                        x="importance_score:Q",
                        y=alt.Y("word:N", sort="-x"),
                    )
                    .properties(height=210)
                )
                st.altair_chart(t_chart, width="stretch")
            else:
                st.write("No lexical tokens identified.")

        with col3:
            st.markdown("##### 3. Influential Context Utterances")
            ctx_list = [c for c in selected_exp["context_influences"] if not c["is_self"]][:4]
            if ctx_list:
                for ctx in ctx_list:
                    st.markdown(
                        f"- **#{ctx['source_utterance_idx']} ({ctx['source_speaker']})** "
                        f"[{ctx['relation_type'].split()[0]}]: weight `{ctx['attention_weight']:.3f}` — "
                        f"*\"{ctx['source_text'][:45]}{'...' if len(ctx['source_text']) > 45 else ''}\"*"
                    )
            else:
                st.write("No prior conversational context influence.")

    with tab2:
        st.markdown("### Conversational Emotion Progression Timeline")
        timeline_img_path = Path(config["outputs"]["figures_dir"]) / f"temp_timeline_{dialogue.dialogue_id}.png"
        plot_emotion_timeline(timeline_data, timeline_img_path)
        st.image(str(timeline_img_path), width="stretch")

        st.markdown("#### Detected Emotion Shifts")
        if timeline_data["emotion_shifts"]:
            st.dataframe(pd.DataFrame(timeline_data["emotion_shifts"]), width="stretch")
        else:
            st.write("No speaker emotion shifts detected in this dialogue.")

    with tab3:
        st.markdown("### Therapy-Support Summary Report")
        report = generate_therapy_summary_report(dialogue, explainer, output_dir="outputs/reports")

        st.markdown("**Dominant Emotions per Speaker:**")
        spk_items = list(report["speaker_dynamics"].items())
        cols = st.columns(min(4, max(1, len(spk_items))))
        for idx, (spk, stats) in enumerate(spk_items):
            with cols[idx % len(cols)]:
                st.metric(
                    label=spk,
                    value=stats["dominant_emotion"].capitalize(),
                    delta=f"{stats['avg_confidence']:.1%} avg conf",
                )

        st.markdown("---")
        report_md_path = Path(f"outputs/reports/dialogue_{dialogue.dialogue_id}_report.md")
        if report_md_path.exists():
            md_content = report_md_path.read_text(encoding="utf-8")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="📥 Download Summary Report (Markdown)",
                    data=md_content,
                    file_name=f"therapy_support_report_dialogue_{dialogue.dialogue_id}.md",
                    mime="text/markdown",
                )
            with dl_col2:
                st.download_button(
                    label="📥 Download Structured Report (JSON)",
                    data=json.dumps(report, indent=2),
                    file_name=f"therapy_support_report_dialogue_{dialogue.dialogue_id}.json",
                    mime="application/json",
                )
            with st.expander("Preview Generated Therapy-Support Report", expanded=True):
                st.markdown(md_content)


if __name__ == "__main__":
    main()
