from __future__ import annotations

from typing import List

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from src.utils import get_device, get_logger

logger = get_logger("text_features")


def extract_bert_cls_embeddings(
    texts: List[str],
    model_name: str = "bert-base-uncased",
    max_length: int = 50,
    batch_size: int = 64,
    device_pref: str = "auto",
) -> torch.Tensor:
    """Extract frozen [CLS] embeddings (768-d) from bert-base-uncased."""
    from transformers import AutoModel, AutoTokenizer

    device = get_device(device_pref)
    logger.info(f"Loading tokenizer and model '{model_name}' on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embeddings: List[torch.Tensor] = []
    cleaned = [str(t).strip() if str(t).strip() else "[EMPTY]" for t in texts]

    with torch.inference_mode():
        for i in tqdm(range(0, len(cleaned), batch_size), desc="BERT [CLS]"):
            batch_texts = cleaned[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            cls_emb = out.last_hidden_state[:, 0, :].cpu()
            all_embeddings.append(cls_emb)

    return torch.cat(all_embeddings, dim=0).to(torch.float32)


def extract_text_embeddings(
    texts: List[str],
    target_dim: int = 768,
    seed: int = 42,
    max_length: int = 50,
    batch_size: int = 64,
    use_bert: bool = True,
) -> torch.Tensor:
    """Extract 768-d semantic text features (BERT [CLS] with TF-IDF+SVD fallback)."""
    if use_bert:
        try:
            return extract_bert_cls_embeddings(
                texts=texts,
                model_name="bert-base-uncased",
                max_length=max_length,
                batch_size=batch_size,
            )
        except Exception as e:
            logger.warning(f"BERT extraction failed ({e}); falling back to TF-IDF + TruncatedSVD.")

    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    x_sparse = vec.fit_transform([str(t) for t in texts])
    n_comp = min(target_dim, max(1, x_sparse.shape[1] - 1), max(1, len(texts) - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    feats = svd.fit_transform(x_sparse)
    if feats.shape[1] < target_dim:
        feats = np.pad(feats, ((0, 0), (0, target_dim - feats.shape[1])))
    return torch.tensor(feats, dtype=torch.float32)
