"""
BERT-to-Gemma Token 對齊與注意力矩陣重映射

本模組提供：
1. 從 tokenizer 提取非特殊 token 的字符範圍（char spans）
2. 基於字符重疊建立對齊權重矩陣
3. 將來源空間的注意力矩陣重映射到目標空間
4. 整合入口：從 BERT 注意力矩陣產生 Gemma 空間的注意力矩陣
"""

from __future__ import annotations

from typing import List, Tuple

import torch

from .attention_matrices import _normalize_rows
from .bert_attention_matrices import (
    build_bert_attention_all_layers,
    build_bert_attention_first_layer,
    build_bert_attention_flow,
    build_bert_attention_last_layer,
    build_bert_attention_rollout,
)


def _build_char_spans(tokenizer, prompt: str) -> List[Tuple[int, int]]:
    """提取非特殊 token 的字符範圍。

    Args:
        tokenizer: HuggingFace tokenizer（需支援 return_offsets_mapping）。
        prompt: 輸入文字。

    Returns:
        非特殊 token 的 (char_start, char_end) 列表。
    """
    encoding = tokenizer(
        prompt,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        add_special_tokens=True,
    )
    offsets = encoding["offset_mapping"]
    special_mask = encoding["special_tokens_mask"]

    # 處理 return_tensors="pt" 或原生 list 的情況
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if hasattr(special_mask, "tolist"):
        special_mask = special_mask.tolist()

    # 若有 batch 維度（list of list），取第一個
    if offsets and isinstance(offsets[0], list):
        offsets = offsets[0]
        special_mask = special_mask[0]

    spans: List[Tuple[int, int]] = []
    for (start, end), is_special in zip(offsets, special_mask):
        if int(is_special) == 0:
            spans.append((int(start), int(end)))
    return spans


def _build_alignment_matrix(
    source_spans: List[Tuple[int, int]],
    target_spans: List[Tuple[int, int]],
) -> torch.Tensor:
    """基於字符重疊建立對齊權重矩陣。

    對每個 target token t 和 source token s：
        overlap = min(t_end, s_end) - max(t_start, s_start)
        A[t, s] = max(0, overlap)
    每行 row-normalize。

    Args:
        source_spans: 來源 tokenizer 的 char spans（例如 BERT）。
        target_spans: 目標 tokenizer 的 char spans（例如 Gemma）。

    Returns:
        形狀為 [num_target, num_source] 的對齊矩陣，每行和 ≈ 1。
    """
    num_target = len(target_spans)
    num_source = len(source_spans)
    alignment = torch.zeros(num_target, num_source, dtype=torch.float32)

    for t_idx, (t_start, t_end) in enumerate(target_spans):
        for s_idx, (s_start, s_end) in enumerate(source_spans):
            overlap = min(t_end, s_end) - max(t_start, s_start)
            if overlap > 0:
                alignment[t_idx, s_idx] = float(overlap)

    return _normalize_rows(alignment)


def _remap_attention_matrix(
    source_matrix: torch.Tensor,
    alignment: torch.Tensor,
) -> torch.Tensor:
    """將來源空間的注意力矩陣重映射到目標空間。

    公式：result = normalize_rows(A @ B @ A^T)

    Args:
        source_matrix: 來源空間注意力矩陣 [num_source, num_source]。
        alignment: 對齊矩陣 [num_target, num_source]。

    Returns:
        目標空間注意力矩陣 [num_target, num_target]，已 row-normalize。
    """
    result = alignment @ source_matrix @ alignment.T
    return _normalize_rows(result)


_BERT_ATTENTION_BUILDERS = {
    "bert_first_layer": build_bert_attention_first_layer,
    "bert_last_layer": build_bert_attention_last_layer,
    "bert_all_layers": build_bert_attention_all_layers,
    "bert_rollout": build_bert_attention_rollout,
    "bert_flow": build_bert_attention_flow,
}


def build_bert_to_gemma_attention_matrix(
    bert_model: torch.nn.Module,
    bert_tokenizer,
    gemma_tokenizer,
    prompt: str,
    attention_type: str = "bert_all_layers",
) -> torch.Tensor:
    """整合入口：建立 BERT 注意力矩陣並重映射到 Gemma token 空間。

    Args:
        bert_model: BERT 模型（需設定 attn_implementation='eager'）。
        bert_tokenizer: BERT tokenizer。
        gemma_tokenizer: Gemma tokenizer。
        prompt: 輸入文字。
        attention_type: 注意力矩陣類型，可選：
            "bert_first_layer", "bert_last_layer", "bert_all_layers", "bert_rollout", "bert_flow"

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的注意力矩陣。
    """
    builder = _BERT_ATTENTION_BUILDERS.get(attention_type)
    if builder is None:
        raise ValueError(
            f"不支援的 attention_type: '{attention_type}'。"
            f"可選值: {set(_BERT_ATTENTION_BUILDERS.keys())}"
        )

    # 1. 建立 BERT 空間的注意力矩陣
    bert_attention = builder(bert_model, bert_tokenizer, prompt)

    # 2. 提取兩個 tokenizer 的 char spans
    bert_spans = _build_char_spans(bert_tokenizer, prompt)
    gemma_spans = _build_char_spans(gemma_tokenizer, prompt)

    # 3. 建立對齊矩陣並重映射
    alignment = _build_alignment_matrix(
        source_spans=bert_spans,
        target_spans=gemma_spans,
    )
    gemma_attention = _remap_attention_matrix(bert_attention, alignment)

    return gemma_attention
