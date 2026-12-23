"""
BERT 注意力矩陣建構工具（First Layer / Last Layer / All Layers / Attention Rollout / Attention Flow）

本模組提供 BERT（bidirectional encoder）專用的注意力矩陣建構功能，
結構平行於 attention_matrices.py（Gemma 專用），
複用其中的共用函數（_average_heads, _normalize_rows 等）。

BERT 的特殊處理：
- 輸入需要 token_type_ids
- 需移除 [CLS] / [SEP] 等特殊 tokens
- 需設定 truncation=True, max_length=512
"""

from __future__ import annotations

from typing import List, Tuple

import torch

from .attention_matrices import (
    _average_heads,
    _compute_attention_flow,
    _compute_attention_rollout,
    _filter_special_tokens,
)


def _prepare_bert_inputs(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], torch.device]:
    """準備 BERT 模型輸入與特殊 token mask。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        (input_ids, token_type_ids, special_tokens_mask, device)
    """
    encoding = tokenizer(
        prompt,
        return_tensors="pt",
        return_special_tokens_mask=True,
        add_special_tokens=True,
        truncation=True,
        max_length=512,
    )
    input_ids = encoding["input_ids"]
    token_type_ids = encoding.get("token_type_ids", torch.zeros_like(input_ids))
    special_tokens_mask = encoding["special_tokens_mask"][0].tolist()

    if hasattr(model, "device"):
        device = model.device
    else:
        device = next(model.parameters()).device

    return (
        input_ids.to(device),
        token_type_ids.to(device),
        special_tokens_mask,
        device,
    )


def _extract_bert_attentions(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    token_type_ids: torch.Tensor,
) -> List[torch.Tensor]:
    """從 BERT 模型輸出取得注意力列表。

    Args:
        model: BERT 模型。
        input_ids: 模型輸入。
        token_type_ids: Token type IDs。

    Returns:
        attentions list，每層形狀為 (batch, heads, seq, seq)
    """
    model.eval()
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            output_attentions=True,
        )
        attentions = outputs.attentions

    if attentions is None:
        raise ValueError(
            "BERT 模型未回傳注意力權重。請確保載入模型時設定了 "
            "`attn_implementation='eager'`"
        )

    return list(attentions)


def build_bert_attention_first_layer(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 BERT 第一層注意力建立注意力矩陣。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        形狀為 [num_bert_tokens, num_bert_tokens] 的注意力矩陣（已移除特殊 tokens）
    """
    input_ids, token_type_ids, special_tokens_mask, _ = _prepare_bert_inputs(
        model, tokenizer, prompt
    )
    attentions = _extract_bert_attentions(model, input_ids, token_type_ids)

    first_layer_attention = attentions[0]
    avg_attention = _average_heads(first_layer_attention)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_bert_attention_last_layer(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 BERT 最後一層注意力建立注意力矩陣。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        形狀為 [num_bert_tokens, num_bert_tokens] 的注意力矩陣（已移除特殊 tokens）
    """
    input_ids, token_type_ids, special_tokens_mask, _ = _prepare_bert_inputs(
        model, tokenizer, prompt
    )
    attentions = _extract_bert_attentions(model, input_ids, token_type_ids)

    last_layer_attention = attentions[-1]
    avg_attention = _average_heads(last_layer_attention)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_bert_attention_all_layers(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """全層全頭平均 BERT 注意力矩陣。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        形狀為 [num_bert_tokens, num_bert_tokens] 的注意力矩陣（已移除特殊 tokens）
    """
    input_ids, token_type_ids, special_tokens_mask, _ = _prepare_bert_inputs(
        model, tokenizer, prompt
    )
    attentions = _extract_bert_attentions(model, input_ids, token_type_ids)

    layer_averages = [_average_heads(layer_attn) for layer_attn in attentions]
    avg_attention = torch.stack(layer_averages, dim=0).mean(dim=0)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_bert_attention_rollout(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 BERT 注意力建立 Attention Rollout 矩陣。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        形狀為 [num_bert_tokens, num_bert_tokens] 的 rollout 矩陣（已移除特殊 tokens）
    """
    input_ids, token_type_ids, special_tokens_mask, _ = _prepare_bert_inputs(
        model, tokenizer, prompt
    )
    attentions = _extract_bert_attentions(model, input_ids, token_type_ids)

    rollout = _compute_attention_rollout(attentions)
    rollout = _filter_special_tokens(rollout, special_tokens_mask)

    return rollout.cpu()


def build_bert_attention_flow(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 BERT 注意力建立 Attention Flow 矩陣。

    Args:
        model: BERT 模型。
        tokenizer: BERT tokenizer。
        prompt: 輸入文字。

    Returns:
        形狀為 [num_bert_tokens, num_bert_tokens] 的 flow 矩陣（已移除特殊 tokens）
    """
    input_ids, token_type_ids, special_tokens_mask, _ = _prepare_bert_inputs(
        model, tokenizer, prompt
    )
    attentions = _extract_bert_attentions(model, input_ids, token_type_ids)

    flow = _compute_attention_flow(attentions)
    flow = _filter_special_tokens(flow, special_tokens_mask)

    return flow.cpu()
