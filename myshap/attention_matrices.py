"""
注意力矩陣建構工具（First Layer / Last Layer / All Layers / Attention Rollout / Attention Flow）

本模組提供：
1. 從模型 attention 取得最後一層平均注意力矩陣
2. 全層全頭平均注意力矩陣
3. Attention Rollout 矩陣建構
4. Attention Flow 矩陣建構

設計目的：讓注意力矩陣計算邏輯集中管理，便於實驗與維護。
"""

from __future__ import annotations

from typing import List, Tuple
import torch


def _prepare_inputs(model: torch.nn.Module, tokenizer, prompt: str) -> Tuple[torch.Tensor, List[int], torch.device]:
    """準備模型輸入與特殊 token mask。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字。

    Returns:
        (input_ids, special_tokens_mask, device)
    """
    encoding = tokenizer(
        prompt,
        return_tensors="pt",
        return_special_tokens_mask=True,
        add_special_tokens=True,
    )
    input_ids = encoding["input_ids"]
    special_tokens_mask = encoding["special_tokens_mask"][0].tolist()

    if hasattr(model, "device"):
        device = model.device
    else:
        device = next(model.parameters()).device

    return input_ids.to(device), special_tokens_mask, device


def _extract_attentions(model: torch.nn.Module, input_ids: torch.Tensor) -> List[torch.Tensor]:
    """從模型輸出取得注意力列表。

    Args:
        model: 目標 LLM 模型。
        input_ids: 模型輸入。

    Returns:
        attentions list，每層形狀為 (batch, heads, seq, seq)
    """
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_attentions=True)
        attentions = outputs.attentions

    if attentions is None:
        raise ValueError(
            "模型未回傳注意力權重。請確保載入模型時設定了 "
            "`attn_implementation='eager'`"
        )

    return list(attentions)


def _average_heads(attention: torch.Tensor) -> torch.Tensor:
    """平均多頭注意力為單一矩陣。

    Args:
        attention: (batch, heads, seq, seq)

    Returns:
        (seq, seq) 注意力矩陣
    """
    return attention.mean(dim=1).squeeze(0)


def _normalize_rows(matrix: torch.Tensor) -> torch.Tensor:
    """將矩陣按 row 正規化，保持row=1。

    Args:
        matrix: (seq, seq)

    Returns:
        row-normalized 矩陣
    """
    row_sum = matrix.sum(dim=-1, keepdim=True)
    return matrix / row_sum.clamp_min(1e-12)


def _add_residual(matrix: torch.Tensor) -> torch.Tensor:
    """加入殘差連結（identity）。

    Args:
        matrix: (seq, seq)

    Returns:
        matrix + I
    """
    seq_len = matrix.size(0)
    eye = torch.eye(seq_len, device=matrix.device, dtype=matrix.dtype)
    return matrix + eye


def _filter_special_tokens(matrix: torch.Tensor, special_tokens_mask: List[int]) -> torch.Tensor:
    """移除特殊 token 對應的 row/col。

    Args:
        matrix: (seq, seq)
        special_tokens_mask: 0/1 mask

    Returns:
        過濾後矩陣
    """
    keep_indices = [idx for idx, is_special in enumerate(special_tokens_mask) if int(is_special) == 0]
    if not keep_indices:
        return matrix
    index_tensor = torch.tensor(keep_indices, device=matrix.device)
    return matrix.index_select(0, index_tensor).index_select(1, index_tensor)


def _compute_attention_rollout(attentions: List[torch.Tensor]) -> torch.Tensor:
    """使用 attention rollout 計算關聯矩陣。

    Args:
        attentions: 每層注意力列表 (batch, heads, seq, seq)

    Returns:
        (seq, seq) rollout 矩陣
    """
    if not attentions:
        raise ValueError("attentions 不可為空")

    rollout_mats: List[torch.Tensor] = []
    for layer_attn in attentions:
        avg_attn = _average_heads(layer_attn)
        avg_attn = _add_residual(avg_attn) * 0.5
        avg_attn = _normalize_rows(avg_attn)
        rollout_mats.append(avg_attn)

    joint = rollout_mats[0]
    for mat in rollout_mats[1:]:
        joint = mat @ joint

    return joint


def _compute_attention_flow(attentions: List[torch.Tensor]) -> torch.Tensor:
    """使用 attention flow 計算關聯矩陣。

    注意：此處的「flow」不是論文的圖論版 Attention Flow（將多層注意力建成
    flow network，然後用 max-flow / min-cut 等方法計算 token influence）。

    這裡的實作屬於「跨層傳播 (propagation) / 連乘」類型：
    - 每層先 head 平均
    - 加入 residual (identity)
    - 做 row-normalize（視為 row-stochastic 的轉移矩陣）
    - 再跨層做矩陣連乘並在每步再正規化

    因此它更接近 rollout 的一種變體（diffusion / propagation），用於取得「跨層累積後的
    有效注意力」；在 decoder-only / causal LLM 中，其解讀仍是「後面 token 對過去 token 的
    依賴分佈」，但不等同於圖論 max-flow 的定義。

    Args:
        attentions: 每層注意力列表 (batch, heads, seq, seq)

    Returns:
        (seq, seq) flow 矩陣
    """
    if not attentions:
        raise ValueError("attentions 不可為空")

    flow_mats: List[torch.Tensor] = []
    for layer_attn in attentions:
        avg_attn = _average_heads(layer_attn)
        avg_attn = _add_residual(avg_attn)
        avg_attn = _normalize_rows(avg_attn)
        flow_mats.append(avg_attn)

    joint = flow_mats[0]
    for mat in flow_mats[1:]:
        joint = _normalize_rows(mat @ joint)

    return joint


def build_gemma_attention_first_layer(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 Gemma 第一層注意力建立 Gemma-to-Gemma 注意力矩陣。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字（僅 prompt，不含生成內容）。

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的注意力矩陣
    """
    input_ids, special_tokens_mask, _ = _prepare_inputs(model, tokenizer, prompt)
    attentions = _extract_attentions(model, input_ids)

    first_layer_attention = attentions[0]
    avg_attention = _average_heads(first_layer_attention)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_gemma_attention_last_layer(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 Gemma 最後一層注意力建立 Gemma-to-Gemma 注意力矩陣。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字（僅 prompt，不含生成內容）。

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的注意力矩陣
    """
    input_ids, special_tokens_mask, _ = _prepare_inputs(model, tokenizer, prompt)
    attentions = _extract_attentions(model, input_ids)

    last_layer_attention = attentions[-1]
    avg_attention = _average_heads(last_layer_attention)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_gemma_attention_all_layers(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """全層全頭平均注意力矩陣。

    將所有層的注意力取頭平均後，再跨層平均，得到單一注意力矩陣。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字（僅 prompt，不含生成內容）。

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的注意力矩陣
    """
    input_ids, special_tokens_mask, _ = _prepare_inputs(model, tokenizer, prompt)
    attentions = _extract_attentions(model, input_ids)

    # 每層先 head 平均，再跨層平均
    layer_averages = [_average_heads(layer_attn) for layer_attn in attentions]
    avg_attention = torch.stack(layer_averages, dim=0).mean(dim=0)
    avg_attention = _filter_special_tokens(avg_attention, special_tokens_mask)

    return avg_attention.cpu()


def build_gemma_attention_rollout(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 Gemma 注意力建立 Attention Rollout 矩陣。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字（僅 prompt，不含生成內容）。

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的 rollout 矩陣
    """
    input_ids, special_tokens_mask, _ = _prepare_inputs(model, tokenizer, prompt)
    attentions = _extract_attentions(model, input_ids)

    rollout = _compute_attention_rollout(attentions)
    rollout = _filter_special_tokens(rollout, special_tokens_mask)

    return rollout.cpu()


def build_gemma_attention_flow(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
) -> torch.Tensor:
    """從 Gemma 注意力建立 Attention Flow 矩陣。

    Args:
        model: 目標 LLM 模型。
        tokenizer: 與模型一致的 tokenizer。
        prompt: 輸入文字（僅 prompt，不含生成內容）。

    Returns:
        形狀為 [num_gemma_tokens, num_gemma_tokens] 的 flow 矩陣
    """
    input_ids, special_tokens_mask, _ = _prepare_inputs(model, tokenizer, prompt)
    attentions = _extract_attentions(model, input_ids)

    flow = _compute_attention_flow(attentions)
    flow = _filter_special_tokens(flow, special_tokens_mask)

    return flow.cpu()
