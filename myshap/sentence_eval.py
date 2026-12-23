"""句子層級 Shapley 值計算

提供兩層階層式 SHAP 的句子級計算：
1. explain_sentence_level — 計算每個句子的 Shapley value
2. combine_sentence_and_token_shap — 將句子級與 token 級 SHAP 合併
"""

import logging
import math
import random
from itertools import combinations
from typing import Any, Callable, Dict, List, Set, Tuple

import torch

from .eval_utils import compute_background_tokens, normalize_value_output

logger = logging.getLogger(__name__)


def _build_sentence_mask(
    visible_sent_indices: Set[int],
    all_sentence_data: List[Dict[str, Any]],
    *,
    num_tokens: int,
    background_tokens: Set[int],
    input_ids: torch.Tensor,
    special_tokens_mask: List[int],
    subword_to_input_idx: Dict[int, int],
) -> torch.Tensor:
    """根據可見句子集合建立完整 attention mask。

    Args:
        visible_sent_indices: 可見句子的索引集合
        all_sentence_data: 所有句子的資料
        num_tokens: 總 subword token 數量
        background_tokens: 不屬於任何句子的背景 token 集合
        input_ids: 完整的 input_ids
        special_tokens_mask: 特殊 token 的 mask
        subword_to_input_idx: Gemma subword 索引到 input_ids 位置的映射

    Returns:
        完整長度的 attention mask tensor
    """
    sub_mask = torch.zeros(num_tokens, dtype=torch.long)

    # 背景 token 永遠可見
    visible = set(background_tokens)
    for sent_data in all_sentence_data:
        if sent_data["sent_idx"] in visible_sent_indices:
            visible.update(sent_data["sentence_gemma_tokens"])

    if visible:
        sub_mask[list(visible)] = 1

    # 展開到 full input_ids 長度
    special_mask_t = torch.tensor(special_tokens_mask, dtype=torch.long)
    full_mask = special_mask_t.clone()
    for sub_idx, input_pos in subword_to_input_idx.items():
        full_mask[input_pos] = sub_mask[sub_idx]

    return full_mask


def _compute_exact_shapley(
    n_sentences: int,
    coalition_values: Dict[frozenset, float],
) -> Dict[int, float]:
    """用標準 Shapley 公式精確計算句子級 Shapley value。

    Shapley(i) = Σ_{S ⊆ N\\{i}} [|S|!(n-|S|-1)!/n!] × [v(S∪{i}) - v(S)]

    Args:
        n_sentences: 句子總數
        coalition_values: {frozenset(句子索引集合): 價值}

    Returns:
        {sent_idx: shapley_value}
    """
    all_indices = set(range(n_sentences))
    factorial_n = math.factorial(n_sentences)
    # 預先計算每個 subset size 的權重，避免在句子迴圈中重複計算
    size_weights = {
        size: math.factorial(size) * math.factorial(n_sentences - size - 1) / factorial_n
        for size in range(n_sentences)
    }
    result: Dict[int, float] = {}

    for i in range(n_sentences):
        others = sorted(all_indices - {i})
        shapley_sum = 0.0
        for size in range(len(others) + 1):
            weight = size_weights[size]
            for subset in combinations(others, size):
                s_set = frozenset(subset)
                s_with_i = s_set | {i}
                marginal = coalition_values[s_with_i] - coalition_values[s_set]
                shapley_sum += weight * marginal
        result[i] = shapley_sum

    return result


def _compute_permutation_shapley(
    n_sentences: int,
    coalition_values: Dict[frozenset, float],
    perms: List[List[int]],
) -> Dict[int, float]:
    """用排列抽樣近似 Shapley value。

    使用預先生成的排列計算每個句子加入時的邊際貢獻，取平均。

    Args:
        n_sentences: 句子總數
        coalition_values: {frozenset(句子索引集合): 價值}
        perms: 預先生成的排列列表（與收集 coalition 時使用的同一組）

    Returns:
        {sent_idx: shapley_value}
    """
    totals: Dict[int, float] = {i: 0.0 for i in range(n_sentences)}

    for perm in perms:
        current = frozenset()
        for sent_idx in perm:
            with_sent = current | {sent_idx}
            marginal = coalition_values[with_sent] - coalition_values[current]
            totals[sent_idx] += marginal
            current = with_sent

    num_samples = len(perms)
    return {i: totals[i] / num_samples for i in range(n_sentences)}


def explain_sentence_level(
    *,
    value_func: Callable[[torch.Tensor, torch.Tensor], Any],
    combo_batch_size: int,
    all_sentence_data: List[Dict[str, Any]],
    input_ids: torch.Tensor,
    special_tokens_mask: List[int],
    num_tokens: int,
    subword_to_input_idx: Dict[int, int],
    max_exact_sentences: int = 10,
    num_samples: int = 200,
) -> Dict[int, float]:
    """計算句子層級的 Shapley value。

    將每個句子視為一個玩家，計算其在所有句子子集中的邊際貢獻。
    N ≤ max_exact_sentences 時使用精確公式，否則使用排列抽樣。

    Args:
        value_func: 價值函數，接收 (input_ids, attention_mask) 並回傳分數
        combo_batch_size: 批次評估大小
        all_sentence_data: 所有句子的資料
        input_ids: 完整的 input_ids
        special_tokens_mask: 特殊 token 的 mask
        num_tokens: 總 subword token 數量
        subword_to_input_idx: Gemma subword 索引到 input_ids 位置的映射
        max_exact_sentences: 超過此數量改用排列抽樣
        num_samples: 排列抽樣的樣本數

    Returns:
        {sent_idx: shapley_value}
    """
    n_sentences = len(all_sentence_data)
    if n_sentences <= 1:
        logger.warning("[MySHAP] 句子數 ≤ 1，跳過句子級 SHAP")
        return {0: 1.0} if n_sentences == 1 else {}

    # 找出背景 tokens
    background_tokens = compute_background_tokens(all_sentence_data, num_tokens)

    # 共用 mask 建構參數
    mask_kwargs = dict(
        num_tokens=num_tokens,
        background_tokens=background_tokens,
        input_ids=input_ids,
        special_tokens_mask=special_tokens_mask,
        subword_to_input_idx=subword_to_input_idx,
    )

    # 收集所有需要的句子子集
    use_exact = n_sentences <= max_exact_sentences
    if use_exact:
        # 枚舉所有 2^N 子集
        all_coalitions: List[frozenset] = []
        for size in range(n_sentences + 1):
            for subset in combinations(range(n_sentences), size):
                all_coalitions.append(frozenset(subset))
        logger.info(
            "[MySHAP] 句子級精確 Shapley：%d 個句子，%d 個子集",
            n_sentences, len(all_coalitions),
        )
    else:
        # 排列抽樣：收集所有排列中出現的前綴子集
        perms: List[List[int]] = []
        coalition_set: Set[frozenset] = set()
        coalition_set.add(frozenset())  # 空集
        indices = list(range(n_sentences))
        for _ in range(num_samples):
            perm = indices.copy()
            random.shuffle(perm)
            perms.append(perm)
            current: frozenset = frozenset()
            for sent_idx in perm:
                current = current | {sent_idx}
                coalition_set.add(current)
        all_coalitions = list(coalition_set)
        logger.info(
            "[MySHAP] 句子級排列抽樣：%d 個句子，%d 個排列，%d 個 unique 子集",
            n_sentences, num_samples, len(all_coalitions),
        )

    # 批次建構 mask 並評估
    coalition_values: Dict[frozenset, float] = {}
    for start in range(0, len(all_coalitions), combo_batch_size):
        chunk = all_coalitions[start:start + combo_batch_size]
        masks = [
            _build_sentence_mask(set(coal), all_sentence_data, **mask_kwargs)
            for coal in chunk
        ]
        full_mask_batch = torch.stack(masks, dim=0)
        input_ids_batch = input_ids.unsqueeze(0).expand(full_mask_batch.shape[0], -1)
        values = value_func(input_ids_batch, full_mask_batch)
        value_list = normalize_value_output(values)
        if len(value_list) != len(chunk):
            raise ValueError(
                f"value_func returned {len(value_list)} values for batch size {len(chunk)}. "
                "Batch mode requires one score per coalition."
            )

        for coal, val in zip(chunk, value_list):
            coalition_values[coal] = val

    # 計算 Shapley value
    if use_exact:
        sentence_shap = _compute_exact_shapley(n_sentences, coalition_values)
    else:
        sentence_shap = _compute_permutation_shapley(
            n_sentences, coalition_values, perms,
        )

    logger.info(
        "[MySHAP] 句子級 Shapley values: %s",
        {k: f"{v:.4f}" for k, v in sentence_shap.items()},
    )
    return sentence_shap


def combine_sentence_and_token_shap(
    sentence_shap: Dict[int, float],
    token_shap_by_sentence: Dict[int, Dict[int, float]],
) -> Dict[int, float]:
    """將句子級 Shapley value 按 abs_sum 正規化分配給句內 token。

    設計取捨：
    - 採用 abs_sum（Σ|v|）而非 signed sum（Σv）作為分母。
    - 理由是句內 token 常同時有正負貢獻；若 Σv 接近 0，守恆正規化會數值不穩定，
      並放大噪聲、破壞原本的正負訊號結構。
    - abs_sum 以「貢獻幅度」作比例基準，保留每個 token 的正負方向且較穩定。
    - 代價是此分配不保證加總守恆：一般情況下 Σ token_final 可能不等於 sentence_shap。

    正規化邏輯：
    - abs_total = sum(|v| for v in token_values)
    - normalized[token] = v / abs_total（若 abs_total ≈ 0 則均分 1/n）
    - final[token] = sentence_shap[sent] × normalized[token]

    Args:
        sentence_shap: {sent_idx: 句子 Shapley value}
        token_shap_by_sentence: {sent_idx: {gemma_idx: token_shap_value}}

    Returns:
        {gemma_idx: combined_value}
    """
    result: Dict[int, float] = {}

    for sent_idx, sent_shapley in sentence_shap.items():
        token_values = token_shap_by_sentence.get(sent_idx, {})
        if not token_values:
            continue

        abs_total = sum(abs(v) for v in token_values.values())
        n = len(token_values)

        if abs_total < 1e-12:
            # 所有 token 值接近零，均分
            for gemma_idx in token_values:
                result[gemma_idx] = sent_shapley / n
        else:
            for gemma_idx, v in token_values.items():
                normalized = v / abs_total
                result[gemma_idx] = sent_shapley * normalized

    return result
