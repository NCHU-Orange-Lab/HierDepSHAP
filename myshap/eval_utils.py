"""聯盟評估共用工具

提供 value_func 輸出正規化與背景 token 計算等跨模組共用函式。
"""

from typing import Any, Dict, List, Set

import torch


def normalize_value_output(values: Any) -> List[float]:
    """將 value_func 的回傳值統一轉換為 float 列表。

    支援 torch.Tensor、list/tuple、純量三種格式。

    Args:
        values: value_func 的輸出

    Returns:
        float 列表
    """
    if torch.is_tensor(values):
        return values.detach().cpu().view(-1).tolist()
    elif isinstance(values, (list, tuple)):
        return [float(v) for v in values]
    else:
        return [float(values)]


def compute_background_tokens(
    all_sentence_data: List[Dict[str, Any]],
    num_tokens: int,
) -> Set[int]:
    """計算不屬於任何句子的背景 token 集合。

    Args:
        all_sentence_data: 所有句子的資料（需含 "sentence_gemma_tokens" 欄位）
        num_tokens: 總 subword token 數量

    Returns:
        背景 token 索引集合
    """
    all_tokens_in_sentences: Set[int] = set()
    for sent_data in all_sentence_data:
        all_tokens_in_sentences.update(sent_data["sentence_gemma_tokens"])
    return set(range(num_tokens)) - all_tokens_in_sentences
