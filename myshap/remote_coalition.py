"""
基於 Gemma 注意力機制的跨句子 Token 關聯性分析

本模組提供以下功能：
1. 從 Gemma 模型取得最後一層注意力矩陣
2. 直接建立 Gemma-to-Gemma 注意力矩陣
3. 找出跨句子中與目標 token 相關的 tokens
"""

import logging
from typing import List, Optional, Set, Tuple
import torch
from .attention_matrices import build_gemma_attention_first_layer, build_gemma_attention_last_layer, build_gemma_attention_all_layers, build_gemma_attention_rollout, build_gemma_attention_flow
from .bert_attention_remap import build_bert_to_gemma_attention_matrix

logger = logging.getLogger(__name__)


_GEMMA_BUILDERS = {
    "first_layer": build_gemma_attention_first_layer,
    "last_layer": build_gemma_attention_last_layer,
    "all_layers": build_gemma_attention_all_layers,
    "rollout": build_gemma_attention_rollout,
    "flow": build_gemma_attention_flow,
}


class RemoteCoalitionSelector:
    """根據 Gemma 注意力分數找出跨句子中相關的 tokens。"""
	
    def __init__(
        self,
        model: torch.nn.Module,
        bert_model: Optional[torch.nn.Module] = None,
        bert_tokenizer=None,
    ):
        """初始化遠端聯盟選擇器。

        Args:
            model: 目標 LLM 模型 (例如 Gemma)。
            bert_model: 可選的 BERT 模型，用於雙向注意力矩陣。
            bert_tokenizer: 可選的 BERT tokenizer，與 bert_model 搭配使用。
        """
        self.model = model
        self.bert_model = bert_model
        self.bert_tokenizer = bert_tokenizer
        logger.info("RemoteCoalitionSelector initialized with provided model")
    
    def build_gemma_attention_matrix(
        self,
        model: torch.nn.Module,
        tokenizer,
        prompt: str,
        attention_matrix_type: str = "last_layer",
    ) -> torch.Tensor:
        """從 Gemma 最後一層注意力建立 Gemma-to-Gemma 注意力矩陣。
		
        Args:
            model: 目標 LLM 模型 (例如 Gemma)。
            tokenizer: 與模型一致的 tokenizer。
            prompt: 輸入文字（僅 prompt，不含生成內容）。
			
        Returns:
            形狀為 [num_gemma_tokens, num_gemma_tokens] 的注意力矩陣
        """
        model_to_use = model if model is not None else self.model
        if model_to_use is None:
            raise ValueError("model must be provided for attention matrix computation")

        if attention_matrix_type.startswith("bert_"):
            # BERT 注意力矩陣：需要 bert_model 和 bert_tokenizer
            if self.bert_model is None or self.bert_tokenizer is None:
                raise ValueError(
                    f"使用 '{attention_matrix_type}' 需要提供 bert_model 和 bert_tokenizer"
                )
            avg_attention = build_bert_to_gemma_attention_matrix(
                bert_model=self.bert_model,
                bert_tokenizer=self.bert_tokenizer,
                gemma_tokenizer=tokenizer,
                prompt=prompt,
                attention_type=attention_matrix_type,
            )
        elif attention_matrix_type in _GEMMA_BUILDERS:
            avg_attention = _GEMMA_BUILDERS[attention_matrix_type](
                model=model_to_use,
                tokenizer=tokenizer,
                prompt=prompt,
            )
        else:
            valid_types = set(_GEMMA_BUILDERS) | {f"bert_{k}" for k in _GEMMA_BUILDERS}
            raise ValueError(
                f"Invalid attention_matrix_type: '{attention_matrix_type}'. "
                f"Must be one of {valid_types}"
            )

        logger.debug(f"Gemma attention matrix shape: {avg_attention.shape}")

        return avg_attention
    
    def _collect_candidate_attention(
        self,
        target_token_idx: int,
        candidate_tokens: Set[int],
        gemma_attention_matrix: torch.Tensor,
    ) -> List[Tuple[int, float]]:
        """收集目標 token 對候選 tokens 的注意力分數，按分數降序排列。

        Args:
            target_token_idx: 目標 Gemma token 的索引。
            candidate_tokens: 候選 token 索引的集合。
            gemma_attention_matrix: 注意力矩陣 [num_gemma, num_gemma]。

        Returns:
            List of (token_idx, attention_score) tuples，按注意力分數降序排列。
        """
        pairs: List[Tuple[int, float]] = []
        for token_idx in candidate_tokens:
            if token_idx < gemma_attention_matrix.shape[1]:
                score = gemma_attention_matrix[target_token_idx, token_idx].item()
                pairs.append((token_idx, score))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def find_related_tokens(
        self,
        target_token_idx: int,
        candidate_tokens: Set[int],
        gemma_attention_matrix: torch.Tensor,
        strategy: str = "above_avg",
        top_k: int = 1,
        threshold: float = 0.1,
    ) -> List[Tuple[int, float]]:
        """根據策略篩選相關 tokens 的統一入口。

        Args:
            target_token_idx: 目標 Gemma token 的索引。
            candidate_tokens: 候選 token 索引的集合。
            gemma_attention_matrix: 注意力矩陣 [num_gemma, num_gemma]。
            strategy: 篩選策略 ("top_k" | "above_avg" | "threshold" | "all")。
            top_k: top_k 策略的 k 值。
            threshold: threshold 策略的閾值。

        Returns:
            List of (token_idx, attention_score) tuples，按注意力分數降序排列。
        """
        pairs = self._collect_candidate_attention(
            target_token_idx, candidate_tokens, gemma_attention_matrix,
        )
        if not pairs:
            return []

        if strategy == "top_k":
            result = pairs[:top_k]
        elif strategy == "above_avg":
            avg = sum(score for _, score in pairs) / len(pairs)
            result = [(idx, score) for idx, score in pairs if score > avg]
        elif strategy == "threshold":
            result = [(idx, score) for idx, score in pairs if score >= threshold]
        elif strategy == "all":
            result = pairs
        else:
            raise ValueError(
                f"Invalid strategy: '{strategy}'. "
                f"Must be one of {{'top_k', 'above_avg', 'threshold', 'all'}}"
            )

        logger.debug(
            f"Token {target_token_idx}: strategy={strategy}, "
            f"selected={len(result)}/{len(pairs)} tokens"
        )
        return result
