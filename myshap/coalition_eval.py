"""聯盟評估邏輯

提供單句 SHAP 值計算的核心函式，包含聯盟遮罩建構、批次價值函數評估、邊際貢獻累積。
"""

import logging
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple

import torch
from tqdm import tqdm

from .config import RemoteMaskConfig
from .eval_utils import compute_background_tokens, normalize_value_output
from .remote_coalition import RemoteCoalitionSelector
from .syntax_coalition import find_addable_tokens

logger = logging.getLogger(__name__)


def _find_remote_partners(
	sentence_gemma_tokens: Set[int],
	all_sentence_data: List[Dict[str, Any]],
	current_sent_idx: int,
	gemma_attention_matrix: torch.Tensor,
	remote_selector: RemoteCoalitionSelector,
	strategy: str,
	top_k: int,
	threshold: float,
) -> Dict[int, FrozenSet[int]]:
	"""為句子中每個 token 預計算遠端夥伴。

	Args:
		sentence_gemma_tokens: 當前句子的 Gemma token 索引集合
		all_sentence_data: 所有句子的資料
		current_sent_idx: 當前句子的索引
		gemma_attention_matrix: 注意力矩陣
		remote_selector: 遠端聯盟選擇器
		strategy: 遠端夥伴篩選策略
		top_k: top_k 策略的 k 值
		threshold: threshold 策略的閾值

	Returns:
		字典：{token_idx: frozenset(遠端夥伴索引)}
	"""
	result: Dict[int, FrozenSet[int]] = {}
	for token_idx in sentence_gemma_tokens:
		partners: Set[int] = set()
		for other_sent_data in all_sentence_data:
			if other_sent_data["sent_idx"] == current_sent_idx:
				continue
			other_tokens = other_sent_data["sentence_gemma_tokens"]
			related = remote_selector.find_related_tokens(
				token_idx, other_tokens, gemma_attention_matrix,
				strategy=strategy, top_k=top_k, threshold=threshold,
			)
			partners.update(t for t, _ in related)
		result[token_idx] = frozenset(partners)
	return result


def _build_full_mask(
	coalition: Set[int],
	remote_mask_tokens: Set[int],
	*,
	num_tokens: int,
	background_tokens: Set[int],
	all_sentence_data: List[Dict[str, Any]],
	current_sent_idx: int,
	sentence_gemma_tokens: Set[int],
	input_ids: torch.Tensor,
	special_tokens_mask: List[int],
	subword_to_input_idx: Dict[int, int],
) -> torch.Tensor:
	"""由本地 coalition + 遠端遮罩集合建立完整 attention mask。

	先計算所有可見 token 集合，再一次寫入 sub_mask，最後展開到 full input_ids 長度。

	Args:
		coalition: 當前句子中可見的 token 集合
		remote_mask_tokens: 其他句子中需要被遮罩的遠端夥伴 token 集合
		num_tokens: 總 subword token 數量
		background_tokens: 不屬於任何句子的背景 token 集合
		all_sentence_data: 所有句子的資料
		current_sent_idx: 當前句子的索引
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
		input_ids: 完整的 input_ids
		special_tokens_mask: 特殊 token 的 mask
		subword_to_input_idx: Gemma subword 索引到 input_ids 位置的映射

	Returns:
		完整長度的 attention mask tensor
	"""
	# 起始：全部不可見
	sub_mask = torch.zeros(num_tokens, dtype=torch.long)

	# 計算可見集合 = 背景 token + 其他句子 token - 遠端遮罩 token + 當前句子 coalition
	visible = set(background_tokens)
	for sd in all_sentence_data:
		if sd["sent_idx"] != current_sent_idx:
			visible.update(sd["sentence_gemma_tokens"] - remote_mask_tokens)
	visible.update(coalition)

	if visible:
		sub_mask[list(visible)] = 1
	
	# 直接克隆 special_tokens_mask，這樣所有特殊 token 都自動被保留
	special_mask_t = torch.tensor(special_tokens_mask, dtype=torch.long)
	full_mask = special_mask_t.clone()
	
	# 只覆蓋有 subword token 映射的位置，（純特殊 token）保持原值
	for sub_idx, input_pos in subword_to_input_idx.items():
		full_mask[input_pos] = sub_mask[sub_idx]
	return full_mask


def _compute_loo_values(
	sentence_gemma_tokens: Set[int],
	coalition_values: Dict[Tuple, float],
	evaluate_missing_fn: Callable,
) -> Dict[int, float]:
	"""計算每個 token 的 Leave-One-Out 邊際貢獻。

	計算 V(全部) 和 V(全部 \\ {xi})，邊際貢獻 = V(全部) - V(全部 \\ {xi})。

	注意：LOO 補充刻意不套用 remote mask，
	作為全局補充訊號，避免與主流程的 remote mask 定義耦合。

	Args:
		sentence_gemma_tokens: 當前句子的 Gemma token 索引集合
		coalition_values: 聯盟價值快取字典（會被原地更新）
		evaluate_missing_fn: 批次評估函數，接受 List[Tuple[coalition_tuple, remote_tuple]]

	Returns:
		字典：{token_idx: LOO 邊際貢獻}
	"""
	if not sentence_gemma_tokens:
		return {}

	full_tuple = tuple(sorted(sentence_gemma_tokens))
	empty_remote: Tuple[int, ...] = ()

	# 收集所有需要的 coalition key：V(全部) 和每個 V(全部 \ {xi})
	required_keys: Set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
	required_keys.add((full_tuple, empty_remote))
	for token_idx in sentence_gemma_tokens:
		loo_tuple = tuple(sorted(sentence_gemma_tokens - {token_idx}))
		required_keys.add((loo_tuple, empty_remote))

	# 批次評估未計算的 coalition
	missing_keys = [k for k in required_keys if k not in coalition_values]
	evaluate_missing_fn(missing_keys)

	# 計算 LOO 邊際貢獻
	full_key = (full_tuple, empty_remote)
	v_full = coalition_values[full_key]

	loo_values: Dict[int, float] = {}
	for token_idx in sentence_gemma_tokens:
		loo_tuple = tuple(sorted(sentence_gemma_tokens - {token_idx}))
		loo_key = (loo_tuple, empty_remote)
		v_loo = coalition_values[loo_key]
		loo_values[token_idx] = v_full - v_loo

	logger.debug("[MySHAP] LOO 測量完成，共 %d 個 token", len(sentence_gemma_tokens))
	return loo_values


def _log_coalition_usage(
	sentence_gemma_tokens: Set[int],
	token_coalitions: Dict[int, List[Set[int]]],
	subword_tokens: List[str],
) -> None:
	"""輸出每個 token 使用的 coalition 資訊到 debug log。"""
	logger.debug("[MySHAP] === Coalition 使用情況 ===")
	for token_idx in sorted(sentence_gemma_tokens):
		if token_coalitions[token_idx]:
			token_str = subword_tokens[token_idx] if token_idx < len(subword_tokens) else f"token_{token_idx}"
			logger.debug(
				"Token %s (%s): 總共 %s 次評估",
				token_idx, token_str, len(token_coalitions[token_idx])
			)
			for i, coal in enumerate(token_coalitions[token_idx][:35]):
				local_tokens = [subword_tokens[j] if j < len(subword_tokens) else f"#{j}" for j in sorted(coal)]
				logger.debug("  - Coalition %s: %s", i + 1, local_tokens)
			if len(token_coalitions[token_idx]) > 35:
				logger.debug("  ... 還有 %s 個", len(token_coalitions[token_idx]) - 35)


def explain_single_sentence(
	*,
	value_func: Callable[[torch.Tensor, torch.Tensor], Any],
	combo_batch_size: int,
	remote_mask: RemoteMaskConfig,
	remote_selector: Optional[RemoteCoalitionSelector],
	gemma_attention_matrix: Optional[torch.Tensor],
	subword_to_input_idx: Dict[int, int],
	subword_tokens: List[str],
	input_ids: torch.Tensor,
	special_tokens_mask: List[int],
	num_tokens: int,
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
	allowed_coalitions: List[Set[int]],
	all_sentence_data: List[Dict[str, Any]],
	current_sent_idx: int,
	enable_loo_supplement: bool = True,
	loo_alpha: float = 0.5,
	addable_tokens_fn: Optional[Callable[[Set[int], Dict[str, Any], Set[int]], List[int]]] = None,
) -> Dict[str, Dict[int, float]]:
	"""解釋單一句子，返回該句子中 Gemma token 的 SHAP 值。

	只使用本地句法聯盟計算 SHAP 值。其他句子的 tokens 被視為固定的背景上下文（完全可見）。
	當 remote_mask.enable 啟用時，計算邊際貢獻時會將目標 token 的遠端夥伴一起遮罩/恢復。

	Args:
		value_func: 價值函數，接收 (input_ids, attention_mask) 並回傳分數
		combo_batch_size: coalition 價值函數評估時的批次大小
		remote_mask: 遠端遮罩設定（純設定參數）
		remote_selector: 遠端聯盟選擇器（運行時依賴）
		gemma_attention_matrix: Gemma-to-Gemma 注意力矩陣（per-call 運行時資料）
		subword_to_input_idx: Gemma subword 索引到 input_ids 位置的映射
		subword_tokens: 所有 Gemma subword tokens
		input_ids: 完整的 input_ids
		special_tokens_mask: 特殊 token 的 mask
		num_tokens: 總 token 數量
		syntax_map: 當前句子的語法映射
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
		allowed_coalitions: 當前句子的允許聯盟
		all_sentence_data: 所有句子的資料
		current_sent_idx: 當前句子的索引
		enable_loo_supplement: 是否啟用 Leave-One-Out 補充測量
		loo_alpha: LOO 加權混合比例，最終值 = α * LOO值 + (1-α) * 句法聯盟平均值

	Returns:
		字典 {"mixed", "syntax_avg", "loo_values"}，每個欄位皆為 {gemma_idx: value}：
			- mixed: 套用 loo_alpha 混合後的最終 SHAP 值
			- syntax_avg: 純句法聯盟平均邊際貢獻（未混合 LOO）
			- loo_values: 純 LOO 邊際貢獻（未混合句法聯盟）
		暴露 syntax_avg 與 loo_values 是為了支援 alpha 敏感度實驗：可由同一次計算得到
		不同 loo_alpha 對應的混合結果，避免重複跑 explain()。

		Edge case：若某 token 只有 syntax_avg 而無 loo_values（或反之），則該 token 不會
		出現在另一個欄位中。alpha 敏感度實驗在外部做混合時須處理此情況（缺值視為 0），
		但實務上絕大多數 token 兩種量測皆有，影響極小。
	"""
	logger.debug("[MySHAP] Sentence gemma_to_spacy: %s", syntax_map["gemma_to_spacy"])
	logger.debug("[MySHAP] Sentence spacy_to_gemma: %s", syntax_map["spacy_to_gemma"])
	logger.debug("[MySHAP] Sentence spacy_levels: %s", syntax_map["spacy_levels"])

	if not (0.0 <= loo_alpha <= 1.0):
		raise ValueError(f"loo_alpha must be in [0, 1], got {loo_alpha}")

	if not sentence_gemma_tokens:
		return {}

	# 找出背景 tokens（不在任何句子中的 tokens）
	background_tokens = compute_background_tokens(all_sentence_data, num_tokens)

	logger.debug("[MySHAP] Sentence tokens: %s", sorted(sentence_gemma_tokens))
	logger.debug("[MySHAP] Background tokens: %s", sorted(background_tokens))
	logger.debug("[MySHAP] Sentence num_allowed_coalitions: %s", len(allowed_coalitions))

	# 當 remote_mask.enable 時，為每個 token 預計算遠端夥伴
	remote_partners_map: Dict[int, FrozenSet[int]] = {}
	if remote_mask.enable and gemma_attention_matrix is not None:
		if remote_selector is None:
			raise ValueError("remote_mask.enable=True 但未提供 remote_selector")
		remote_partners_map = _find_remote_partners(
			sentence_gemma_tokens, all_sentence_data, current_sent_idx,
			gemma_attention_matrix, remote_selector,
			remote_mask.partner_strategy, remote_mask.top_k, remote_mask.threshold,
		)
		logger.debug(
			"[MySHAP] 遠端夥伴預計算完成，句子 %d 中 %d 個 tokens",
			current_sent_idx, len(remote_partners_map)
		)

	# _build_full_mask 的共用參數
	mask_kwargs = dict(
		num_tokens=num_tokens,
		background_tokens=background_tokens,
		all_sentence_data=all_sentence_data,
		current_sent_idx=current_sent_idx,
		sentence_gemma_tokens=sentence_gemma_tokens,
		input_ids=input_ids,
		special_tokens_mask=special_tokens_mask,
		subword_to_input_idx=subword_to_input_idx,
	)

	total_contributions = torch.zeros(num_tokens, dtype=torch.float32)
	update_counts = torch.zeros(num_tokens, dtype=torch.float32)
	coalition_values: Dict[Tuple, float] = {}
	token_coalitions: Dict[int, List[Set[int]]] = {i: [] for i in sentence_gemma_tokens}

	def _evaluate_missing_coalitions_in_batches(
		missing_keys: List[Tuple[Tuple[int, ...], Tuple[int, ...]]],
	) -> None:
		"""將未計算的 coalition 分批送入 value_func。"""
		if not missing_keys:
			return
		for start in range(0, len(missing_keys), combo_batch_size):
			chunk = missing_keys[start : start + combo_batch_size]
			masks = [
				_build_full_mask(set(ct), set(rt), **mask_kwargs)
				for ct, rt in chunk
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
			for cache_key, val in zip(chunk, value_list):
				coalition_values[cache_key] = float(val)

	# 為每個 token 收集它能使用的本地聯盟（先遍歷 coalition，快取 addable 結果）
	_addable_fn = addable_tokens_fn or find_addable_tokens
	coalitions_by_token: Dict[int, List[Set[int]]] = {i: [] for i in sentence_gemma_tokens}
	for local_coalition in tqdm(allowed_coalitions, desc="收集本地聯盟", leave=False, disable=len(allowed_coalitions) <= 5):
		addable_tokens = _addable_fn(local_coalition, syntax_map, sentence_gemma_tokens)
		for token_idx in addable_tokens:
			if token_idx in coalitions_by_token:
				coalitions_by_token[token_idx].append(local_coalition)

	# 預先收集本句所有需要評估的 coalition key，集中做 batch forward
	required_keys: Set[Tuple[Tuple[int, ...], Tuple[int, ...]]] = set()
	for token_idx in sentence_gemma_tokens:
		remote_partners = remote_partners_map.get(token_idx, frozenset())
		for coalition in coalitions_by_token[token_idx]:
			coalition_tuple = tuple(sorted(coalition))
			union_tuple = tuple(sorted(coalition | {token_idx}))
			remote_tuple = tuple(sorted(remote_partners)) if remote_mask.enable and remote_partners else ()
			required_keys.add((coalition_tuple, remote_tuple))
			required_keys.add((union_tuple, remote_tuple))

	missing_keys = [k for k in required_keys if k not in coalition_values]
	_evaluate_missing_coalitions_in_batches(missing_keys)

	# 走訪每個 token 的聯盟池並累積邊際貢獻
	for token_idx in tqdm(sentence_gemma_tokens, desc="計算邊際貢獻", leave=False, disable=len(sentence_gemma_tokens) <= 5):
		remote_partners = remote_partners_map.get(token_idx, frozenset())
		remote = remote_partners if remote_mask.enable and remote_partners else frozenset()

		for coalition in coalitions_by_token[token_idx]:
			# 詳細邏輯：
			# 1. 無遠端遮罩：
			#    value_S = V(S): 只有 coalition 中的 token 可見，其他句子完全可見
			#    value_S_union = V(S ∪ {i}): 同上 + token i 可見
			#    邊際貢獻 = V(S ∪ {i}) - V(S)
			#
			# 2. 啟用遠端遮罩：
			#    value_S = V(S | R_i masked): coalition 可見，token i 的遠端夥伴被遮罩
			#    value_S_union = V(S ∪ {i} | R_i masked): 同上 + token i 可見，遠端夥伴維持遮罩
			#    邊際貢獻 = V(S ∪ {i} | R_i masked) - V(S | R_i masked)
			#    遠端遮罩作為恆定背景條件，隔離 token i 自身的邊際貢獻
			value_S = _eval_coalition(coalition, remote, coalition_values)
			value_S_union = _eval_coalition(coalition | {token_idx}, remote, coalition_values)
			marginal = value_S_union - value_S
			total_contributions[token_idx] += marginal
			update_counts[token_idx] += 1.0
			token_coalitions[token_idx].append(coalition)

	# LOO 測量與最終合併
	loo_values: Dict[int, float] = {}
	if enable_loo_supplement:
		loo_values = _compute_loo_values(
			sentence_gemma_tokens=sentence_gemma_tokens,
			coalition_values=coalition_values,
			evaluate_missing_fn=_evaluate_missing_coalitions_in_batches,
		)

	# 計算當前句子中 tokens 的 SHAP 值（alpha blending）
	result: Dict[int, float] = {}
	syntax_avg_dict: Dict[int, float] = {}
	for token_idx in sentence_gemma_tokens:
		has_syntax = update_counts[token_idx] > 0
		has_loo = token_idx in loo_values

		if has_syntax:
			syntax_avg_dict[token_idx] = float(
				total_contributions[token_idx] / update_counts[token_idx]
			)

		if has_syntax and has_loo:
			result[token_idx] = (
				loo_alpha * loo_values[token_idx]
				+ (1 - loo_alpha) * syntax_avg_dict[token_idx]
			)
		elif has_loo:
			result[token_idx] = loo_values[token_idx]
		elif has_syntax:
			result[token_idx] = syntax_avg_dict[token_idx]
		else:
			result[token_idx] = 0.0

	logger.debug("[MySHAP] Sentence update_counts: %s", {
		k: update_counts[k].item() for k in sentence_gemma_tokens
	})
	_log_coalition_usage(sentence_gemma_tokens, token_coalitions, subword_tokens)

	return {
		"mixed": result,
		"syntax_avg": syntax_avg_dict,
		"loo_values": dict(loo_values),
	}


def _eval_coalition(
	current_sentence_coalition: Set[int],
	remote_mask_tokens: FrozenSet[int],
	coalition_values: Dict[Tuple, float],
) -> float:
	"""從快取中查詢聯盟價值。

	Args:
		current_sentence_coalition: 當前句子中可見的 token 集合
		remote_mask_tokens: 其他句子中需要被遮罩的遠端夥伴 token 集合
		coalition_values: 聯盟價值快取字典
	
	Returns:
		該 coalition 的價值 = 模型在這個 mask 下的輸出分數
	"""
	cache_key = (
		tuple(sorted(current_sentence_coalition)),
		tuple(sorted(remote_mask_tokens)),
	)
	return coalition_values[cache_key]
