"""語法引導的 SHAP 解釋器 (MySHAP)

本模組提供：
1. 基於 spaCy 句法結構的本地聯盟 SHAP 計算
2. 可選的跨句子注意力加權機制
3. subword 與 word 級別的歸因整合
"""

import logging
from collections import defaultdict
import torch
import spacy
from transformers import PreTrainedTokenizer
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from tqdm import tqdm
from .chat_utils import is_already_chat_formatted
from .config import CrossSentenceConfig, RemoteMaskConfig, SentenceLevelConfig
from .remote_coalition import RemoteCoalitionSelector
from .syntax_coalition import (
	create_syntax_mapping,
	generate_allowed_coalitions,
	sample_connected_coalitions,
	sample_random_coalitions,
	find_addable_tokens_by_adjacency,
	find_addable_tokens_random,
	_align_subwords_to_spacy,
)
from .coalition_eval import explain_single_sentence
from .sentence_eval import explain_sentence_level, combine_sentence_and_token_shap

logger = logging.getLogger(__name__)

class MySHAP:
	_VALID_COALITION_STRATEGIES = {"level", "connected_subgraph", "random"}

	def __init__(
		self,
		model: torch.nn.Module,
		gemma_tokenizer: PreTrainedTokenizer,
		value_func: Callable[[torch.Tensor, torch.Tensor], float],
		cross_sentence: Optional[CrossSentenceConfig] = None,
		remote_mask: Optional[RemoteMaskConfig] = None,
		sentence_level: Optional[SentenceLevelConfig] = None,
		combo_batch_size: int = 8,
		bert_model: Optional[torch.nn.Module] = None,
		bert_tokenizer=None,
		enable_loo_supplement: bool = True,
		loo_alpha: float = 0.5,
		coalition_strategy: str = "connected_subgraph",
		n_coalition_samples: int = 1000,
	):
		"""語法引導的 SHAP 解釋器。

		Args:
			model: 目標 LLM 模型。
			gemma_tokenizer: 目標 LLM tokenizer。
			value_func: 價值函數，接受 (input_ids, attention_mask) 回傳標量分數。
			cross_sentence: 跨句子重要度調整設定，None 時使用預設值。
			remote_mask: 遠端遮罩設定，None 時使用預設值。
			sentence_level: 句子層級 Shapley 值設定，None 時使用預設值。
			combo_batch_size: coalition 評估的批次大小。
			bert_model: 可選 BERT 模型（bert_ 前綴矩陣類型時必須提供）。
			bert_tokenizer: 可選 BERT tokenizer。
			enable_loo_supplement: 是否啟用 Leave-One-Out 補充測量。
			loo_alpha: LOO 加權混合比例，最終值 = α * LOO值 + (1-α) * 句法聯盟平均值。
			coalition_strategy: 聯盟生成策略，"level"（層級）或 "connected_subgraph"（連通子圖）。
			n_coalition_samples: connected_subgraph 策略的採樣數。
		"""
		if coalition_strategy not in self._VALID_COALITION_STRATEGIES:
			raise ValueError(
				f"coalition_strategy 必須為 {self._VALID_COALITION_STRATEGIES} 之一，"
				f"收到 '{coalition_strategy}'"
			)

		self.coalition_strategy = coalition_strategy
		self.n_coalition_samples = n_coalition_samples
		self.cross_sentence = cross_sentence or CrossSentenceConfig()
		self.remote_mask = remote_mask or RemoteMaskConfig()
		self.sentence_level = sentence_level or SentenceLevelConfig()

		if self.sentence_level.enable and self.cross_sentence.enable:
			raise ValueError(
				"sentence_level.enable 和 cross_sentence.enable 不可同時為 True。"
				"句子層級 SHAP 已正式處理句間關係，不需要 post-hoc 跨句子調整。"
			)

		if self.cross_sentence.attention_matrix_type.startswith("bert_") and (bert_model is None or bert_tokenizer is None):
			raise ValueError(f"使用 '{self.cross_sentence.attention_matrix_type}' 需要提供 bert_model 和 bert_tokenizer")
		if not (0.0 <= loo_alpha <= 1.0):
			raise ValueError(f"loo_alpha must be in [0, 1], got {loo_alpha}")

		self.model = model
		self.tokenizer = gemma_tokenizer
		self.value_func = value_func
		self.nlp = spacy.load("en_core_web_sm")
		self.combo_batch_size = max(1, int(combo_batch_size))
		self.bert_model = bert_model
		self.bert_tokenizer = bert_tokenizer
		self.enable_loo_supplement = enable_loo_supplement
		self.loo_alpha = loo_alpha

		# 當 cross_sentence.enable 或 remote_mask.enable 需要注意力矩陣時，建立 remote_selector
		if self.cross_sentence.enable or self.remote_mask.enable:
			self.remote_selector = RemoteCoalitionSelector(
				self.model,
				bert_model=self.bert_model,
				bert_tokenizer=self.bert_tokenizer,
			)
			if self.cross_sentence.enable:
				logger.info(
					"跨句子重要度調整功能已啟用 (篩選策略: %s, 累加模式: %s, alpha: %.2f, 矩陣: %s%s)",
					self.cross_sentence.strategy,
					self.cross_sentence.mode,
					self.cross_sentence.alpha,
					self.cross_sentence.attention_matrix_type,
					f", top_k: {self.cross_sentence.top_k}" if self.cross_sentence.strategy == "top_k" else ""
				)
			if self.remote_mask.enable:
				logger.info(
					"遠端 token 遮罩功能已啟用 (夥伴策略: %s, 矩陣: %s%s)",
					self.remote_mask.partner_strategy,
					self.cross_sentence.attention_matrix_type,
					f", top_k: {self.remote_mask.top_k}" if self.remote_mask.partner_strategy == "top_k" else
					f", threshold: {self.remote_mask.threshold}" if self.remote_mask.partner_strategy == "threshold" else ""
				)
		else:
			self.remote_selector = None
			logger.info("跨句子重要度調整功能已停用")

	def _build_chat_model_prompt(self, prompt: str) -> str:
		"""建立聊天模型實際輸入的 prompt 字串。"""
		if not getattr(self.tokenizer, "chat_template", None):
			return prompt
		if is_already_chat_formatted(prompt):
			return prompt
		try:
			messages = [{"role": "user", "content": prompt}]
			formatted = self.tokenizer.apply_chat_template(
				messages,
				tokenize=False,
				add_generation_prompt=True,
			)
			bos_token = getattr(self.tokenizer, "bos_token", None)
			if bos_token and isinstance(formatted, str) and formatted.startswith(bos_token):
				formatted = formatted[len(bos_token):]
			return formatted
		except Exception:
			return prompt

	def _validate_chat_tokenization_consistency(
		self,
		original_prompt: str,
		encoding: Dict[str, Any],
	) -> None:
		"""驗證 chat template 的兩條 tokenization 路徑是否一致。"""
		if not getattr(self.tokenizer, "chat_template", None):
			return
		# 已是 chat 格式的輸入無法穩定反推 messages，跳過驗證。
		if is_already_chat_formatted(original_prompt):
			return
		try:
			messages = [{"role": "user", "content": original_prompt}]
			template_batch = self.tokenizer.apply_chat_template(
				messages,
				tokenize=True,
				add_generation_prompt=True,
				return_tensors="pt",
			)
			if isinstance(template_batch, dict):
				template_ids = template_batch.get("input_ids")
			else:
				template_ids = template_batch
			if template_ids is None:
				return

			current_ids = encoding.get("input_ids")
			if current_ids is None:
				return
			if current_ids.dim() == 1:
				current_ids = current_ids.unsqueeze(0)

			if template_ids.shape != current_ids.shape or not torch.equal(template_ids, current_ids):
				logger.warning(
					"[MySHAP] chat tokenization 不一致: template(tokenize=True)=%s, current=%s",
					tuple(template_ids.shape),
					tuple(current_ids.shape),
				)
		except Exception as e:
			logger.debug("[MySHAP] chat tokenization 一致性驗證略過: %s", e)

	def _tokenize_prompt(
		self,
		chat_model_prompt: str,
		original_prompt: str,
		encoding: Dict[str, Any],
	) -> Tuple[torch.Tensor, List[Tuple[int, int]], List[int], Dict[int, int], List[str], int]:
		"""解析 encoding，建立 subword 索引映射與 token 列表。

		Returns:
			(input_ids, offset_mapping, special_tokens_mask,
			 subword_to_input_idx, subword_tokens, num_tokens)
		"""
		self._validate_chat_tokenization_consistency(original_prompt, encoding)

		input_ids = encoding["input_ids"][0]
		offset_mapping: List[Tuple[int, int]] = [
			(int(s), int(e)) for s, e in encoding["offset_mapping"][0].tolist()
		]
		special_tokens_mask: List[int] = [int(x) for x in encoding["special_tokens_mask"][0].tolist()]

		subword_to_input_idx: Dict[int, int] = {}
		subword_tokens: List[str] = []
		for input_pos, (is_special, offsets) in enumerate(zip(special_tokens_mask, offset_mapping)):
			if is_special:
				continue
			sub_idx = len(subword_tokens)
			subword_to_input_idx[sub_idx] = input_pos
			sub_tok = self.tokenizer.convert_ids_to_tokens(int(input_ids[input_pos]))
			subword_tokens.append(sub_tok)

		return (input_ids, offset_mapping, special_tokens_mask,
				subword_to_input_idx, subword_tokens, len(subword_tokens))

	def _aggregate_to_word_level(
		self,
		doc,
		subword_values: List[float],
		offset_mapping: List[Tuple[int, int]],
		special_tokens_mask: List[int],
		char_shift: int,
	) -> Tuple[List[str], List[float]]:
		"""將 subword SHAP 值聚合為 word-level。

		Returns:
			(word_tokens, word_values)
		"""
		word_tokens: List[str] = [t.text for t in doc]
		word_values = [0.0 for _ in word_tokens]

		all_spacy_indices = set(range(len(doc)))
		_, spacy_to_gemma = _align_subwords_to_spacy(
			doc, offset_mapping, special_tokens_mask, all_spacy_indices, char_shift,
		)

		for spacy_idx, gemma_indices in spacy_to_gemma.items():
			if 0 <= spacy_idx < len(word_values):
				agg = 0.0
				for gemma_idx in gemma_indices:
					if 0 <= gemma_idx < len(subword_values):
						agg += subword_values[gemma_idx]
				word_values[spacy_idx] = agg

		return word_tokens, word_values

	def explain(self, prompt: str) -> Dict[str, Any]:
		"""計算 prompt 的 syntax-guided SHAP 值。

		Returns a dictionary with subword and word-level attributions.
		"""
		original_prompt = prompt
		chat_model_prompt = self._build_chat_model_prompt(prompt)

		char_shift = 0
		if original_prompt:
			found_at = chat_model_prompt.find(original_prompt)
			if found_at >= 0:
				char_shift = found_at
			elif chat_model_prompt != original_prompt:
				logger.warning("[MySHAP] chat_model_prompt 中找不到原始 prompt，退回不套模板路徑以維持對齊。")
				chat_model_prompt = original_prompt

		encoding = self.tokenizer(
			chat_model_prompt,
			return_offsets_mapping=True,
			return_special_tokens_mask=True,
			add_special_tokens=True,
			return_tensors="pt",
		)
		input_ids, offset_mapping, special_tokens_mask, subword_to_input_idx, subword_tokens, num_tokens = \
			self._tokenize_prompt(chat_model_prompt, original_prompt, encoding)

		if num_tokens == 0:
			return {"subword_tokens": [], "subword_values": [], "word_tokens": [], "word_values": []}

		# 使用 spaCy 切分句子
		doc = self.nlp(original_prompt)
		sentences = list(doc.sents)
		logger.debug("[MySHAP] 檢測到 %d 個句子", len(sentences))

		# 如果啟用遠端聯盟或遠端遮罩，建立 Gemma-to-Gemma 注意力矩陣
		gemma_attention_matrix = None
		need_attention_matrix = (self.cross_sentence.enable or self.remote_mask.enable) and self.remote_selector and len(sentences) > 1
		if need_attention_matrix:
			logger.info("[MySHAP] 建立 Gemma-to-Gemma 注意力矩陣...")
			gemma_attention_matrix = self.remote_selector.build_gemma_attention_matrix(
				model=self.model,
				tokenizer=self.tokenizer,
				prompt=chat_model_prompt,
				attention_matrix_type=self.cross_sentence.attention_matrix_type,
			)

		# 初始化所有 token 的 SHAP 值（mixed = 套用 self.loo_alpha 後的最終結果）
		# 同步維護 coalition / loo 兩組原始量測，作為 alpha 敏感度實驗的輸出
		subword_values: List[float] = [0.0] * num_tokens
		subword_values_coalition: List[float] = [0.0] * num_tokens
		subword_values_loo: List[float] = [0.0] * num_tokens

		# 收集所有句子的語法映射和聯盟（用於遠端聯盟）
		all_sentence_data: List[Dict[str, Any]] = []
		for sent_idx, sent in tqdm(enumerate(sentences), total=len(sentences), desc="建立句法映射", disable=len(sentences) <= 1):
			sent_spacy_indices = [token.i for token in sent]
			syntax_map = create_syntax_mapping(
				self.nlp, original_prompt, encoding, subword_to_input_idx, sent_spacy_indices, char_shift
			)

			sentence_gemma_tokens: Set[int] = {
				g for si in sent_spacy_indices for g in syntax_map["spacy_to_gemma"].get(si, [])
			}
			if self.coalition_strategy == "connected_subgraph":
				allowed_coalitions = sample_connected_coalitions(
					syntax_map, sentence_gemma_tokens,
					n_samples=self.n_coalition_samples,
				)
			elif self.coalition_strategy == "random":
				allowed_coalitions = sample_random_coalitions(
					sentence_gemma_tokens,
					n_samples=self.n_coalition_samples,
				)
			else:
				allowed_coalitions = generate_allowed_coalitions(
					syntax_map, sentence_gemma_tokens,
					n_samples=self.n_coalition_samples,
				)

			all_sentence_data.append({
				"sent_idx": sent_idx,
				"sent_spacy_indices": sent_spacy_indices,
				"syntax_map": syntax_map,
				"sentence_gemma_tokens": sentence_gemma_tokens,
				"allowed_coalitions": allowed_coalitions,
			})

		# 根據策略選擇 addable 函式
		if self.coalition_strategy == "connected_subgraph":
			addable_fn = find_addable_tokens_by_adjacency
		elif self.coalition_strategy == "random":
			addable_fn = find_addable_tokens_random
		else:
			addable_fn = None

		# 判斷是否啟用句子層級 SHAP
		use_sentence_level = self.sentence_level.enable and len(sentences) > 1

		# 句子級 Shapley value 計算（在逐句 token SHAP 之前）
		sentence_shap: Optional[Dict[int, float]] = None
		if use_sentence_level:
			logger.info("[MySHAP] 計算句子層級 Shapley values...")
			sentence_shap = explain_sentence_level(
				value_func=self.value_func,
				combo_batch_size=self.combo_batch_size,
				all_sentence_data=all_sentence_data,
				input_ids=input_ids,
				special_tokens_mask=special_tokens_mask,
				num_tokens=num_tokens,
				subword_to_input_idx=subword_to_input_idx,
				max_exact_sentences=self.sentence_level.max_exact_sentences,
				num_samples=self.sentence_level.num_samples,
			)

		# 逐句計算 token SHAP
		# 三組：mixed（套用 loo_alpha 後）、syntax_avg（純聯盟）、loo（純 LOO）
		token_shap_by_sentence: Optional[Dict[int, Dict[int, float]]] = {} if use_sentence_level else None
		token_shap_coalition_by_sentence: Optional[Dict[int, Dict[int, float]]] = {} if use_sentence_level else None
		token_shap_loo_by_sentence: Optional[Dict[int, Dict[int, float]]] = {} if use_sentence_level else None
		for sent_idx, sent in tqdm(enumerate(sentences), total=len(sentences), desc="計算 SHAP 值", disable=len(sentences) <= 1):
			logger.debug("\n[MySHAP] 處理句子 %d: %s", sent_idx, sent.text)

			current_data = all_sentence_data[sent_idx]

			# 解釋當前句子，回傳含 mixed / syntax_avg / loo_values 三個欄位
			sent_result = explain_single_sentence(
				value_func=self.value_func,
				combo_batch_size=self.combo_batch_size,
				remote_mask=self.remote_mask,
				remote_selector=self.remote_selector,
				gemma_attention_matrix=gemma_attention_matrix,
				subword_to_input_idx=subword_to_input_idx,
				subword_tokens=subword_tokens,
				input_ids=input_ids,
				special_tokens_mask=special_tokens_mask,
				num_tokens=num_tokens,
				syntax_map=current_data["syntax_map"],
				sentence_gemma_tokens=current_data["sentence_gemma_tokens"],
				allowed_coalitions=current_data["allowed_coalitions"],
				all_sentence_data=all_sentence_data,
				current_sent_idx=sent_idx,
				enable_loo_supplement=self.enable_loo_supplement,
				loo_alpha=self.loo_alpha,
				addable_tokens_fn=addable_fn,
			)

			if use_sentence_level:
				token_shap_by_sentence[sent_idx] = sent_result["mixed"]
				token_shap_coalition_by_sentence[sent_idx] = sent_result["syntax_avg"]
				token_shap_loo_by_sentence[sent_idx] = sent_result["loo_values"]
			else:
				# 原有行為：直接寫入 subword_values；同步寫入兩組原始量測
				for gemma_idx, value in sent_result["mixed"].items():
					subword_values[gemma_idx] = value
				for gemma_idx, value in sent_result["syntax_avg"].items():
					subword_values_coalition[gemma_idx] = value
				for gemma_idx, value in sent_result["loo_values"].items():
					subword_values_loo[gemma_idx] = value

		# 合併句子級與 token 級 SHAP（三組分別合併）
		if use_sentence_level and sentence_shap is not None:
			combined = combine_sentence_and_token_shap(sentence_shap, token_shap_by_sentence)
			combined_coalition = combine_sentence_and_token_shap(sentence_shap, token_shap_coalition_by_sentence)
			combined_loo = combine_sentence_and_token_shap(sentence_shap, token_shap_loo_by_sentence)
			for gemma_idx, value in combined.items():
				subword_values[gemma_idx] = value
			for gemma_idx, value in combined_coalition.items():
				subword_values_coalition[gemma_idx] = value
			for gemma_idx, value in combined_loo.items():
				subword_values_loo[gemma_idx] = value

		# 跨句子重要度後處理（sentence_level 模式下跳過）
		if not use_sentence_level and self.cross_sentence.enable and gemma_attention_matrix is not None and len(sentences) > 1:
			subword_values = self._add_cross_sentence_importance(
				subword_values=subword_values,
				all_sentence_data=all_sentence_data,
				gemma_attention_matrix=gemma_attention_matrix,
				subword_tokens=subword_tokens,
			)

		# 彙整為 word-level 的 SHAP 值（三組分別聚合）
		# Edge case：若某 token 只有 syntax_avg 而無 loo_values（或反之），對應另一組會
		# 維持初始值 0.0。alpha 敏感度實驗在外部用 (1-α)*coalition + α*loo 混合時須注意
		# 此情況；實務上絕大多數 token 兩種量測皆有，影響極小。
		word_tokens, word_values = self._aggregate_to_word_level(
			doc, subword_values, offset_mapping, special_tokens_mask, char_shift,
		)
		_, coalition_word_values = self._aggregate_to_word_level(
			doc, subword_values_coalition, offset_mapping, special_tokens_mask, char_shift,
		)
		_, loo_word_values = self._aggregate_to_word_level(
			doc, subword_values_loo, offset_mapping, special_tokens_mask, char_shift,
		)

		result = {
			"subword_tokens": subword_tokens,
			"subword_values": subword_values,
			"subword_values_coalition": subword_values_coalition,
			"subword_values_loo": subword_values_loo,
			"word_tokens": word_tokens,
			"word_values": word_values,
			"coalition_word_values": coalition_word_values,
			"loo_word_values": loo_word_values,
		}
		if use_sentence_level and sentence_shap is not None:
			result["sentence_shap"] = sentence_shap
		return result

	def _add_cross_sentence_importance(
		self,
		subword_values: List[float],
		all_sentence_data: List[Dict[str, Any]],
		gemma_attention_matrix: torch.Tensor,
		subword_tokens: List[str],
	) -> List[float]:
		"""跨句子重要度調整，根據 cross_sentence_mode 和 cross_sentence_strategy 設定運作。

		模式公式:
		- importance_transfer: B += Σ importance_A
		- importance_weighted_transfer: B += Σ (importance_A × attention)
		- attention_weighted: B *= (1 + α × Σ attention)
		"""
		strategy_name = f"top-{self.cross_sentence.top_k}" if self.cross_sentence.strategy == "top_k" else self.cross_sentence.strategy
		logger.info(
			"[MySHAP] 開始跨句子重要度調整 (篩選: %s, 模式: %s, α=%.2f)...",
			strategy_name, self.cross_sentence.mode, self.cross_sentence.alpha
		)

		# 複製一份原始值，避免在計算過程中互相影響
		original_values = subword_values.copy()

		# 根據模式選擇累積變數
		if self.cross_sentence.mode in {"importance_transfer", "importance_weighted_transfer"}:
			importance_to_add: Dict[int, float] = defaultdict(float)
		else:  # attention_weighted
			attention_sum: Dict[int, float] = defaultdict(float)
		# 追蹤每個 token 的重要度來源（用於 debug 日誌）
		importance_sources: Dict[int, List[str]] = defaultdict(list)

		# 遍歷每個句子
		for current_sent_data in all_sentence_data:
			current_sent_idx = current_sent_data["sent_idx"]
			current_tokens = current_sent_data["sentence_gemma_tokens"]

			# 收集其他句子的 token 索引和對應的 Gemma token 索引
			other_sentences_tokens = [
				(d["sent_idx"], d["sentence_gemma_tokens"])
				for d in all_sentence_data if d["sent_idx"] != current_sent_idx
			]
			if not other_sentences_tokens:
				continue

			# 對當前句子的每個 token_a 進行處理
			for token_a in current_tokens:
				importance_a = original_values[token_a]
				token_a_str = subword_tokens[token_a] if token_a < len(subword_tokens) else f"#{token_a}"

				# 從每個其他句子找 token_a 關注的 tokens
				for other_sent_idx, other_tokens in other_sentences_tokens:
					related_results = self.remote_selector.find_related_tokens(
						target_token_idx=token_a,
						candidate_tokens=other_tokens,
						gemma_attention_matrix=gemma_attention_matrix,
						strategy=self.cross_sentence.strategy,
						top_k=self.cross_sentence.top_k,
					)

					for token_b, attention_score in related_results:
						if self.cross_sentence.mode == "attention_weighted":
							attention_sum[token_b] += attention_score
							source_detail = f"att={attention_score:.4f}"
						else:
							added = importance_a * (attention_score if self.cross_sentence.mode == "importance_weighted_transfer" else 1.0)
							importance_to_add[token_b] += added
							source_detail = f"att={attention_score:.4f}, imp={importance_a:.4f}"
							if self.cross_sentence.mode == "importance_weighted_transfer":
								source_detail += f", w_imp={added:.4f}"
						importance_sources[token_b].append(
							f"sent{current_sent_idx}:{token_a_str}({source_detail})"
						)

		# 統一更新所有 token 的重要度
		updated_values = original_values.copy()

		for token_idx in range(len(updated_values)):
			if not importance_sources[token_idx]:
				continue
			token_str = subword_tokens[token_idx] if token_idx < len(subword_tokens) else f"#{token_idx}"

			if self.cross_sentence.mode in {"importance_transfer", "importance_weighted_transfer"}:
				added = importance_to_add[token_idx]
				if added != 0.0:
					updated_values[token_idx] = original_values[token_idx] + added
					logger.debug(
						"[MySHAP] Token %d (%s): %.4f + %.4f = %.4f | 來源: %s",
						token_idx, token_str,
						original_values[token_idx], added, updated_values[token_idx],
						", ".join(importance_sources[token_idx])
					)
			else:  # attention_weighted
				if attention_sum[token_idx] != 0.0:
					multiplier = 1.0 + self.cross_sentence.alpha * attention_sum[token_idx]
					updated_values[token_idx] = original_values[token_idx] * multiplier
					logger.debug(
						"[MySHAP] Token %d (%s): %.4f × (1 + %.2f × %.4f) = %.4f | 來源: %s",
						token_idx, token_str,
						original_values[token_idx], self.cross_sentence.alpha,
						attention_sum[token_idx], updated_values[token_idx],
						", ".join(importance_sources[token_idx])
					)

		logger.info("[MySHAP] 跨句子重要度調整完成")
		return updated_values
