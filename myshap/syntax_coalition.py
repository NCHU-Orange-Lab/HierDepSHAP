"""語法映射與聯盟生成

提供基於 spaCy 句法樹的語法映射建構、允許聯盟生成、聯盟可加入的 token 判斷。
"""

import logging
import random
from collections import deque
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Tuple

import spacy

logger = logging.getLogger(__name__)


def _align_subwords_to_spacy(
	doc: spacy.tokens.Doc,
	offset_mapping: List[Tuple[int, int]],
	special_tokens_mask: List[int],
	valid_spacy_indices: Set[int],
	char_shift: int = 0,
) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
	"""將 Gemma subword token 對齊到 spaCy token，回傳 (gemma_to_spacy, spacy_to_gemma)。

	透過最大 char spans 重疊，將每個非特殊 subword token 對應到一個 spaCy token。

	Args:
		doc: spaCy 解析後的文件
		offset_mapping: tokenizer 的 offset mapping（每個位置為 (start, end)）
		special_tokens_mask: 特殊 token 的 mask（1 = 特殊 token）
		valid_spacy_indices: 有效的 spaCy token 索引集合
		char_shift: spaCy 字元座標在 chat_model_prompt 中的偏移量

	Returns:
		(gemma_to_spacy, spacy_to_gemma) 的 tuple
	"""
	# 為所有有效 subword 建立 (sub_idx, start, end) 的清單
	subword_spans: List[Tuple[int, int, int]] = []
	for input_pos, is_special in enumerate(special_tokens_mask):
		if is_special:
			continue
		start, end = offset_mapping[input_pos]
		sub_idx = len(subword_spans)
		subword_spans.append((sub_idx, int(start), int(end)))

	# 透過最大的 char spans 重疊，將每個 Gemma subword 對應到一個 spaCy token
	gemma_to_spacy: Dict[int, int] = {}
	spacy_to_gemma: Dict[int, List[int]] = {}

	for gemma_idx, s_start, s_end in subword_spans:
		best_spacy_idx: Optional[int] = None
		best_overlap = 0
		for token in doc:
			if token.i not in valid_spacy_indices:
				continue

			w_start = int(token.idx) + char_shift
			w_end = w_start + len(token.text)
			overlap = min(s_end, w_end) - max(s_start, w_start)
			if overlap > best_overlap:
				best_overlap = overlap
				best_spacy_idx = int(token.i)

		if best_spacy_idx is not None and best_overlap > 0:
			gemma_to_spacy[gemma_idx] = best_spacy_idx
			spacy_to_gemma.setdefault(best_spacy_idx, []).append(gemma_idx)

	return gemma_to_spacy, spacy_to_gemma


def create_syntax_mapping(
	nlp: spacy.language.Language,
	sentence: str,
	encoding: Dict[str, Any],
	subword_to_input_idx: Dict[int, int],
	sent_spacy_indices: Optional[List[int]] = None,
	char_shift: int = 0,
) -> Dict[str, Any]:
	"""建立完整的句法映射資訊。

	Args:
		nlp: spaCy 語言模型
		sentence: 輸入文本
		encoding: tokenizer 編碼結果
		subword_to_input_idx: Gemma subword 到 input_ids 的映射
		sent_spacy_indices: 如果提供，只處理這些 spaCy token 索引（用於單句解釋）
		char_shift: spaCy 字元座標在 chat_model_prompt 中的偏移量

	回傳的字典包含以下欄位：
		- gemma_to_spacy
		- spacy_to_gemma
		- spacy_parents
		- spacy_levels
		- num_gemma_tokens
		- subword_to_input_idx
		- level_to_gemma_tokens
	"""

	doc = nlp(sentence)

	# 如果指定了句子範圍，只處理該範圍內的 tokens
	if sent_spacy_indices is not None:
		valid_spacy_indices = set(sent_spacy_indices)
	else:
		valid_spacy_indices = set(range(len(doc)))

	offset_mapping: List[Tuple[int, int]] = [
		(int(s), int(e)) for s, e in encoding["offset_mapping"][0].tolist()
	]
	special_tokens_mask: List[int] = [int(x) for x in encoding["special_tokens_mask"][0].tolist()]

	gemma_to_spacy, spacy_to_gemma = _align_subwords_to_spacy(
		doc, offset_mapping, special_tokens_mask, valid_spacy_indices, char_shift,
	)

	# 計算非特殊 subword 數量（用於 num_gemma_tokens）
	num_gemma_tokens = sum(1 for x in special_tokens_mask if not x)

	# 建立相依關係中的父節點資訊（只處理有效範圍內的 tokens）
	spacy_parents: Dict[int, Optional[int]] = {}
	for token in doc:
		if token.i not in valid_spacy_indices:
			continue

		# 檢查 root：明確的 "ROOT" 依存關係或自循環
		if token.dep_ == "ROOT" or token.head.i == token.i:
			spacy_parents[int(token.i)] = None
		else:
			# 只有當 head 也在有效範圍內時才設定父節點
			if token.head.i in valid_spacy_indices:
				spacy_parents[int(token.i)] = int(token.head.i)
			else:
				# head 在範圍外，視為 root
				spacy_parents[int(token.i)] = None

	# 由 root 開始以 BFS 計算每個節點的層級。
	# Fallback: 若找不到 root，將第一個 token 視為 root。
	spacy_levels: Dict[int, int] = {}

	queue: deque[Tuple[int, int]] = deque()
	roots = [idx for idx, parent in spacy_parents.items() if parent is None]

	# Fallback: 若找不到 root，將第一個 token 視為 root
	if not roots and len(spacy_parents) > 0:
		roots = [min(spacy_parents.keys())]

	for idx in roots:
		spacy_levels[idx] = 0
		queue.append((idx, 0))

	while queue:
		current, level = queue.popleft()
		for child_idx, parent in spacy_parents.items():
			if parent == current and child_idx not in spacy_levels:
				spacy_levels[child_idx] = level + 1
				queue.append((child_idx, level + 1))

	# 從 parent-child 關係建立無向鄰接表
	spacy_adjacency: Dict[int, Set[int]] = {idx: set() for idx in spacy_parents}
	for child_idx, parent_idx in spacy_parents.items():
		if parent_idx is not None:
			spacy_adjacency[child_idx].add(parent_idx)
			spacy_adjacency[parent_idx].add(child_idx)

	# 預先計算每一層的所有 gemma tokens
	level_to_gemma_tokens: Dict[int, Set[int]] = {}
	for sp_idx, lvl in spacy_levels.items():
		if lvl not in level_to_gemma_tokens:
			level_to_gemma_tokens[lvl] = set()
		# 取得 spaCy token 對應的所有 gemma tokens
		gemma_indices = spacy_to_gemma.get(sp_idx, [])
		level_to_gemma_tokens[lvl].update(gemma_indices)

	return {
		"gemma_to_spacy": gemma_to_spacy,
		"spacy_to_gemma": spacy_to_gemma,
		"spacy_parents": spacy_parents,
		"spacy_adjacency": spacy_adjacency,
		"spacy_levels": spacy_levels,
		"num_gemma_tokens": num_gemma_tokens,
		"subword_to_input_idx": subword_to_input_idx,
		"level_to_gemma_tokens": level_to_gemma_tokens,
	}


def generate_allowed_coalitions(
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
	n_samples: Optional[int] = 1000,
	rng: Optional[random.Random] = None,
) -> List[Set[int]]:
	"""在句法樹上，以層級方式建立所有允許的 coalition。

	`n_samples` 是「整句」的總聯盟預算（與 connected_subgraph / random 對齊）。
	當所有層級 2^n - 1 加總不超過預算時完整列舉；超過時依「小層級全列舉、大層級
	平均分配剩餘預算後抽樣」的策略分配。預設 1000；傳 None 表示完整列舉。

	Args:
		syntax_map: 語法映射資訊
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
		n_samples: 整句允許的最大聯盟總數；None 表示完整列舉
		rng: 可選的隨機數產生器（測試可重現）
	"""

	spacy_to_gemma: Dict[int, List[int]] = syntax_map["spacy_to_gemma"]
	spacy_levels: Dict[int, int] = syntax_map["spacy_levels"]

	if rng is None:
		rng = random.Random(random.getrandbits(64))

	# 依照 level 將 spaCy tokens 分組
	level_to_spacy: Dict[int, List[int]] = {}
	for spacy_idx, level in spacy_levels.items():
		level_to_spacy.setdefault(level, []).append(spacy_idx)

	if not level_to_spacy:
		return [set()]

	max_level = max(level_to_spacy.keys())

	# 輔助函式：計算一組 spaCy token 索引所對應 Gemma subword token 的聯集
	def gemma_tokens_for_spacy(spacy_indices: List[int]) -> Set[int]:
		s: Set[int] = set()
		for spacy_idx in spacy_indices:
			tokens = spacy_to_gemma.get(spacy_idx, [])
			s.update(t for t in tokens if t in sentence_gemma_tokens)
		return s

	# 預收集每層資料；per_token_gemma 把每個 spaCy token 對應到的 Gemma token 集合
	# 算一次，後面組 coalition 用 set union 就好，避開 2^n 級重複的 dict 查詢。
	# 註：2^n 對大 n 會變極大整數，Python int 沒問題但要避免做 list(range(2^n))。
	level_records: List[Tuple[List[int], Set[int], int, int, List[Set[int]]]] = []
	precedent_acc: List[int] = []
	for level in range(0, max_level + 1):
		spacy_at_level = level_to_spacy.get(level, [])
		if not spacy_at_level:
			continue
		precedent_gemma = gemma_tokens_for_spacy(precedent_acc)
		per_token_gemma = [gemma_tokens_for_spacy([sp]) for sp in spacy_at_level]
		n = len(spacy_at_level)
		total_nonempty = (1 << n) - 1
		level_records.append((spacy_at_level, precedent_gemma, n, total_nonempty, per_token_gemma))
		precedent_acc.extend(spacy_at_level)

	total_all = sum(rec[3] for rec in level_records)

	# 預算分配：小層先處理，剩餘預算用「fair_share = remaining // remaining_levels」均分
	# 不超過該層 total_nonempty。小層自然吃不滿 fair_share，餘額透過 remaining_budget
	# 自動回流給後面的大層。
	if n_samples is None or total_all <= n_samples:
		level_budgets = [rec[3] for rec in level_records]
	else:
		level_budgets = [0] * len(level_records)
		order = sorted(range(len(level_records)), key=lambda i: level_records[i][3])
		remaining_budget = n_samples
		remaining_levels = len(level_records)
		for idx in order:
			fair_share = remaining_budget // remaining_levels
			level_total = level_records[idx][3]
			budget = min(level_total, max(1, fair_share))
			level_budgets[idx] = budget
			remaining_budget -= budget
			remaining_levels -= 1

	allowed_coalitions: List[Set[int]] = [set()]
	for (spacy_at_level, precedent_gemma, n, total_nonempty, per_token_gemma), budget in zip(level_records, level_budgets):
		if budget >= total_nonempty:
			for r in range(1, n + 1):
				for combo_indices in combinations(range(n), r):
					new_coalition = set(precedent_gemma)
					for i in combo_indices:
						new_coalition |= per_token_gemma[i]
					allowed_coalitions.append(new_coalition)
		elif budget > 0:
			seen_masks: Set[int] = set()
			max_attempts = budget * 4
			attempts = 0
			while len(seen_masks) < budget and attempts < max_attempts:
				mask = rng.randint(1, total_nonempty)
				attempts += 1
				if mask in seen_masks:
					continue
				seen_masks.add(mask)
				new_coalition = set(precedent_gemma)
				m = mask
				i = 0
				while m:
					if m & 1:
						new_coalition |= per_token_gemma[i]
					m >>= 1
					i += 1
				allowed_coalitions.append(new_coalition)

	return allowed_coalitions


def find_addable_tokens(
	coalition: Set[int],
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
) -> List[int]:
	"""找出可以加入當前聯盟的 token xi。

	條件：xi 所在層級之前的所有層級的所有 token 都必須在聯盟中。

	Args:
		coalition: 當前聯盟
		syntax_map: 語法映射資訊
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
	"""
	gemma_to_spacy = syntax_map["gemma_to_spacy"]
	spacy_levels = syntax_map["spacy_levels"]
	level_to_gemma_tokens = syntax_map["level_to_gemma_tokens"]

	# 只從當前句子的 tokens 中尋找候選
	candidate_gemma = sentence_gemma_tokens - coalition
	addable_gemma: List[int] = []

	# 遍歷所有當前聯盟以外的 token
	for gemma_idx in candidate_gemma:
		if gemma_idx not in gemma_to_spacy:
			continue
		# 對應的 spaCy token 索引
		spacy_idx = gemma_to_spacy[gemma_idx]

		# 取得當前 spaCy token 的層級
		current_level = spacy_levels.get(spacy_idx, 0)

		# 檢查所有淺層的 token 是否都已包含在聯盟中
		is_level_condition_met = True
		for l in range(current_level):
			tokens_at_l = level_to_gemma_tokens.get(l, set())
			# 如果這一層有 token 且不完全包含在聯盟中，則條件不滿足
			if tokens_at_l and not tokens_at_l.issubset(coalition):
				is_level_condition_met = False
				break

		if is_level_condition_met:
			addable_gemma.append(gemma_idx)

	return addable_gemma


def sample_connected_coalitions(
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
	n_samples: int = 200,
	rng: Optional[random.Random] = None,
) -> List[Set[int]]:
	"""以連通子圖方式採樣合法聯盟。

	將依存樹轉為無向圖，隨機採樣連通子圖作為聯盟。
	相比層級方式，root 可參與更多樣的聯盟組合。

	Args:
		syntax_map: 語法映射資訊（需包含 spacy_adjacency、spacy_to_gemma）
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
		n_samples: 採樣次數
		rng: 可選的隨機數產生器（用於測試可重現）

	Returns:
		採樣到的聯盟列表（包含空集合，已去重）
	"""
	if rng is None:
		rng = random.Random(random.getrandbits(64))

	spacy_adjacency: Dict[int, Set[int]] = syntax_map["spacy_adjacency"]
	spacy_to_gemma: Dict[int, List[int]] = syntax_map["spacy_to_gemma"]

	# 取得有 Gemma token 映射的有效 spaCy 節點
	valid_nodes = [
		sp_idx for sp_idx in spacy_adjacency
		if any(g in sentence_gemma_tokens for g in spacy_to_gemma.get(sp_idx, []))
	]

	if not valid_nodes:
		return [set()]

	n = len(valid_nodes)
	seen: Set[frozenset] = {frozenset()}  # 空集合一定包含
	result: List[Set[int]] = [set()]

	for _ in range(n_samples):
		# 隨機選種子節點
		seed = rng.choice(valid_nodes)
		target_size = rng.randint(1, n)

		# 從種子開始隨機擴張
		subgraph: Set[int] = {seed}
		frontier: List[int] = [
			nb for nb in spacy_adjacency.get(seed, set()) if nb in spacy_adjacency
		]

		while len(subgraph) < target_size and frontier:
			next_node = rng.choice(frontier)
			frontier.remove(next_node)
			if next_node in subgraph:
				continue
			subgraph.add(next_node)
			# 加入新鄰居到 frontier
			for nb in spacy_adjacency.get(next_node, set()):
				if nb not in subgraph and nb in spacy_adjacency:
					frontier.append(nb)

		# 將 spaCy 節點集合轉為 Gemma token 集合
		gemma_coalition: Set[int] = set()
		for sp_idx in subgraph:
			for g in spacy_to_gemma.get(sp_idx, []):
				if g in sentence_gemma_tokens:
					gemma_coalition.add(g)

		key = frozenset(gemma_coalition)
		if key not in seen:
			seen.add(key)
			result.append(gemma_coalition)

	return result


def sample_random_coalitions(
	sentence_gemma_tokens: Set[int],
	n_samples: int = 1000,
	rng: Optional[random.Random] = None,
) -> List[Set[int]]:
	"""不參考語法樹，仿 TokenSHAP `_generate_random_combinations` 隨機採樣聯盟。

	先加入 n 個 essential LOO subsets（每個少一個 token），再用 binary representation
	均勻隨機採樣其餘子集，總量上限為 n_samples。

	Args:
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合
		n_samples: 採樣數量上限（含 essentials 與空集合）
		rng: 可選的隨機數產生器（用於可重現）

	Returns:
		採樣到的聯盟列表（包含空集合，已去重）
	"""
	if rng is None:
		rng = random.Random(random.getrandbits(64))

	tokens = sorted(sentence_gemma_tokens)
	n = len(tokens)
	if n == 0:
		return [set()]

	seen: Set[frozenset] = {frozenset()}
	result: List[Set[int]] = [set()]

	# Essential LOO subsets：每個少一個 token
	for i in range(n):
		subset = set(tokens[:i] + tokens[i + 1:])
		key = frozenset(subset)
		if key not in seen:
			seen.add(key)
			result.append(subset)

	# Binary representation 均勻隨機採樣，排除 0（空）與 2^n - 1（全集）
	if n >= 2:
		upper = (1 << n) - 2  # 同時也是「不含空集合」的最大唯一非滿子集數
		# 防止 n 很小時無止境抽重複：把 attempts 上限與可採子集總數對齊
		max_attempts = min(max(1, n_samples * 10), upper * 2)
		attempts = 0
		while len(result) < n_samples and attempts < max_attempts:
			attempts += 1
			rand_int = rng.randint(1, upper)
			subset = {tokens[i] for i in range(n) if (rand_int >> i) & 1}
			key = frozenset(subset)
			if key not in seen:
				seen.add(key)
				result.append(subset)

	return result


def find_addable_tokens_random(
	coalition: Set[int],
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
) -> List[int]:
	"""random 策略下：任何不在 coalition 中的句內 token 皆可加入計算邊際貢獻。"""
	return list(sentence_gemma_tokens - coalition)


def find_addable_tokens_by_adjacency(
	coalition: Set[int],
	syntax_map: Dict[str, Any],
	sentence_gemma_tokens: Set[int],
) -> List[int]:
	"""依鄰接關係找出可加入當前聯盟的 token。

	條件：token 對應的 spaCy 節點與 coalition 中至少一個節點在依存樹上相鄰。
	空 coalition 時，所有有映射的 token 皆可加入。

	Args:
		coalition: 當前聯盟
		syntax_map: 語法映射資訊（需包含 spacy_adjacency）
		sentence_gemma_tokens: 當前句子包含的 Gemma token 索引集合

	Returns:
		可加入的 Gemma token 索引列表
	"""
	gemma_to_spacy: Dict[int, int] = syntax_map["gemma_to_spacy"]
	spacy_adjacency: Dict[int, Set[int]] = syntax_map["spacy_adjacency"]

	candidate_gemma = sentence_gemma_tokens - coalition

	# 空 coalition → 所有有映射的 token 皆可加入
	if not coalition:
		return [g for g in candidate_gemma if g in gemma_to_spacy]

	# 找出 coalition 對應的 spaCy 節點集合
	coalition_spacy: Set[int] = set()
	for g in coalition:
		if g in gemma_to_spacy:
			coalition_spacy.add(gemma_to_spacy[g])

	# 取所有鄰居節點
	neighbor_spacy: Set[int] = set()
	for sp_idx in coalition_spacy:
		neighbor_spacy.update(spacy_adjacency.get(sp_idx, set()))
	# 排除已在 coalition 中的 spaCy 節點
	neighbor_spacy -= coalition_spacy

	# 回傳鄰居的 Gemma token
	addable: List[int] = []
	for g in candidate_gemma:
		if g in gemma_to_spacy and gemma_to_spacy[g] in neighbor_spacy:
			addable.append(g)

	return addable
