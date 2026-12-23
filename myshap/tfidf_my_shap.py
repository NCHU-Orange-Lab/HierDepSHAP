"""TfidfMySHAP — TF-IDF cos-sim 版本的 MySHAP（_G ablation 專用）。

與 `my_shap.my_syntax_guidance.MySHAP` 的核心差異：
1. value function 改為「vLLM 生成 + TF-IDF cos-sim」（取代 logit-margin forward pass）
2. 因 vLLM 不支援 attention mask，coalition 對應的「不可見 word」是物理移除
   （重組成新的 prompt 字串再餵給 vLLM）
3. 工作層級從 Gemma subword 改為 spaCy word — 物理移除以 word 為原子單位才合理；
   coalition 結構（connected_subgraph / level / random）在 word level 上重新實作
   以保持與 Full 同款設計
4. 全部評估收集到單一 vLLM batch + 單次 TF-IDF fit，避免 vectorizer 跨 batch 漂移

保持的 MySHAP 設計：
- 句法樹引導的 coalition 採樣（connected_subgraph / level / random）
- LOO（leave-one-out）補強混合：`token_val = α·LOO + (1-α)·syntax_avg`
- Sentence-level Shapley + abs_sum 正規化合併到 word-level（直接 reuse `sentence_eval`）

無依賴 HF model（Phase 2 vLLM 階段使用，HF 已被 unload）。
"""

import logging
import random
import time
from collections import deque
from itertools import combinations
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import spacy

from .config import SentenceLevelConfig
from .sentence_eval import (
    _compute_exact_shapley,
    _compute_permutation_shapley,
    combine_sentence_and_token_shap,
)
from .tfidf_evaluation import (
    extract_token_strs,
    reconstruct_prompt_fast,
    tfidf_score_responses,
)

logger = logging.getLogger(__name__)


class TfidfMySHAP:
    """TF-IDF cos-sim 版本的 MySHAP，工作於 spaCy word 層級。"""

    _VALID_COALITION_STRATEGIES = {"level", "connected_subgraph", "random"}

    def __init__(
        self,
        vllm_model: Any,
        baseline_text: str,
        nlp: spacy.language.Language,
        sentence_level: Optional[SentenceLevelConfig] = None,
        enable_loo_supplement: bool = True,
        loo_alpha: float = 0.5,
        coalition_strategy: str = "connected_subgraph",
        n_coalition_samples: int = 1000,
    ):
        """初始化 TfidfMySHAP。

        Args:
            vllm_model: 已初始化的 vLLM 模型實例（必須提供 `generate_batch(List[str]) -> List[str]`）。
            baseline_text: 基準回覆，通常是完整 prompt 生成的 target_text。每個 coalition 的
                cos-sim 都是對它計算。
            nlp: spaCy 語言模型實例。
            sentence_level: 句子級 Shapley 設定，None 時使用預設（enable=True, max_exact=10, num_samples=200）。
            enable_loo_supplement: 是否啟用 LOO 補強。
            loo_alpha: LOO 加權混合比例，最終值 = α·LOO + (1-α)·syntax_avg。
            coalition_strategy: 聯盟生成策略（"level" / "connected_subgraph" / "random"）。
            n_coalition_samples: connected_subgraph / random 策略的採樣上限。
        """
        if coalition_strategy not in self._VALID_COALITION_STRATEGIES:
            raise ValueError(
                f"coalition_strategy 必須為 {self._VALID_COALITION_STRATEGIES} 之一，"
                f"收到 '{coalition_strategy}'"
            )
        if not (0.0 <= loo_alpha <= 1.0):
            raise ValueError(f"loo_alpha must be in [0, 1], got {loo_alpha}")

        self.vllm_model = vllm_model
        self.baseline_text = baseline_text
        self.nlp = nlp
        self.sentence_level = sentence_level or SentenceLevelConfig()
        self.enable_loo_supplement = enable_loo_supplement
        self.loo_alpha = loo_alpha
        self.coalition_strategy = coalition_strategy
        self.n_coalition_samples = n_coalition_samples

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def explain(self, prompt_text: str) -> Dict[str, Any]:
        """計算 prompt 的 TF-IDF cos-sim 版 SHAP word values。

        Returns:
            字典，包含：
            - words: spaCy token 文字列表
            - word_values: 每個 word 的最終 SHAP 值
            - sentence_shap: 若啟用 sentence_level 則為 {sent_idx: shapley}，否則 None
        """
        doc = self.nlp(prompt_text)
        sentences = list(doc.sents)
        n_sentences = len(sentences)
        words = [t.text for t in doc]
        n_words = len(words)
        if n_words == 0:
            return {"words": [], "word_values": [], "sentence_shap": None}

        all_word_indices = frozenset(range(n_words))
        eval_keys: Set[FrozenSet[int]] = {all_word_indices}
        loo_keys_by_word: Dict[int, FrozenSet[int]] = {}

        sentence_data = self._build_sentence_data(sentences)
        for sd in sentence_data:
            sent_set = set(sd["word_indices"])
            other_words = all_word_indices - sent_set
            sd["coalitions"] = self._generate_coalitions(sd, sent_set)

            coalitions_by_word: Dict[int, List[Set[int]]] = {w: [] for w in sent_set}
            for coalition in sd["coalitions"]:
                for w in self._find_addable_words(coalition, sd, sent_set):
                    coalitions_by_word[w].append(coalition)
            sd["coalitions_by_word"] = coalitions_by_word
            sd["other_words"] = other_words

            # 預先建構 (V(S), V(S∪{w})) 的 frozenset key 對，避免 aggregation loop 重算
            pair_keys_by_word: Dict[int, List[Tuple[FrozenSet[int], FrozenSet[int]]]] = {
                w: [] for w in sent_set
            }
            for w, coalitions in coalitions_by_word.items():
                for coalition in coalitions:
                    k_s = frozenset(other_words | coalition)
                    k_sw = k_s | {w}
                    pair_keys_by_word[w].append((k_s, k_sw))
                    eval_keys.add(k_s)
                    eval_keys.add(k_sw)
            sd["pair_keys_by_word"] = pair_keys_by_word

            if self.enable_loo_supplement:
                for w in sent_set:
                    key = all_word_indices - {w}
                    loo_keys_by_word[w] = key
                    eval_keys.add(key)

        use_sentence_level = self.sentence_level.enable and n_sentences > 1
        sentence_perms: List[List[int]] = []
        sentence_subsets: List[FrozenSet[int]] = []
        sentence_subset_keys: Dict[FrozenSet[int], FrozenSet[int]] = {}
        if use_sentence_level:
            sentence_subsets, sentence_perms = self._collect_sentence_subsets(n_sentences)
            for subset in sentence_subsets:
                kept = set()
                for s_idx in subset:
                    kept.update(sentence_data[s_idx]["word_indices"])
                key = frozenset(kept)
                sentence_subset_keys[subset] = key
                eval_keys.add(key)

        # 預抽 spaCy token 文字三元組，hot loop 跑 reconstruct_prompt_fast 時不再 attribute lookup
        token_strs = extract_token_strs(doc)
        eval_keys_list: List[FrozenSet[int]] = list(eval_keys)
        # 空字串會讓某些 vLLM backend 行為異常，用單空白佔位
        prompts = [
            reconstruct_prompt_fast(token_strs, set(k)) or " "
            for k in eval_keys_list
        ]

        logger.info(
            "[TfidfMySHAP] 共 %d 個 unique coalitions 待評估", len(eval_keys_list),
        )
        # HPC log 環境下 stderr 容易延遲，明顯標記 forward 起點供肉眼定位
        print(
            f"[TfidfMySHAP] 開始 vLLM forward {len(eval_keys_list)} 個 prompts...",
            flush=True,
        )

        # 一次餵全部 prompts 給 vLLM；continuous batching 由 vLLM 內部處理，外層分塊只會多 Python 開銷
        _t0 = time.time()
        responses = self.vllm_model.generate_batch(prompts)
        _forward_sec = time.time() - _t0
        print(
            f"[TfidfMySHAP] vLLM forward 完成 {_forward_sec / 60:.2f} 分鐘 "
            f"({len(eval_keys_list) / max(_forward_sec, 1e-6):.1f} prompt/s)",
            flush=True,
        )
        sims = tfidf_score_responses(self.baseline_text, responses)
        coalition_value: Dict[FrozenSet[int], float] = dict(zip(eval_keys_list, sims))

        word_values: List[float] = [0.0] * n_words
        token_shap_by_sentence: Dict[int, Dict[int, float]] = {}
        full_value = coalition_value[all_word_indices]

        for sd in sentence_data:
            sent_token_shap: Dict[int, float] = {}
            for w in sd["word_indices"]:
                pair_keys = sd["pair_keys_by_word"].get(w, [])
                marginals = [coalition_value[k_sw] - coalition_value[k_s] for k_s, k_sw in pair_keys]
                syntax_avg = (sum(marginals) / len(marginals)) if marginals else 0.0

                loo_marginal: Optional[float] = None
                if w in loo_keys_by_word:
                    loo_marginal = full_value - coalition_value[loo_keys_by_word[w]]

                sent_token_shap[w] = self._blend_score(syntax_avg, loo_marginal, bool(marginals))

            if use_sentence_level:
                token_shap_by_sentence[sd["sent_idx"]] = sent_token_shap
            else:
                for w, v in sent_token_shap.items():
                    word_values[w] = v

        sentence_shap: Optional[Dict[int, float]] = None
        if use_sentence_level:
            # sentence-level coalition 對應的 word 集合是「該子集所有句子 word 的聯集」，
            # 與 word-level coalition 共用同一個 coalition_value 表（key 是 word frozenset）
            sentence_value = {
                subset: coalition_value[sentence_subset_keys[subset]]
                for subset in sentence_subsets
            }
            if n_sentences <= self.sentence_level.max_exact_sentences:
                sentence_shap = _compute_exact_shapley(n_sentences, sentence_value)
            else:
                sentence_shap = _compute_permutation_shapley(
                    n_sentences, sentence_value, sentence_perms,
                )
            for w, v in combine_sentence_and_token_shap(
                sentence_shap, token_shap_by_sentence,
            ).items():
                word_values[w] = v

        return {
            "words": words,
            "word_values": word_values,
            "sentence_shap": sentence_shap,
        }

    def _blend_score(
        self,
        syntax_avg: float,
        loo_marginal: Optional[float],
        has_syntax: bool,
    ) -> float:
        """LOO 與 syntax 平均的 alpha-blend：兩者都有 → 加權合；只有一個 → 直接回傳。"""
        if loo_marginal is None:
            return syntax_avg
        if not has_syntax:
            return loo_marginal
        return self.loo_alpha * loo_marginal + (1.0 - self.loo_alpha) * syntax_avg

    # ------------------------------------------------------------------
    # 句子結構建立（spaCy word 層級）
    # ------------------------------------------------------------------
    def _build_sentence_data(self, sentences) -> List[Dict[str, Any]]:
        """為每個 sentence 建立 word-level 依存樹結構：parents、levels、adjacency。

        以 spaCy 的 dep_/head 結構為基礎，與 my_shap.syntax_coalition.create_syntax_mapping
        在 word level 上等價。
        """
        sentence_data: List[Dict[str, Any]] = []
        for sent_idx, sent in enumerate(sentences):
            sent_word_indices = [int(t.i) for t in sent]
            valid = set(sent_word_indices)
            parents: Dict[int, Optional[int]] = {}
            for token in sent:
                if token.dep_ == "ROOT" or token.head.i == token.i:
                    parents[int(token.i)] = None
                elif int(token.head.i) in valid:
                    parents[int(token.i)] = int(token.head.i)
                else:
                    parents[int(token.i)] = None

            levels: Dict[int, int] = {}
            queue: deque = deque()
            roots = [i for i, p in parents.items() if p is None]
            if not roots and parents:
                roots = [min(parents)]
            for r in roots:
                levels[r] = 0
                queue.append((r, 0))
            while queue:
                cur, lvl = queue.popleft()
                for c, p in parents.items():
                    if p == cur and c not in levels:
                        levels[c] = lvl + 1
                        queue.append((c, lvl + 1))

            adjacency: Dict[int, Set[int]] = {i: set() for i in parents}
            for c, p in parents.items():
                if p is not None:
                    adjacency[c].add(p)
                    adjacency[p].add(c)

            level_to_words: Dict[int, Set[int]] = {}
            for w, lvl in levels.items():
                level_to_words.setdefault(lvl, set()).add(w)

            sentence_data.append({
                "sent_idx": sent_idx,
                "word_indices": sent_word_indices,
                "parents": parents,
                "levels": levels,
                "adjacency": adjacency,
                "level_to_words": level_to_words,
            })
        return sentence_data

    # ------------------------------------------------------------------
    # Coalition 生成（word level）
    # ------------------------------------------------------------------
    def _generate_coalitions(self, sd: Dict[str, Any], valid_set: Set[int]) -> List[Set[int]]:
        if self.coalition_strategy == "connected_subgraph":
            return self._sample_connected_coalitions(sd, valid_set)
        if self.coalition_strategy == "random":
            return self._sample_random_coalitions(valid_set)
        return self._generate_allowed_coalitions(sd, valid_set)

    def _sample_connected_coalitions(
        self, sd: Dict[str, Any], valid_set: Set[int],
    ) -> List[Set[int]]:
        """word-level connected subgraph 採樣，對應 syntax_coalition.sample_connected_coalitions。"""
        adjacency = sd["adjacency"]
        valid_nodes = list(valid_set)
        if not valid_nodes:
            return [set()]
        n = len(valid_nodes)
        seen: Set[FrozenSet[int]] = {frozenset()}
        result: List[Set[int]] = [set()]

        for _ in range(self.n_coalition_samples):
            seed = random.choice(valid_nodes)
            target_size = random.randint(1, n)
            subgraph: Set[int] = {seed}
            frontier: List[int] = [
                nb for nb in adjacency.get(seed, set()) if nb in valid_set
            ]
            while len(subgraph) < target_size and frontier:
                nxt = random.choice(frontier)
                frontier.remove(nxt)
                if nxt in subgraph:
                    continue
                subgraph.add(nxt)
                for nb in adjacency.get(nxt, set()):
                    if nb not in subgraph and nb in valid_set:
                        frontier.append(nb)
            key = frozenset(subgraph)
            if key not in seen:
                seen.add(key)
                result.append(set(subgraph))
        return result

    def _sample_random_coalitions(self, valid_set: Set[int]) -> List[Set[int]]:
        """word-level 隨機採樣，對應 syntax_coalition.sample_random_coalitions。"""
        tokens = sorted(valid_set)
        n = len(tokens)
        if n == 0:
            return [set()]
        seen: Set[FrozenSet[int]] = {frozenset()}
        result: List[Set[int]] = [set()]
        for i in range(n):
            subset = set(tokens[:i] + tokens[i + 1:])
            k = frozenset(subset)
            if k not in seen:
                seen.add(k)
                result.append(subset)
        if n >= 2:
            upper = (1 << n) - 2
            attempts = 0
            max_attempts = min(max(1, self.n_coalition_samples * 10), upper * 2)
            while len(result) < self.n_coalition_samples and attempts < max_attempts:
                attempts += 1
                r = random.randint(1, upper)
                subset = {tokens[i] for i in range(n) if (r >> i) & 1}
                k = frozenset(subset)
                if k not in seen:
                    seen.add(k)
                    result.append(subset)
        return result

    def _generate_allowed_coalitions(
        self, sd: Dict[str, Any], valid_set: Set[int],
    ) -> List[Set[int]]:
        """word-level 層級式 coalition 生成，對應 syntax_coalition.generate_allowed_coalitions。

        受 self.n_coalition_samples 預算限制：所有層級 2^n - 1 加總超過預算時，
        小層先吃滿、大層平分剩餘預算後抽 binary mask，避免寬層 power-set 爆炸。
        """
        levels = sd["levels"]
        level_to: Dict[int, List[int]] = {}
        for w, l in levels.items():
            level_to.setdefault(l, []).append(w)
        if not level_to:
            return [set()]
        max_l = max(level_to)
        budget_total = self.n_coalition_samples

        level_records: List[Tuple[List[int], Set[int], int, int]] = []
        precedent_acc: List[int] = []
        for level in range(0, max_l + 1):
            at_level = level_to.get(level, [])
            if not at_level:
                continue
            precedent_set = set(precedent_acc)
            n = len(at_level)
            total_nonempty = (1 << n) - 1
            level_records.append((at_level, precedent_set, n, total_nonempty))
            precedent_acc.extend(at_level)

        total_all = sum(rec[3] for rec in level_records)

        if budget_total is None or total_all <= budget_total:
            level_budgets = [rec[3] for rec in level_records]
        else:
            level_budgets = [0] * len(level_records)
            order = sorted(range(len(level_records)), key=lambda i: level_records[i][3])
            remaining_budget = budget_total
            remaining_levels = len(level_records)
            for idx in order:
                fair_share = remaining_budget // remaining_levels
                level_total = level_records[idx][3]
                budget = min(level_total, max(1, fair_share))
                level_budgets[idx] = budget
                remaining_budget -= budget
                remaining_levels -= 1

        result: List[Set[int]] = [set()]
        for (at_level, precedent_set, n, total_nonempty), budget in zip(level_records, level_budgets):
            if budget >= total_nonempty:
                for r in range(1, n + 1):
                    for subset in combinations(at_level, r):
                        result.append(precedent_set | set(subset))
            elif budget > 0:
                seen_masks: Set[int] = set()
                max_attempts = budget * 4
                attempts = 0
                while len(seen_masks) < budget and attempts < max_attempts:
                    mask = random.randint(1, total_nonempty)
                    attempts += 1
                    if mask in seen_masks:
                        continue
                    seen_masks.add(mask)
                    new_coalition = set(precedent_set)
                    m = mask
                    i = 0
                    while m:
                        if m & 1:
                            new_coalition.add(at_level[i])
                        m >>= 1
                        i += 1
                    result.append(new_coalition)
        return result

    def _find_addable_words(
        self, coalition: Set[int], sd: Dict[str, Any], valid_set: Set[int],
    ) -> List[int]:
        if self.coalition_strategy == "connected_subgraph":
            return self._addable_by_adjacency(coalition, sd, valid_set)
        if self.coalition_strategy == "random":
            return list(valid_set - coalition)
        return self._addable_by_level(coalition, sd, valid_set)

    @staticmethod
    def _addable_by_adjacency(
        coalition: Set[int], sd: Dict[str, Any], valid_set: Set[int],
    ) -> List[int]:
        """空集合 → 全部 word 可加；否則只取 coalition 鄰居。對應 find_addable_tokens_by_adjacency。"""
        adjacency = sd["adjacency"]
        candidate = valid_set - coalition
        if not coalition:
            return list(candidate)
        neighbors: Set[int] = set()
        for w in coalition:
            neighbors.update(adjacency.get(w, set()))
        neighbors -= coalition
        return [w for w in candidate if w in neighbors]

    @staticmethod
    def _addable_by_level(
        coalition: Set[int], sd: Dict[str, Any], valid_set: Set[int],
    ) -> List[int]:
        """淺層 word 必須全部已包含才能加深層。對應 find_addable_tokens。"""
        levels = sd["levels"]
        level_to = sd["level_to_words"]
        addable: List[int] = []
        for w in valid_set - coalition:
            cur_l = levels.get(w, 0)
            ok = True
            for l in range(cur_l):
                tokens_at_l = level_to.get(l, set())
                if tokens_at_l and not tokens_at_l.issubset(coalition):
                    ok = False
                    break
            if ok:
                addable.append(w)
        return addable

    # ------------------------------------------------------------------
    # Sentence-level Shapley
    # ------------------------------------------------------------------
    def _collect_sentence_subsets(self, n_sentences: int):
        """根據 max_exact_sentences 決定 exact 列舉或排列抽樣。"""
        if n_sentences <= self.sentence_level.max_exact_sentences:
            subsets = [
                frozenset(subset)
                for size in range(n_sentences + 1)
                for subset in combinations(range(n_sentences), size)
            ]
            return subsets, []
        seen: Set[FrozenSet[int]] = {frozenset()}
        perms: List[List[int]] = []
        indices = list(range(n_sentences))
        for _ in range(self.sentence_level.num_samples):
            perm = indices.copy()
            random.shuffle(perm)
            perms.append(perm)
            cur: FrozenSet[int] = frozenset()
            for s in perm:
                cur = cur | {s}
                seen.add(cur)
        return list(seen), perms

