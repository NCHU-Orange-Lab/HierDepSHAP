"""TF-IDF cos-sim 評估工具，給 TfidfMySHAP（_G ablation）使用。"""

from typing import List, Sequence, Set, Tuple

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_token_strs(
    doc: spacy.tokens.Doc,
) -> List[Tuple[int, str, str]]:
    """從 spaCy doc 預先抽出 `(token.i, token.text, token.whitespace_)` 三元組。

    在 hot loop 中重複 attribute lookup（百萬次以上）會吃掉可觀的純 Python 時間，
    建議呼叫端只跑一次後傳給 reconstruct_prompt_fast。
    """
    return [(int(t.i), t.text, t.whitespace_) for t in doc]


def reconstruct_prompt_fast(
    token_strs: Sequence[Tuple[int, str, str]],
    kept_word_indices: Set[int],
) -> str:
    """以預抽 token 三元組重組 prompt 字串。被移除的 word 連同後置空白一起拋棄。"""
    parts: List[str] = []
    for tok_i, text, ws in token_strs:
        if tok_i in kept_word_indices:
            parts.append(text)
            parts.append(ws)
    return "".join(parts).strip()


def reconstruct_prompt_from_kept_words(
    doc: spacy.tokens.Doc,
    kept_word_indices: Set[int],
) -> str:
    """便利版本：保留 word 索引集合 → prompt 字串。供測試與小量呼叫使用。

    hot loop 改走 `extract_token_strs` + `reconstruct_prompt_fast` 以減少
    spaCy attribute lookup 開銷。
    """
    return reconstruct_prompt_fast(extract_token_strs(doc), kept_word_indices)


def tfidf_score_responses(baseline_text: str, responses: List[str]) -> List[float]:
    """以 (baseline + responses) 一次 fit TF-IDF，回傳 baseline 對每個 response 的 cos-sim。

    與 `token_shap/base.py:TfidfTextVectorizer` 同口徑（per-call fit、無詞彙剪枝），
    但保持 sparse matrix 計算 cos-sim，可支援數萬筆 coalition 而不爆 RAM。
    """
    if not responses:
        return []
    # baseline 為空時 sklearn 會 raise；用單一空白佔位避免 vocab 為空
    safe_baseline = baseline_text if baseline_text and baseline_text.strip() else " "
    safe_responses = [r if r and r.strip() else " " for r in responses]

    matrix = TfidfVectorizer().fit_transform([safe_baseline] + safe_responses)
    sims = cosine_similarity(matrix[0], matrix[1:]).flatten()
    return [float(s) for s in sims]
