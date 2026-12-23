"""MySHAP 設定用 dataclass

將 MySHAP 的跨句子重要度調整與遠端遮罩相關參數分組封裝。
純設定值，不含運行時狀態（如 selector、attention matrix）。
"""

from dataclasses import dataclass

_VALID_STRATEGIES = {"above_avg", "top_k", "all"}
_VALID_MODES = {"importance_transfer", "importance_weighted_transfer", "attention_weighted"}
_VALID_ATTENTION_TYPES = {
    "first_layer", "last_layer", "all_layers", "rollout", "flow",
    "bert_first_layer", "bert_last_layer", "bert_all_layers", "bert_rollout", "bert_flow",
}
_VALID_PARTNER_STRATEGIES = {"above_avg", "top_k", "threshold"}


def _check(name: str, value: str, valid: set) -> None:
    """驗證參數值是否在允許範圍內。"""
    if value not in valid:
        raise ValueError(f"Invalid {name}: '{value}'. Must be one of {valid}")


@dataclass
class CrossSentenceConfig:
    """跨句子重要度調整相關設定。"""

    enable: bool = False
    strategy: str = "above_avg"
    top_k: int = 1
    mode: str = "attention_weighted"
    alpha: float = 1.0
    attention_matrix_type: str = "all_layers"

    def __post_init__(self) -> None:
        """驗證策略、模式與注意力矩陣類型的合法性。"""
        _check("strategy", self.strategy, _VALID_STRATEGIES)
        _check("mode", self.mode, _VALID_MODES)
        _check("attention_matrix_type", self.attention_matrix_type, _VALID_ATTENTION_TYPES)


@dataclass
class RemoteMaskConfig:
    """遠端遮罩相關設定。"""

    enable: bool = False
    partner_strategy: str = "above_avg"
    top_k: int = 1
    threshold: float = 0.01

    def __post_init__(self) -> None:
        """驗證夥伴篩選策略的合法性。"""
        _check("partner_strategy", self.partner_strategy, _VALID_PARTNER_STRATEGIES)


@dataclass
class SentenceLevelConfig:
    """句子層級 Shapley 值設定。

    啟用後先計算句子級 Shapley value，再依句內 token SHAP 按比例分配。
    與 CrossSentenceConfig.enable 互斥，不可同時啟用。
    """

    enable: bool = True
    max_exact_sentences: int = 10  # 超過此數量改用排列抽樣
    num_samples: int = 100         # 排列抽樣的樣本數

    def __post_init__(self) -> None:
        """驗證參數合法性。"""
        if self.max_exact_sentences < 1:
            raise ValueError(f"max_exact_sentences 必須 >= 1，收到 {self.max_exact_sentences}")
        if self.max_exact_sentences > 20:
            raise ValueError(f"max_exact_sentences 不可超過 20（2^20 = 1M 子集），收到 {self.max_exact_sentences}")
        if self.num_samples < 1:
            raise ValueError(f"num_samples 必須 >= 1，收到 {self.num_samples}")
