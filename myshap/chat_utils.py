# my_shap/chat_utils.py

"""聊天模板偵測的共用工具。"""

COMMON_CHAT_MARKERS = (
    "[INST]", "[/INST]",
    "<|user|>", "<|assistant|>", "<|system|>",
    "<|im_start|>", "<|im_end|>",
    "<start_of_turn>", "<end_of_turn>",
    "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
)


def is_already_chat_formatted(prompt: str) -> bool:
    """偵測 prompt 是否已套用 chat template。"""
    return any(marker in prompt for marker in COMMON_CHAT_MARKERS)


def extract_harmony_final(text: str) -> str:
    """從 Harmony 格式的模型輸出中擷取 final channel 的答案文字。

    gpt-oss 等使用 OpenAI Harmony 格式的模型，輸出會先在 analysis channel
    產生推理過程，再切換到 final channel 輸出答案。特殊 token（<|channel|>、
    <|message|> 等）被 skip_special_tokens 剝除後，channel 切換標記會退化為
    字面文字「assistantfinal」。

    非 Harmony 格式（如 Gemma）的輸出不含此標記，原樣回傳。
    """
    marker = "assistantfinal"
    if marker in text:
        return text.split(marker)[-1].strip()
    return text
