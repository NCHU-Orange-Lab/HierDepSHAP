# my_shap.base.py

from typing import Optional, List
from abc import ABC, abstractmethod
from collections.abc import Mapping

import logging as _logging
import torch
from transformers import AutoConfig
from transformers import logging

from .chat_utils import is_already_chat_formatted

logging.set_verbosity_error() # 將 transformers 的日誌級別設為 ERROR，以忽略所有警告 (WARNING) 訊息
_logging.getLogger("torch._dynamo").setLevel(_logging.ERROR)  # 隱藏 torch.compile 的 graph break / recompile 警告


def _dtype_kwarg_name() -> str:
    """依 transformers 主版本回傳 from_pretrained 的 dtype 參數名稱。

    transformers v5 起將 `torch_dtype` 改名為 `dtype`，
    此函數讓同一份代碼在 v4 / v5 環境都能運作。
    """
    import transformers

    major = int(transformers.__version__.split(".", 1)[0])
    return "dtype" if major >= 5 else "torch_dtype"


class ModelBase(ABC):
    """所有文字模型的基底類別。"""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """從模型產出純文字回應。"""
        raise NotImplementedError


class _LocalModelMixin:
    """FixedLocalModel 與 FastLocalModel 共用的生成邏輯。"""

    def _build_generate_inputs(self, prompt: str) -> dict:
        """將 prompt 轉為模型輸入 tensor dict。"""
        has_chat_template = bool(getattr(self.tokenizer, "chat_template", None))
        already_chat_formatted = is_already_chat_formatted(prompt)
        if has_chat_template and not already_chat_formatted:
            try:
                messages = [{"role": "user", "content": prompt}]
                batch = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                # transformers v5 回傳 BatchEncoding（UserDict 子類，非 dict），
                # 用 Mapping 同時涵蓋 dict 與 BatchEncoding
                if isinstance(batch, Mapping):
                    inputs = {k: v.to(self.model.device) for k, v in batch.items()}
                    print(f"⚠️已套用聊天模板進行分詞1。dict")
                else:
                    input_ids = batch.to(self.model.device)
                    attention_mask = torch.ones_like(input_ids, device=self.model.device)
                    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
                    print(f"✅已套用聊天模板進行分詞2。tensor")
            except Exception as e:
                inputs = self.tokenizer(prompt, return_tensors="pt")
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                print(f"⚠️套用聊天模板失敗，退回純文字分詞: {e}")
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            if has_chat_template and already_chat_formatted:
                print("ℹ️輸入已是聊天格式，略過套模板。")
            else:
                print("ℹ️未偵測到聊天模板，改用純文字分詞。")
        return inputs

    def _build_eos_ids(self) -> List[int]:
        """收集所有可能的停止 token id。"""
        eos_ids: List[int] = []
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_ids.append(int(self.tokenizer.eos_token_id))
        for tok in ("<end_of_turn>", "<|eot_id|>", "<eos>", "<|endoftext|>"):
            try:
                tid = self.tokenizer.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid != -1 and tid not in eos_ids:
                    eos_ids.append(tid)
            except Exception:
                pass
        return eos_ids

    def _do_generate(self, prompt: str) -> str:
        """共用的生成流程：分詞 → generate → 解碼。"""
        inputs = self._build_generate_inputs(prompt)
        input_length = inputs["input_ids"].shape[1]
        eos_ids = self._build_eos_ids()

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": eos_ids if eos_ids else self.tokenizer.eos_token_id,
        }
        if gen_kwargs.get("do_sample", False) and self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        outputs = self.model.generate(**inputs, **gen_kwargs)
        generated_tokens = outputs[0][input_length:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


class FixedLocalModel(_LocalModelMixin, ModelBase):
    """強制使用 eager attention 實作的本地因果語言模型封裝器。"""

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        device: str = "auto",
        torch_dtype: Optional[str] = "bfloat16",
        **model_kwargs,
    ):
        super().__init__(model_name)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.model = None
        self.tokenizer = None
        self.torch_dtype = getattr(torch, torch_dtype) if torch_dtype else None
        self.model_kwargs = model_kwargs
        self._initialize_model()

    def _initialize_model(self):
        """初始化模型與分詞器並啟用 eager attention 實作。"""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, logging as hf_logging

            hf_logging.set_verbosity_error() # 隱藏 transformers 的警告訊息

            # 強制使用 eager attention 實現以確保 attention_weights 可用
            self.model_kwargs["attn_implementation"] = "eager"

            config = AutoConfig.from_pretrained(self.model_name)
            config.output_attentions = True

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                config=config,
                device_map=self.device,
                **{_dtype_kwarg_name(): self.torch_dtype},
                **self.model_kwargs,
            )
        except Exception as e:
            raise ImportError(f"Error initializing model: {str(e)}")

    def generate(self, prompt: str) -> str:
        """生成文字，若 tokenizer 提供聊天模板則自動套用。"""
        return self._do_generate(prompt)


class FastLocalModel(_LocalModelMixin, ModelBase):
    """使用高效 attention 實作的本地模型，不輸出注意力矩陣。

    優先使用 flash_attention_2（需安裝 flash-attn 套件），
    若不可用則自動退回 PyTorch 內建的 sdpa（Scaled Dot-Product Attention）。
    """

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        device: str = "auto",
        torch_dtype: Optional[str] = "bfloat16",
        compile_model: bool = False,
        **model_kwargs,
    ):
        super().__init__(model_name)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.model = None
        self.tokenizer = None
        self.torch_dtype = getattr(torch, torch_dtype) if torch_dtype else None
        self.compile_model = compile_model
        self.model_kwargs = model_kwargs
        self._initialize_model()

    @staticmethod
    def _detect_best_attn(model_type: str = "") -> str:
        """偵測可用的最快 attention 實作，對不支援的架構退回 eager。

        gpt-oss 使用 attention sinks，FlashAttention-2 不支援（輸出會錯亂）、
        sdpa 尚未實作，只能使用 eager。
        """
        if model_type == "gpt_oss":
            return "eager"
        if model_type == "gemma4":
            # Gemma 4 的 attention head 維度超過 256，超出 FlashAttention-2 上限
            return "sdpa"
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            return "sdpa"

    def _initialize_model(self):
        """初始化模型與分詞器，自動選擇最快的 attention 實作。"""
        from transformers import AutoTokenizer, AutoModelForCausalLM, logging as hf_logging

        hf_logging.set_verbosity_error()

        config = AutoConfig.from_pretrained(self.model_name)
        model_type = getattr(config, "model_type", "")

        attn_impl = self.model_kwargs.pop("attn_implementation", None)
        if attn_impl is None:
            attn_impl = self._detect_best_attn(model_type)
        self.model_kwargs["attn_implementation"] = attn_impl
        print(f"FastLocalModel: 使用 attn_implementation={attn_impl!r}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map=self.device,
            **{_dtype_kwarg_name(): self.torch_dtype},
            **self.model_kwargs,
        )

        if self.compile_model:
            # gpt-oss（MoE）在 torch.compile 下遇到新輸入形狀時，inductor 生成的
            # kernel 會觸發 CUDA illegal memory access，因此強制跳過編譯
            if model_type == "gpt_oss":
                print("FastLocalModel: gpt-oss 不支援 torch.compile，已自動停用。")
            else:
                self.model = torch.compile(self.model, dynamic=True)

    def generate(self, prompt: str) -> str:
        """生成文字，若 tokenizer 提供聊天模板則自動套用。"""
        return self._do_generate(prompt)
