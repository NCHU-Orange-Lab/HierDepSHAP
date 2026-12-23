from math import ceil

from transformers import PreTrainedModel
import torch
import torch.nn.functional as F

def create_neg_cross_entropy_scorer(model: PreTrainedModel, baseline_text_ids: torch.Tensor):
    """
    這是一個工廠函式 (factory function)，它會返回一個配置好的價值函數。
    這樣可以避免在每次呼叫時都重新傳遞 model 和 baseline_text_ids。
    """
    def value_func_neg_cross_entropy(input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """
        計算在給定 input_ids 和 attention_mask 的條件下，
        生成 baseline_text_ids 的 neg_CE。

        - 若輸入為單筆 (1D)，回傳 float。
        - 若輸入為批次 (2D)，回傳 shape [B] 的 tensor（每筆 coalition 一個分數）。
        """
        # 確保輸入在正確的 device 上
        device = model.device
        # input_ids 和 attention_mask 來自 MySHAP，通常是 1D tensor (seq_len)
        # 我們需要添加 batch 維度 -> (1, seq_len)
        input_was_1d = (input_ids.dim() == 1)
        mask_was_1d = (attention_mask.dim() == 1)

        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
            
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        
        # 處理 labels
        # 目標文本通常是單筆，batch 推論時要在 batch 維度上展開
        if baseline_text_ids.dim() == 1:
            labels = baseline_text_ids.unsqueeze(0)  # [1, T]
        else:
            labels = baseline_text_ids
        labels = labels.to(device)

        batch_size = input_ids.shape[0]
        if labels.shape[0] == 1 and batch_size > 1:
            labels = labels.expand(batch_size, -1)
        elif labels.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: input_ids batch={batch_size}, labels batch={labels.shape[0]}"
            )

        # 將 labels 拼接到 input_ids 的後面
        # Model input: [Prompt, Target]
        combined_input_ids = torch.cat([input_ids, labels], dim=1)
        
        # Attention mask 也需要拼接：Prompt 部分用傳入的 mask，Target 部分全為 1 (可見)
        combined_attention_mask = torch.cat([
            attention_mask, 
            torch.ones((attention_mask.shape[0], labels.shape[1]), device=device, dtype=attention_mask.dtype)
        ], dim=1)
        
        # 建立 loss_mask (labels for calculation)
        # Prompt 部分不計算 loss (-100)，Target 部分計算 loss (labels)
        loss_mask_labels = torch.full((input_ids.shape[0], input_ids.shape[1]), -100, device=device, dtype=labels.dtype)
        combined_labels = torch.cat([loss_mask_labels, labels], dim=1)

        with torch.no_grad():
            outputs = model(
                input_ids=combined_input_ids,
                attention_mask=combined_attention_mask,
            )

            # 以 token-level unreduced loss 計算每筆樣本的平均 CE（忽略 -100）
            logits = outputs.logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = combined_labels[:, 1:].contiguous()

            flat_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
                ignore_index=-100,
            )
            token_loss = flat_loss.view(shift_labels.size(0), -1)
            valid_mask = (shift_labels != -100).to(token_loss.dtype)
            denom = valid_mask.sum(dim=1).clamp(min=1.0)
            per_sample_ce = (token_loss * valid_mask).sum(dim=1) / denom
            neg_ce = -per_sample_ce

        if input_was_1d and mask_was_1d:
            return float(neg_ce[0].item())
        return neg_ce
    
    return value_func_neg_cross_entropy


def create_logit_margin_scorer(
    model: PreTrainedModel,
    baseline_text_ids: torch.Tensor,
    margin_pooling: str = "below_mean",
    bottom_ratio: float = 0.6,
):
    """
    工廠函式：建立基於 logit margin 的價值函數。

    Logit margin = target_logit - max_other_logit，衡量模型對正確 token 的「確定性」。
    相較於 neg-CE，對長 target 中關鍵 position 的信號更敏銳。

    Parameters
    ----------
    model : PreTrainedModel
        語言模型。
    baseline_text_ids : torch.Tensor
        目標文本的 token ids，shape [T]。
    margin_pooling : str
        聚合策略：
        - "mean"：所有 position 的 margin 平均。
        - "min_margin"：取 bottom_ratio 比例最小 margin 的平均，聚焦最不確定的 position。
        - "below_mean"：先算所有 position 的 margin 平均，再只取低於該平均的 position 重新平均（預設）。
    bottom_ratio : float
        margin_pooling="min_margin" 時，取最小 margin 的比例。
    """
    if margin_pooling not in ("mean", "min_margin", "below_mean"):
        raise ValueError(f"不支援的 margin_pooling 策略：{margin_pooling!r}")
    if not (0.0 < bottom_ratio <= 1.0):
        raise ValueError(f"bottom_ratio 必須在 (0, 1] 範圍內，目前: {bottom_ratio}")

    def value_func_logit_margin(input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """
        計算在給定 input_ids 和 attention_mask 的條件下，
        生成 baseline_text_ids 的 logit margin 分數。

        - 若輸入為單筆 (1D)，回傳 float。
        - 若輸入為批次 (2D)，回傳 shape [B] 的 tensor。
        """
        device = model.device
        input_was_1d = (input_ids.dim() == 1)
        mask_was_1d = (attention_mask.dim() == 1)

        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        # 處理 labels
        if baseline_text_ids.dim() == 1:
            labels = baseline_text_ids.unsqueeze(0)
        else:
            labels = baseline_text_ids
        labels = labels.to(device)

        batch_size = input_ids.shape[0]
        if labels.shape[0] == 1 and batch_size > 1:
            labels = labels.expand(batch_size, -1)
        elif labels.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: input_ids batch={batch_size}, labels batch={labels.shape[0]}"
            )

        # 組合 input + target，跑 forward pass
        combined_input_ids = torch.cat([input_ids, labels], dim=1)
        combined_attention_mask = torch.cat([
            attention_mask,
            torch.ones((batch_size, labels.shape[1]), device=device, dtype=attention_mask.dtype)
        ], dim=1)

        prompt_len = input_ids.shape[1]
        target_len = labels.shape[1]

        with torch.no_grad():
            # 只保留最後 target_len+1 個位置的 logits（涵蓋 prompt 最後一格 + target 前 target_len-1 格），
            # 避免 lm_head 對整個 seq 投影到 vocab 造成 VRAM 暴增（長 seq × 大 vocab 時可省 90%+ 記憶體）。
            keep_n = target_len + 1
            outputs = model(
                input_ids=combined_input_ids,
                attention_mask=combined_attention_mask,
                logits_to_keep=keep_n,
            )
            logits = outputs.logits  # [B, keep_n, V]

            # 取 target 部分的 logits（shift 對齊：position i 預測 token i+1）
            # 切片過後，原 prompt_len-1 對應到新 index 0
            target_logits = logits[:, 0: target_len, :]  # [B, T, V]
            target_ids = labels  # [B, T]

            # 計算每個 position 的 margin
            # target_logit: 正確 token 的 logit
            target_logit = target_logits.gather(2, target_ids.unsqueeze(2)).squeeze(2)  # [B, T]

            # max_other: 把 target logit 設為 -inf 再取 max
            masked_logits = target_logits.scatter(2, target_ids.unsqueeze(2), float("-inf"))
            max_other = masked_logits.max(dim=2).values  # [B, T]

            margin = target_logit - max_other  # [B, T]

            # 聚合
            if margin_pooling == "mean":
                scores = margin.mean(dim=1)  # [B]
            elif margin_pooling == "below_mean":
                # 先算所有 position 的 margin 平均，再只取低於該平均的 position 重新平均
                mean_margin = margin.mean(dim=1, keepdim=True)
                mask = (margin < mean_margin).to(margin.dtype)
                denom = mask.sum(dim=1).clamp(min=1.0)
                scores = (mask * margin).sum(dim=1) / denom  # [B]
            else:  # min_margin
                k = max(1, ceil(target_len * bottom_ratio))
                # topk largest=False 取最小的 k 個
                bottom_margins = torch.topk(margin, k=k, dim=1, largest=False).values  # [B, k]
                scores = bottom_margins.mean(dim=1)  # [B]

        if input_was_1d and mask_was_1d:
            return float(scores[0].item())
        return scores

    return value_func_logit_margin
