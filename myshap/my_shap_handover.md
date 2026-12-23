# MySHAP 模組交接文件

本文件說明 `my_shap/` 模組的整體架構、核心流程與各檔案職責，供後續接手的人快速上手。閱讀前建議先看根目錄 `CLAUDE.md` 的 Project Overview 與 `document/` 內的方法論文件。

> **重要：哪些功能有用在論文、哪些沒有**
>
> 論文實際使用的主線是「**句法引導聯盟 + 句子層級兩層階層式 SHAP + LOO 補充**」。以下功能的程式碼仍保留在 repo 中且有測試，但**並未在論文實驗中使用**，接手時可以先略過、也不需要維護：
>
> - **BERT 注意力矩陣**（`bert_attention_matrices.py`、`bert_attention_remap.py`，以及 `bert_*` 系列的 `attention_matrix_type`）
> - **遠端 token 遮罩**（`RemoteMaskConfig`、`coalition_eval.py` 中的 `_find_remote_partners` 等）
> - **跨句子重要度後處理**（`CrossSentenceConfig`、`MySHAP._add_cross_sentence_importance`、`remote_coalition.py`）——此功能與句子層級 SHAP 互斥，論文主線採用後者，故此路徑預設關閉
>
> 這些是研究過程中的探索性設計，後來被句子層級階層式 SHAP 取代。細節見文末「未使用功能」一節。

---

## 一、MySHAP 是什麼

MySHAP 是一個針對 decoder-only LLM（實驗上以 Gemma-3-4b-it 為主）的 token 歸因方法，核心想法有三：

1. **句法引導聯盟（syntax-guided coalitions）**：不像 TokenSHAP 對所有 token 隨機採樣 2^N 個子集，MySHAP 用 spaCy 依存句法樹限制聯盟形狀——只採樣句法上「連通」的 token 子集（`connected_subgraph` 策略），讓聯盟語意上更合理、採樣更有效率。
2. **兩層階層式 SHAP（hierarchical SHAP）**：長文本先切句，第一層算「句子級」Shapley 值（整句當成一個 player），第二層在句內算 token 級 SHAP，最後把句子級分數按 token 級分數的比例（abs_sum 正規化）分配下去。這避免了跨句 token 聯盟的組合爆炸。
3. **LOO 補充（Leave-One-Out supplement）**：句法聯盟採樣可能對某些 token 覆蓋不足，因此額外做一次 LOO 測量（單獨遮掉該 token），最終值 = `loo_alpha * LOO值 + (1 - loo_alpha) * 聯盟平均邊際貢獻`。

「遮蔽」的實作方式是把 attention mask 對應位置設為 0（token 仍在序列中，只是不可見），而不是物理移除 token，因此 token 位置對齊不會被破壞。

價值函數（value function）衡量「在某個 coalition 可見的條件下，模型生成 baseline 回應的分數」，目前主要使用 logit margin scorer。

## 二、核心流程（`MySHAP.explain`）

主入口是 `my_syntax_guidance.py` 的 `MySHAP` 類別，`explain(prompt)` 的流程如下：

1. **Chat template 處理**：`_build_chat_model_prompt` 把原始 prompt 套上 chat template（若 tokenizer 有且 prompt 尚未是聊天格式，由 `chat_utils.is_already_chat_formatted` 判斷），並計算 `char_shift`——原始 prompt 在模板化字串中的字元偏移，後續所有 spaCy 對齊都要加上這個偏移。
2. **Tokenize 與索引映射**：`_tokenize_prompt` 建立 `subword_to_input_idx`（排除特殊 token 後的 subword 索引 → 完整 input_ids 位置）。之後所有 SHAP 計算都以「非特殊 subword 索引」為單位。
3. **spaCy 切句與句法映射**：對每個句子呼叫 `syntax_coalition.create_syntax_mapping` 建立 subword ↔ spaCy word 對齊（基於 char span 最大重疊）與句法樹結構。
4. **聯盟生成**：依 `coalition_strategy` 為每句生成 allowed coalitions：
   - `connected_subgraph`（論文主線、預設）：`sample_connected_coalitions`，在依存樹上採樣連通子圖，`n_coalition_samples` 控制數量（預設 1000）
   - `level`：`generate_allowed_coalitions`，依句法層級生成
   - `random`：`sample_random_coalitions`，純隨機子集（消融用 baseline）
5. **句子級 Shapley**（`sentence_level.enable=True` 且句數 > 1 時）：`sentence_eval.explain_sentence_level` 把每句當一個 player 算 Shapley 值；句數 ≤ `max_exact_sentences`（預設 10）時精確枚舉 2^S 子集，否則用排列抽樣（`num_samples`，預設 100）。
6. **逐句 token 級 SHAP**：對每句呼叫 `coalition_eval.explain_single_sentence`，批次評估所有 coalition 的 value（batch size 由 `combo_batch_size` 控制），累積每個 token 的邊際貢獻，並做 LOO 補充。回傳三組值：`mixed`（套用 loo_alpha 後）、`syntax_avg`（純聯盟）、`loo_values`（純 LOO）——保留三組是為了 loo_alpha 敏感度消融實驗可以在外部重新混合。
7. **兩層合併**：`sentence_eval.combine_sentence_and_token_shap` 把句子級分數按句內 token 分數比例（絕對值總和正規化）分配到 token。
8. **Word 級聚合**：`_aggregate_to_word_level` 把 subword 值加總到 spaCy word。

回傳的 dict 包含 `subword_tokens/values`、`word_tokens/values`，以及 coalition/loo 兩組原始量測的對應欄位，啟用句子層級時另含 `sentence_shap`。

## 三、檔案職責一覽

### 論文主線會用到的檔案

| 檔案                      | 行數 | 職責                                                                                                                                                                          |
| ------------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `my_syntax_guidance.py` | ~570 | `MySHAP` 主解釋器：流程編排、chat template、word 聚合                                                                                                                       |
| `syntax_coalition.py`   | ~530 | subword↔spaCy 對齊、句法映射、三種聯盟生成策略、addable token 判斷                                                                                                           |
| `coalition_eval.py`     | ~430 | 單句 SHAP 核心：`explain_single_sentence`（遮罩建構、批次評估、快取、邊際貢獻累積、LOO 補充）                                                                               |
| `sentence_eval.py`      | ~300 | 句子級 Shapley（精確枚舉 / 排列抽樣）與兩層合併                                                                                                                               |
| `eval_utils.py`         | ~50  | `normalize_value_output`（統一 value_func 回傳格式）、背景 token 計算                                                                                                       |
| `value_func.py`         | ~220 | 價值函數工廠：`create_neg_cross_entropy_scorer`、`create_logit_margin_scorer`（支援 `mean` / `min_margin` pooling；**論文主要用 logit margin**）                |
| `config.py`             | ~75  | 三個設定 dataclass：`SentenceLevelConfig`（主線用）、`CrossSentenceConfig` 與 `RemoteMaskConfig`（未用於論文）                                                          |
| `chat_utils.py`         | ~30  | chat 格式偵測、gpt-oss Harmony final channel 擷取                                                                                                                             |
| `base.py`               | ~245 | `ModelBase` / `FixedLocalModel` / `FastLocalModel` 模型封裝（chat-template-aware 生成、transformers v5 dtype 參數相容）                                                 |
| `my_syntax_plot.py`     | ~655 | 可視化：`visualize_my_shap` 一站式出圖（色彩正規化支援 minmax / two_slope / gaussian）                                                                                      |
| `tfidf_my_shap.py`      | ~520 | `TfidfMySHAP`：_G 消融專用變體——value function 改為「vLLM 生成 + TF-IDF cos-sim」，因 vLLM 不支援 attention mask，不可見 word 為**物理移除**，工作層級為 spaCy word |
| `tfidf_evaluation.py`   | ~60  | TF-IDF cos-sim 評估工具，供`TfidfMySHAP` 使用                                                                                                                               |
| `attention_matrices.py` | ~315 | Gemma 注意力矩陣建構（first/last/all layers、rollout、flow）※僅在跨句子/遠端遮罩功能啟用時使用，論文主線不會走到                                                             |

### 未用於論文的檔案（保留但可略過）

| 檔案                           | 職責                                                                                  |
| ------------------------------ | ------------------------------------------------------------------------------------- |
| `bert_attention_matrices.py` | BERT 注意力矩陣建構（複用`attention_matrices.py` 的共用函數，含 BERT 專屬輸入處理） |
| `bert_attention_remap.py`    | BERT→Gemma token 對齊與矩陣重映射（`normalize_rows(A @ B_bert @ A^T)`）            |
| `remote_coalition.py`        | `RemoteCoalitionSelector`：注意力矩陣建構分派 + 跨句子關聯 token 篩選               |

## 四、關鍵設定與參數

`MySHAP.__init__` 的重要參數（論文主線設定）：

- `value_func`：接受 `(input_ids, attention_mask)` 回傳標量（或批次 tensor）的價值函數，用 `value_func.py` 的工廠建立
- `coalition_strategy="connected_subgraph"`、`n_coalition_samples=1000`
- `enable_loo_supplement=True`、`loo_alpha=0.5`
- `sentence_level=SentenceLevelConfig(enable=True)`（預設即啟用）
- `combo_batch_size`：coalition 批次評估大小，依 GPU 記憶體調整（例：5090 用 32）

互斥限制：`sentence_level.enable` 與 `cross_sentence.enable` 不可同時為 True（建構子會 raise）——句子層級 SHAP 已正式處理句間關係，不需要 post-hoc 跨句子調整。

使用範例見 `example/my_shap_main.py`（含長短文測試 prompt 與可視化），explainer 建構的共用邏輯在 `example/common.py`。

## 五、對齊機制（最容易踩雷的地方）

整個模組有三套索引系統，出 bug 時多半是這裡：

1. **完整 input_ids 位置**（含 chat template 的特殊 token）
2. **subword 索引**（排除特殊 token 後重新編號）——SHAP 計算的工作單位，透過 `subword_to_input_idx` 映射回 (1)
3. **spaCy word 索引**——句法結構與最終輸出的單位，透過 char span 重疊對齊到 (2)

注意事項：

- **`char_shift`**：spaCy 是對「原始 prompt」解析，但 tokenizer 是對「套完 chat template 的字串」編碼，所有 spaCy 字元座標對齊時都要加上偏移。若模板化字串中找不到原始 prompt，會退回不套模板路徑（見 `explain` 開頭的 fallback）。
- **對齊採最大重疊**：一個 subword 只對應一個 spaCy word（重疊最大者），一個 spaCy word 可對應多個 subword。
- 相關測試：`tests/test_char_shift_alignment.py`、`test_tok_offset_alignment.py`、`test_tokenizer_alignment.py`。

## 六、測試

```bash
conda activate AttentionSHAP2
python -m pytest tests/
```

與 `my_shap/` 直接相關的測試（主線）：`test_syntax_coalition.py`、`test_connected_coalition.py`、`test_sentence_eval.py`、`test_loo_supplement.py`、`test_value_func.py`、`test_myshap_config.py`、`test_chat_utils.py`、對齊三連（見上節）、`test_random_subset_reproducibility.py`、`test_tfidf_evaluation.py`。

未使用功能也有測試在跑（`test_bert_gemma_alignment.py`、`test_remote_mask_*.py`、`test_cross_sentence_*.py`、`test_attention_rollout_flow.py`），改動共用程式碼時它們仍會把關，但不需要為它們新增功能。

## 七、下游使用者（實驗腳本）

`my_shap/` 的主要呼叫端在 `experiment/` 與 `experiment_pos/`：

- `experiment/faithfulness_experiment.py`：核心忠實度實驗（deletion + AOPC）
- `experiment/faithfulness_ablation_exp.py`、`loo_alpha_ablation_exp.py`、`coalition_samples_ablation_exp.py`：消融實驗（多 GPU worker 分片模式，見 CLAUDE.md「多 GPU / Checkpoint 執行模式」）
- `experiment/rationale_experiment.py`：AUPRC rationale 評估

改動 `MySHAP.explain` 的回傳格式或 `__init__` 簽名時，記得同步檢查這些腳本（尤其 `faithfulness_ablation_exp.py` 的 `_build_my_shap_explainer`）。

## 八、未使用功能詳述（歷史脈絡，僅供理解）

以下功能是研究早期為了處理「跨句子 token 關聯」而設計，後來被句子層級階層式 SHAP 正式取代，**論文中沒有使用**：

### 跨句子重要度後處理（cross_sentence）

想法：token SHAP 算完後，用注意力矩陣找出 token A 在其他句子中關注的 token B，把 A 的重要度按注意力權重轉移或加權到 B（三種模式：`importance_transfer` / `importance_weighted_transfer` / `attention_weighted`）。實作在 `MySHAP._add_cross_sentence_importance`。這是 post-hoc 調整，理論基礎不如把句間關係直接建入 Shapley 計算（即句子層級 SHAP），故棄用。

### 遠端 token 遮罩（remote_mask）

想法：評估某句的 coalition 時，把該句 token 在其他句子的「遠端夥伴」（由注意力矩陣篩選）也遮掉，維持恆定背景條件，只測量目標 token 自身的邊際貢獻。實作在 `coalition_eval.py` 的 `_find_remote_partners` / `_build_full_mask`，設定為 `RemoteMaskConfig`。

### BERT 注意力矩陣

想法：Gemma 是 causal LM，注意力矩陣不對稱（前面的 token 看不到後面的），用 BERT 的雙向注意力提供對稱的跨句子關聯信號，再透過 char span 對齊重映射回 Gemma token 空間（`bert_attention_remap.py`）。BERT 只用於「找遠端夥伴」，SHAP 計算本身仍在 Gemma 上。由於上述兩個消費端（cross_sentence、remote_mask）都沒用在論文，BERT 矩陣自然也未使用。相關設計文件：`document/BERT token轉換到Gemma矩陣的實作.md`、`document/bidirectional_approximation.md`。

這三個功能透過 `CrossSentenceConfig` / `RemoteMaskConfig` 的 `enable`（皆預設 `False`）控制，主線流程完全不會觸發它們；只要不主動開啟，可以當作不存在。
