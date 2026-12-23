"""
my_syntax_plot.py

MySHAP 可視化模組
"""

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from statistics import NormalDist
from typing import Dict, List, Tuple, Optional, Any
import os


class MySHAPVisualizer:
    """MySHAP 結果的可視化工具"""
    
    def __init__(self, result: Dict[str, Any]):
        """初始化可視化工具
        
        Args:
            result: MySHAP.explain() 返回的結果字典，包含：
                - word_tokens: 詞彙列表
                - word_values: 對應的 SHAP 值列表
                - subword_tokens: (可選) subword 列表
                - subword_values: (可選) subword SHAP 值列表
        """
        self.word_tokens = result.get("word_tokens", [])
        self.word_values = result.get("word_values", [])
        self.subword_tokens = result.get("subword_tokens", [])
        self.subword_values = result.get("subword_values", [])
        
        if not self.word_tokens or not self.word_values:
            raise ValueError("結果中缺少 word_tokens 或 word_values")
        
        if len(self.word_tokens) != len(self.word_values):
            raise ValueError("word_tokens 和 word_values 長度不匹配")
    
    @staticmethod
    def _normalize_shap_values(values: List[float]) -> List[float]:
        """將 SHAP 值做 L1 正規化。

        注意：這不是 min-max 正規化，因此不保證落在 [-1, 1]。
        """
        if not values:
            return []
        
        # 過濾 None 值
        valid_values = [v for v in values if v is not None]
        if not valid_values:
            return [0.0 if v is None else 0.0 for v in values]
        
        total = sum(abs(v) for v in valid_values)
        if total == 0:
            return [0.0 if v is None else 0.0 for v in values]
        
        return [0.0 if v is None else v / total for v in values]

    @staticmethod
    def _percentile(values: List[float], p: float) -> float:
        """計算百分位數（0~100），使用線性插值。

        Args:
            values: 數值列表（需為非空）
            p: 百分位數，範圍 [0, 100]

        Returns:
            對應百分位的數值
        """
        if not values:
            raise ValueError("values 不可為空")
        if p < 0 or p > 100:
            raise ValueError("p 必須介於 0 到 100")

        sorted_values = sorted(values)
        if len(sorted_values) == 1:
            return float(sorted_values[0])

        idx = (len(sorted_values) - 1) * (p / 100.0)
        lo = int(idx)
        hi = min(lo + 1, len(sorted_values) - 1)
        frac = idx - lo
        return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)

    @staticmethod
    def _rankdata_average_ties(values: List[float]) -> List[float]:
        """回傳 1..n 的 rank list，遇到 tie 時使用平均 rank。
        Args:
            values: 數值列表
        Returns:
            與輸入等長的 rank 列表（float），值範圍約在 [1, n]
        """
        n = len(values)
        if n == 0:
            return []

        # 使用穩定排序以保持相等值的相對順序一致
        order = sorted(range(n), key=lambda i: values[i])
        ranks: List[float] = [0.0] * n

        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + 1 + j + 1) / 2.0  # (第一個相等值的 rank + 最後一個相等值的 rank) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1

        return ranks

    @staticmethod
    def _clip_values_by_percentiles(
        values: List[float],
        clip_percentiles: Optional[Tuple[float, float]],
    ) -> Tuple[List[float], float, float, str]:
        """用分位數對 values 做裁切（winsorize）

        Args:
            values: 數值列表（已過濾 None）
            clip_percentiles: (low, high) 或 None

        Returns:
            (clipped_values, vmin, vmax, range_note)
        """
        if not values:
            raise ValueError("values 不可為空")

        raw_min = float(min(values))
        raw_max = float(max(values))
        range_note = "min/max"

        if clip_percentiles is None:
            return list(values), raw_min, raw_max, range_note

        low_p, high_p = clip_percentiles
        if not (0 <= low_p < high_p <= 100):
            raise ValueError("clip_percentiles 必須滿足 0 <= low < high <= 100")

        vmin = float(MySHAPVisualizer._percentile(values, float(low_p)))
        vmax = float(MySHAPVisualizer._percentile(values, float(high_p)))
        range_note = f"p{low_p:g}~p{high_p:g}"

        if vmax <= vmin:
            # 不可用的範圍：退回不裁切
            return list(values), raw_min, raw_max, "min/max"

        clipped_values = [min(max(float(v), vmin), vmax) for v in values]
        return clipped_values, vmin, vmax, range_note

    @staticmethod
    def _build_color_normalizer(
        values: List[float],
        color_norm: str,
        clip_percentiles: Optional[Tuple[float, float]],
    ) -> Tuple[List[float], Normalize, float, float, str, Optional[Tuple[float, float]]]:
        """建立顏色映射與正規化器。

        Args:
            values: 要映射到顏色的數值（已過濾 None）
            color_norm: 顏色映射策略，可選：
                - "gaussian": 先將數值做 rank-based Gaussian 映射後再著色
                - "minmax": 用 vmin/vmax 線性映射
                - "two_slope": 以 0 為中心的雙斜率映射
            clip_percentiles: 若提供 (low, high)，則用分位數裁切 vmin/vmax，
                用於降低離群值造成的顏色壓縮。範圍需滿足 0<=low<high<=100。

        Returns:
            (mapped_values, normalizer, vmin, vmax, range_note, raw_range)
            - mapped_values: 實際用於上色的數值（minmax/two_slope 會等於輸入 values）
            - vmin/vmax: colorbar 的範圍（對 gaussian 代表映射後範圍）
            - raw_range: 原始（裁切後）輸入範圍，供說明文字使用；非 gaussian 則為 None
        """
        if not values:
            raise ValueError("values 不可為空")

        if color_norm == "gaussian":
            # 1. 先用分位數做 winsorize 裁切離群值
            # 只影響後續排名與映射，不改變原始 SHAP 值本身
            clipped_values, raw_min, raw_max, range_note = MySHAPVisualizer._clip_values_by_percentiles(
                values=values,
                clip_percentiles=clip_percentiles,
            )

            n = len(clipped_values)
            if n == 0:
                # 不應到這裡（前面已擋空），保留安全回傳
                normalizer = Normalize(vmin=0.0, vmax=1.0, clip=True)
                return [], normalizer, 0.0, 1.0, range_note, (0.0, 0.0)

            # 2. 以裁切後的數值計算 rank（ties 取平均 rank）
            # 避免相同數值出現時顏色不穩定
            ranks = MySHAPVisualizer._rankdata_average_ties(clipped_values)

            # 3. 將 rank 轉成 (0,1) 的 plotting positions 累進機率
            # 使用 p=(rank-0.5)/n，避免 p=0 或 p=1（因為 inv_cdf(0/1) 會趨近 ±∞）
            ps = [(r - 0.5) / n for r in ranks]
            nd = NormalDist()

            # 4. 透過常態分佈 CDF 的反函數（quantile）把 p 映射成 z 值
            # p 服從等距均勻分佈，則 z 會近似服從 N(0,1) 常態分佈
            z_values = [float(nd.inv_cdf(float(p))) for p in ps]

            # 5. 裁切 z 值到固定範圍，避免極端值把色條拉得太長
            gaussian_clip = 3.0  # Config 3-sigma 範圍，越低越深紅藍色，越高越接近線性
            z_values = [float(max(-gaussian_clip, min(gaussian_clip, z))) for z in z_values]

            # 6. 用 TwoSlopeNorm 以 0 為中心著色
            normalizer = TwoSlopeNorm(vmin=-gaussian_clip, vcenter=0.0, vmax=gaussian_clip)
            return z_values, normalizer, float(-gaussian_clip), float(gaussian_clip), range_note, (float(raw_min), float(raw_max))

        if color_norm == "zscore":
            # 直接對數值做 Z-score 標準化，做為與 gaussian（rank-based）模式的對照組
            clipped_values, raw_min, raw_max, range_note = MySHAPVisualizer._clip_values_by_percentiles(
                values=values,
                clip_percentiles=clip_percentiles,
            )

            n = len(clipped_values)
            mean = sum(clipped_values) / n
            variance = sum((v - mean) ** 2 for v in clipped_values) / n
            std = variance ** 0.5

            if std == 0:
                z_values = [0.0 for _ in clipped_values]
            else:
                z_values = [(v - mean) / std for v in clipped_values]

            # 與 gaussian 模式相同的 ±3 裁切範圍，確保兩者可直接比較
            zscore_clip = 3.0
            z_values = [float(max(-zscore_clip, min(zscore_clip, z))) for z in z_values]

            normalizer = TwoSlopeNorm(vmin=-zscore_clip, vcenter=0.0, vmax=zscore_clip)
            return z_values, normalizer, float(-zscore_clip), float(zscore_clip), range_note, (float(raw_min), float(raw_max))

        # minmax / two_slope
        # 分位數可決定 colorbar 的 vmin/vmax（顏色映射由 Normalize(..., clip=True) 負責飽和到紅藍色邊界）
        _unused_clipped_values, vmin, vmax, range_note = MySHAPVisualizer._clip_values_by_percentiles(
            values=values,
            clip_percentiles=clip_percentiles,
        )

        if vmax == vmin:
            normalizer = Normalize(vmin=vmin, vmax=vmax, clip=True)
            return list(values), normalizer, vmin, vmax, range_note, None

        if color_norm == "minmax":
            normalizer = Normalize(vmin=vmin, vmax=vmax, clip=True)
            return list(values), normalizer, vmin, vmax, range_note, None

        if color_norm == "two_slope":
            if vmin < 0.0 < vmax:
                normalizer = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
                return list(values), normalizer, vmin, vmax, range_note, None
            # NOTE: 若全為同號，TwoSlopeNorm 會不合法；退回到一般 minmax 線性映射
            normalizer = Normalize(vmin=vmin, vmax=vmax, clip=True)
            return list(values), normalizer, vmin, vmax, range_note, None

        raise ValueError("color_norm 必須為 'minmax'、'two_slope'、'gaussian' 或 'zscore'")
    
    def plot_word_importance(
        self,
        save_path: Optional[str] = None,
        show: bool = True,
        figsize: Tuple[int, int] = (12, 6),
        title: str = "Word Importance Visualization (MySHAP)",
        font_size: int = 14,
        dpi: int = 300,
        normalize: bool = True,
        color_norm: str = "two_slope",
        clip_percentiles: Optional[Tuple[float, float]] = None,
        show_colorbar: bool = True,
        show_explanation: bool = True,
        title_pad: int = 8,
        title_fontsize: int = 17,
    ):
        """繪製詞彙重要性的可視化圖表，使用黑色文字和背景顏色表示重要性

        Args:
            save_path: 圖片保存路徑（如果為 None 則只顯示不保存）
            show: 是否顯示圖表（False 代表只保存不顯示）
            figsize: 圖形大小，格式為 (寬度, 高度)
            title: 圖表標題
            font_size: 文字大小
            dpi: 圖片解析度（僅在保存時使用）
            normalize: 是否對 SHAP 值做 L1 正規化
            color_norm: 顏色映射策略，可選：
                - "minmax": 使用 vmin/vmax 線性映射
                - "two_slope": 以 0 為中心的雙斜率映射
                - "gaussian": 使用 rank-based Gaussian 映射改善顏色分佈
                - "zscore": 直接對數值做 Z-score 標準化（±3 裁切），做為 gaussian 對照組
            clip_percentiles: 若提供 (low, high)，用分位數裁切顏色範圍以降低離群值影響。
                例如 (1, 99) 代表使用第 1 與第 99 百分位作為 vmin/vmax。
            show_colorbar: 是否顯示底部色條（預設 True）
            show_explanation: 是否顯示底部斜體說明文字（預設 True）
            title_pad: 標題與圖內容的間距（預設 8）；論文圖可調小至 6~10
        """
        if not any(v is not None for v in self.word_values):
            raise ValueError("所有 SHAP 值都無效（皆為 None），無法進行可視化")

        # 決定要使用的數值（原始或正規化）
        if normalize:
            display_values = self._normalize_shap_values(self.word_values)
            sanitized_values = [0.0 if v is None else float(v) for v in display_values]
            word_scores = list(zip(self.word_tokens, sanitized_values))
        else:
            # normalize=False 時允許原始值包含 None
            # 顏色映射：跳過 None，避免對缺失值做著色與標註
            display_values = self.word_values
            sanitized_values = [0.0 if v is None else float(v) for v in display_values]
            word_scores = [
                (token, float(score))
                for token, score, raw in zip(self.word_tokens, sanitized_values, display_values)
                if raw is not None
            ]
        
        if not word_scores:
            raise ValueError("所有可繪製的 SHAP 值都無效（皆為 None），無法進行可視化")

        # 顏色映射只使用「實際要繪製的 tokens」對應數值，避免 None 被視為 0.0 影響色階
        valid_values = [float(score) for _, score in word_scores]

        mapped_values, normalizer, vmin, vmax, range_note, raw_range = self._build_color_normalizer(
            values=valid_values,
            color_norm=color_norm,
            clip_percentiles=clip_percentiles,
        )
        
        # 顏色映射
        cmap = plt.cm.coolwarm
        
        # 布局參數
        space_width = 0.15  # 詞彙間距
        max_line_width = figsize[0] * 0.8  # 最大行寬
        line_height = 0.7  # 行高
        
        # --- 第一階段：布局計算 ---
        temp_fig, temp_ax = plt.subplots(figsize=figsize)
        temp_ax.set_xlim(0, max_line_width)
        
        lines = []
        current_line = []
        current_width = 0
        bbox_props_template = dict(boxstyle='round,pad=0.3', linewidth=1)
        
        for word, score in word_scores:
            word_width = self._get_text_width(word, font_size, bbox_props_template, temp_fig, temp_ax)
            
            # 計算加入這個詞後的寬度
            width_if_added = current_width + word_width
            if current_line:  # 如果不是第一個詞，加上間距
                width_if_added += space_width
            
            if current_line and width_if_added > max_line_width:
                # 換行
                lines.append({'words': current_line, 'width': current_width})
                current_line = [{'word': word, 'score': score, 'width': word_width}]
                current_width = word_width
            else:
                # 加入當前行
                current_line.append({'word': word, 'score': score, 'width': word_width})
                current_width = width_if_added
        
        if current_line:
            lines.append({'words': current_line, 'width': current_width})
        
        plt.close(temp_fig)
        
        # --- 第二階段：繪製 ---
        num_lines = len(lines)
        # 底部預留高度：色條約 1.0、說明文字約 0.5；都關閉時可顯著縮小整體高度
        bottom_pad = 0.0
        if show_colorbar:
            bottom_pad += 1.0
        if show_explanation:
            bottom_pad += 0.5
        # 上方標題預留約 0.5；無標題時可進一步縮減
        top_pad = 0.5 if title else 0.2
        fig_height = max(2.0, num_lines * line_height + top_pad + bottom_pad)
        fig, ax = plt.subplots(figsize=(figsize[0], fig_height))
        ax.axis('off')
        ax.set_xlim(0, max_line_width)
        ax.set_ylim(0, fig_height)

        # 設置標題
        if title:
            ax.set_title(title, fontsize=title_fontsize, fontweight='bold', pad=title_pad)

        # 文字起始位置：頂部往下 top_pad 加半行高度，使標題與第一行文字緊湊
        y_pos = fig_height - (line_height / 2) - top_pad * 0.3
        
        # 建立 token->mapped_value 的對應（維持與 word_scores 相同順序）
        token_to_mapped: Dict[str, List[float]] = {}
        for (tok, _score), mv in zip(word_scores, mapped_values):
            token_to_mapped.setdefault(tok, []).append(float(mv))

        for line in lines:
            start_x = 0.5  # 左邊距
            
            for item in line['words']:
                word = item['word']
                score = item['score']
                width = item['width']
                
                # 映射分數到顏色（gaussian/zscore 模式使用 mapped_value；其餘模式用原 score）
                if color_norm in ("gaussian", "zscore"):
                    mapped = token_to_mapped.get(word, [float(score)]).pop(0)
                    norm_score = float(normalizer(float(mapped)))
                else:
                    norm_score = float(normalizer(float(score)))
                rgb_color = cmap(norm_score)
                
                # 使用黑色文字和背景顏色
                ax.text(start_x + width / 2, y_pos, word,
                       ha='center', va='center', fontsize=font_size, 
                       color='black', fontweight=None,
                       bbox=dict(facecolor=rgb_color, edgecolor='white', 
                               linewidth=1, boxstyle='round,pad=0.3'))
                
                start_x += width + space_width
                
            y_pos -= line_height
        
        # 添加顏色條（可關閉）
        if show_colorbar:
            sm = plt.cm.ScalarMappable(
                cmap=cmap,
                norm=normalizer
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, orientation='horizontal',
                              shrink=0.8, aspect=30, pad=0.05)
            cbar.set_label('Shapley Value (Word Importance)', fontsize=12, fontweight='bold')
            cbar.ax.tick_params(labelsize=10)

        # 添加說明文字（可關閉）
        if show_explanation:
            norm_text = " (Normalized)" if normalize else ""
            clip_text = f", range={range_note}" if clip_percentiles is not None else ""
            if color_norm in ("gaussian", "zscore") and raw_range is not None:
                raw_min, raw_max = raw_range
                # 顯示z值範圍與原始範圍
                explanation_text = (
                    f"Background Color: Blue (Low importance) → Red (High importance)\n"
                    f"Mapped z-range{clip_text}: [{vmin:.4f}, {vmax:.4f}] | raw_range: [{raw_min:.4f}, {raw_max:.4f}] | color_norm={color_norm}{norm_text}"
                )
            else:
                explanation_text = (
                    f"Background Color: Blue (Low importance) → Red (High importance)\n"
                    f"Value range{norm_text}{clip_text}: [{vmin:.4f}, {vmax:.4f}] | color_norm={color_norm}"
                )
            ax.text(max_line_width / 2, 0.2, explanation_text,
                   ha='center', va='bottom',
                   fontsize=10, style='italic', color='gray')
        
        plt.tight_layout()
        
        # 保存或顯示
        if save_path:
            # 確保目錄存在（若 save_path 僅為檔名，dirname 會是空字串，需跳過）
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            print(f"✅ 圖片已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def _get_text_width(self, text: str, fontsize: int, bbox_props: Dict, fig, ax) -> float:
        """計算文字的精確寬度（數據坐標）"""
        t = ax.text(0, 0, text, fontsize=fontsize, bbox=bbox_props)
        renderer = fig.canvas.get_renderer()
        
        bbox_pixel = t.get_window_extent(renderer=renderer)
        t.remove()
        
        # 使用反向轉換將像素坐標轉換為數據坐標
        bbox_data = ax.transData.inverted().transform(bbox_pixel)
        width_data = bbox_data[1, 0] - bbox_data[0, 0]
        return width_data
    
    def print_colored_words(self):
        """在終端機打印帶顏色的詞彙重要性"""
        valid_values = [v for v in self.word_values if v is not None]
        if not valid_values:
            print("所有 SHAP 值都無效")
            return
        
        min_value = min(valid_values)
        max_value = max(valid_values)
        
        def get_color(value):
            """根據值返回 ANSI 顏色代碼"""
            if value is None:
                return "\033[0m"  # 重置
            
            if max_value == min_value:
                norm = 0.5
            else:
                norm = (value - min_value) / (max_value - min_value)
            
            if norm < 0.33:
                return "\033[34m"  # 藍色
            elif norm < 0.67:
                return "\033[37m"  # 白色
            else:
                return "\033[31m"  # 紅色
        
        output_parts = []
        
        # 按原始順序重建句子，並著色
        for word, value in zip(self.word_tokens, self.word_values):
            color_code = get_color(value)
            reset_code = "\033[0m"
            colored_word = f"{color_code}{word}{reset_code}"
            output_parts.append(colored_word)
        
        print("\n" + "=" * 60)
        print("🎨 詞彙重要性彩色顯示 (MySHAP)")
        print("=" * 60)
        print(" ".join(output_parts))
        print("=" * 60)
        print("顏色說明: 🔵藍色=低重要性, ⚪白色=中等重要性, 🔴紅色=高重要性")
        print("=" * 60 + "\n")
    
    def save_results_to_file(self, output_path: str):
        """保存 SHAP 結果到文字檔案
        
        Args:
            output_path: 輸出檔案路徑
        """
        # 確保目錄存在（若 output_path 僅為檔名，dirname 會是空字串，需跳過）
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("MySHAP 詞彙重要性分析結果\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"{'Token':<20} : {'SHAP Value':<10}\n")
            f.write("-" * 35 + "\n")
            
            safe_pairs = []
            for token, value in zip(self.word_tokens, self.word_values):
                safe_value = 0.0 if value is None else float(value)
                safe_pairs.append((token, safe_value))
                f.write(f"{token:<20} : {safe_value:.4f}\n")
            
            f.write("\n" + "=" * 60 + "\n")
            
            # 排序顯示最重要的詞彙
            sorted_items = sorted(
                safe_pairs,
                key=lambda x: abs(x[1]),
                reverse=True
            )
            
            f.write("\n最重要的詞彙（按絕對值排序）：\n")
            f.write("-" * 35 + "\n")
            for token, value in sorted_items[:10]:
                f.write(f"{token:<20} : {value:.4f}\n")
        
        print(f"✅ 結果已保存到: {output_path}")


def visualize_my_shap(
        result: Dict[str, Any],
        output_dir: str = "my_shap_plot",
        filename_prefix: str = "my_shap",
        plot_filename: Optional[str] = None,
        text_filename: Optional[str] = None,
        show_plot: bool = True,
        save_plot: bool = True,
        save_text: bool = True,
        figsize: Tuple[int, int] = (12, 6),
        title: str = "Word Importance Visualization (MySHAP)",
        font_size: int = 14,
        dpi: int = 300,
        normalize: bool = True,
        color_norm: str = "two_slope",
        clip_percentiles: Optional[Tuple[float, float]] = None,
        show_colorbar: bool = True,
        show_explanation: bool = True,
        title_pad: int = 8,
        title_fontsize: int = 17,
    ) -> MySHAPVisualizer:
    """便捷函數：一次完成所有可視化和保存操作
    
    Args:
        result: MySHAP.explain() 返回的結果字典
        output_dir: 輸出目錄
        filename_prefix: 檔案名稱前綴
        plot_filename: 圖片檔名（包含副檔名，如 .png）。若提供，會覆蓋預設的檔名規則。
        text_filename: 文字結果檔名（包含副檔名，如 .txt）。若提供，會覆蓋預設的檔名規則。
        show_plot: 是否顯示圖表
        save_plot: 是否保存圖表
        save_text: 是否保存文字結果
        figsize: 圖形大小
        title: 圖表標題
        font_size: 文字大小
        dpi: 圖片解析度
        normalize: 是否對 SHAP 值做 L1 正規化
        color_norm: 顏色映射策略，可選 "minmax"、"two_slope" 或 "gaussian"（預設為 "two_slope"）
        clip_percentiles: 分位數裁切，例如 (1, 99) 可降低離群值造成的顏色壓縮
    
    Returns:
        MySHAPVisualizer 實例
    """
    # 建立可視化工具
    visualizer = MySHAPVisualizer(result)
    
    # 在終端機顯示彩色結果
    visualizer.print_colored_words()
    
    # 保存圖表
    if save_plot or show_plot:
        plot_path = None
        if save_plot:
            os.makedirs(output_dir, exist_ok=True)
            if plot_filename is not None:
                plot_path = os.path.join(output_dir, plot_filename)
            else:
                plot_path = os.path.join(output_dir, f"{filename_prefix}_visualization.png")
        
        visualizer.plot_word_importance(
            save_path=plot_path,
            show=show_plot,
            figsize=figsize,
            title=title,
            font_size=font_size,
            dpi=dpi,
            normalize=normalize,
            color_norm=color_norm,
            clip_percentiles=clip_percentiles,
            show_colorbar=show_colorbar,
            show_explanation=show_explanation,
            title_pad=title_pad,
            title_fontsize=title_fontsize,
        )
    
    # 保存文字結果
    if save_text:
        os.makedirs(output_dir, exist_ok=True)
        if text_filename is not None:
            text_path = os.path.join(output_dir, text_filename)
        else:
            text_path = os.path.join(output_dir, f"{filename_prefix}_results.txt")
        visualizer.save_results_to_file(text_path)
    
    return visualizer
