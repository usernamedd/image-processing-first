"""第 1 站 · 任务 B：位深、窗宽窗位——16 位图怎么才能「看对」。

两个示范：
  1. 16 位 → 8 位屏幕，不能直接 //256 截断（那样 14 位数据只占 0..63，整张图发黑），
     要按动态范围线性映射；医生调「窗宽 / 窗位」其实就是选映射区间。
  2. 同一张 16 位图，换不同的 WW / WL 各出 1 张：窗宽管对比度，窗位管亮度。

出图：out/02_window_level.png、out/02_bitdepth.png
运行：python 02_window_level.py
"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import OUT, PHANTOM, setup_font

GRAY = dict(cmap="gray", origin="upper")
MAX14 = 16383.0


def window(img, wl, ww):
    """窗宽窗位映射：把 [WL-WW/2, WL+WW/2] 线性压到 [0, 1]，区间外截断。"""
    lo, hi = wl - ww / 2.0, wl + ww / 2.0
    return np.clip((img.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def fig_window_level(a):
    w = 4
    fig, axes = plt.subplots(2, w, figsize=(4.2 * w, 9.6), layout="constrained")
    # 第一行：窗位固定，窗宽变化
    for i, ww in enumerate([1000, 3000, 6000, 16000]):
        ax = axes[0, i]
        ax.imshow(window(a, 8000, ww), **GRAY)
        ax.set_title(f"WL=8000  WW={ww}", fontsize=12)
        ax.axis("off")
        if i == 0:
            ax.text(-0.05, 0.5, "窗宽 WW 变化\n（窗位固定 8000）", transform=ax.transAxes,
                    rotation=90, va="center", ha="right", fontsize=12, fontweight="bold")
    # 第二行：窗宽固定，窗位变化
    for i, wl in enumerate([4000, 6500, 9500, 12500]):
        ax = axes[1, i]
        ax.imshow(window(a, wl, 3000), **GRAY)
        ax.set_title(f"WL={wl}  WW=3000", fontsize=12)
        ax.axis("off")
        if i == 0:
            ax.text(-0.05, 0.5, "窗位 WL 变化\n（窗宽固定 3000）", transform=ax.transAxes,
                    rotation=90, va="center", ha="right", fontsize=12, fontweight="bold")
    fig.suptitle("02-A · 16 位 DR 模体的窗宽 / 窗位：WW 决定对比度，WL 决定看哪一段亮度",
                 fontsize=15, fontweight="bold")
    out = OUT / "02_window_level.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {out}")


def fig_bitdepth(a):
    b_naive = (a // 256).astype(np.uint8)  # 错误示范：直接取高 8 位
    b_linear = np.round(a.astype(np.float32) / MAX14 * 255.0).astype(np.uint8)  # 正确：按满量程线性映射

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), gridspec_kw={"height_ratios": [1.25, 0.85]})

    # ---- 第一行：原图 / 错误截断 / 正确映射 / 直方图对比 ----
    axes[0, 0].imshow(a, cmap="gray", vmin=np.percentile(a, 0.2), vmax=np.percentile(a, 99.8))
    axes[0, 0].set_title("原图 16 位（显示时按 0.2%~99.8% 拉伸）", fontsize=11)
    axes[0, 0].axis("off")
    axes[0, 0].set_xlabel(f"原始取值 {a.min()} .. {a.max()}", fontsize=10)

    axes[0, 1].imshow(b_naive, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("错误：a // 256 截断\n整张图只剩 0..63，发黑", fontsize=11)
    axes[0, 1].axis("off")
    axes[0, 1].set_xlabel(f"实际范围 {b_naive.min()} .. {b_naive.max()}", fontsize=10)

    axes[0, 2].imshow(b_linear, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("正确：a / 16383 × 255\n灰阶撑满 0..255", fontsize=11)
    axes[0, 2].axis("off")
    axes[0, 2].set_xlabel(f"实际范围 {b_linear.min()} .. {b_linear.max()}", fontsize=10)

    ax = axes[0, 3]
    ax.hist(b_naive.ravel(), bins=np.arange(0, 257), color="#d62728", alpha=0.75,
            label=f"a//256（只到 {b_naive.max()}）")
    ax.hist(b_linear.ravel(), bins=np.arange(0, 257), color="#2ca02c", alpha=0.55,
            label="线性映射（铺满 0..255）")
    ax.set_title("转 8 位之后的直方图", fontsize=11)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 255)
    ax.grid(alpha=0.3)

    # ---- 第二行：局部放大看 16 位 vs 8 位差多少 ----
    y0, x0, s = 120, 380, 260
    crop16 = a[y0:y0 + s, x0:x0 + s].astype(np.float32)
    crop8 = b_linear[y0:y0 + s, x0:x0 + s]

    axes[1, 0].imshow(crop16, cmap="gray", vmin=crop16.min(), vmax=crop16.max())
    axes[1, 0].set_title(f"16 位局部：{len(np.unique(crop16))} 级灰阶", fontsize=11)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(crop8, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title(f"8 位同区域：{len(np.unique(crop8))} 级灰阶", fontsize=11)
    axes[1, 1].axis("off")

    row = crop16.shape[0] // 2
    axes[1, 2].plot(crop16[row], color="#1f77b4", lw=1.3, label="16 位")
    axes[1, 2].plot(crop8[row].astype(np.float32) / 255 * (crop16.max() - crop16.min()) + crop16.min(),
                    color="#d62728", lw=1.0, label="8 位（换算回同一尺度）")
    axes[1, 2].set_title("同一行像素的剖面：8 位出现「台阶」", fontsize=11)
    axes[1, 2].legend(fontsize=9)
    axes[1, 2].grid(alpha=0.3)

    axes[1, 3].hist(crop16.ravel(), bins=120, color="#1f77b4", alpha=0.7, label="16 位")
    axes[1, 3].hist(crop8.ravel(), bins=120, color="#d62728", alpha=0.6, label="8 位")
    axes[1, 3].set_title("局部直方图：8 位出现空隙", fontsize=11)
    axes[1, 3].legend(fontsize=9)

    fig.suptitle("02-B · 16 位转 8 位：别截断，要线性映射；但再好的映射也会丢精度",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "02_bitdepth.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {out}")

    print(f"  a//256              : 取值 {b_naive.min()}..{b_naive.max()}，只用了 {len(np.unique(b_naive))} 个灰阶")
    print(f"  线性映射 a/16383*255: 取值 {b_linear.min()}..{b_linear.max()}，用了 {len(np.unique(b_linear))} 个灰阶")
    print(f"  局部块 16 位有 {len(np.unique(crop16))} 级，转 8 位后剩 {len(np.unique(crop8))} 级")


if __name__ == "__main__":
    setup_font()
    a = np.array(Image.open(PHANTOM))
    fig_window_level(a)
    fig_bitdepth(a)
