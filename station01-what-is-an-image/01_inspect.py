"""第 1 站 · 任务 A：把一张图「看穿」——数字图像的基本体检。

做三件事：
  1. 读两张 TIF（真实 8 位胸片 + 合成 16 位 DR 模体），打印形状 / dtype / 位深 / 取值范围 / 分位数；
  2. 统计有多少个不同的灰阶值（uint8 最多 256，uint16 最多 65536）；
  3. 出图 out/01_inspect.png：两张图各自的影像 + 灰度直方图。

运行：python 01_inspect.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, PHANTOM, REAL_CXR, load_gray, setup_font


def describe(name, a):
    flat = a.ravel()
    bits = a.dtype.itemsize * 8
    n_unique = len(np.unique(a))
    q = np.percentile(flat, [0.1, 1, 50, 99, 99.9])
    print(f"\n=== {name} ===")
    print(f"  shape        : {a.shape}   （高 × 宽，灰度图只有 2 个维度）")
    print(f"  dtype        : {a.dtype}   → 容器 {bits} 位/像素，理论最多 {2 ** bits} 级")
    print(f"  实际用了     : {n_unique} 个不同灰阶值（占容器上限 {n_unique / 2 ** bits:.1%}）")
    print(f"  最小值/最大值: {a.min()} / {a.max()}")
    print(f"  分位数 0.1% / 1% / 50% / 99% / 99.9%: " + " / ".join(f"{v:.0f}" for v in q))
    if a.dtype == np.uint8:
        print(f"  饱和到 0 的像素  : {(a == 0).mean():.2%}")
        print(f"  饱和到 255 的像素: {(a == 255).mean():.2%}")
    return q


def main():
    setup_font()
    a16 = load_gray(PHANTOM)
    a8 = load_gray(REAL_CXR)
    describe("合成 DR 模体 phantom_dr_16bit.tif", a16)
    describe("真实胸片 cxr_normal_pa_8bit.tif（CC0）", a8)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), gridspec_kw={"width_ratios": [1, 1.35]})
    for row, (title, a) in enumerate([
        ("合成 DR 模体 · 16 位容器（实际 14 位灰阶）", a16),
        ("真实胸片 · 8 位（从 JPG 转 TIFF）", a8),
    ]):
        lo, hi = np.percentile(a, [0.2, 99.8])
        axes[row, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi)
        axes[row, 0].set_title(f"{title}\n{title.split('·')[0].strip()}  {a.shape[1]}×{a.shape[0]}  {a.dtype}  [{a.min()}, {a.max()}]", fontsize=11)
        axes[row, 0].axis("off")

        flat = a.ravel()
        bins = 256 if a.dtype == np.uint8 else 400
        axes[row, 1].hist(flat, bins=bins, color="#4c78a8", log=True)
        axes[row, 1].set_title(
            f"灰度直方图（纵轴对数）\n不同取值 {len(np.unique(a))} 个 · 中位数 {np.median(flat):.0f} · 均值 {flat.mean():.0f}",
            fontsize=11,
        )
        axes[row, 1].set_xlabel("像素值（灰度）")
        axes[row, 1].set_ylabel("像素个数（对数）")
        axes[row, 1].grid(alpha=0.3)

    fig.suptitle("01 · 把图看穿：形状、位深、取值范围、直方图", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = OUT / "01_inspect.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
