"""第 1 站 · 任务 D：边界处理——卷积滑到图像边上时，越界的那几格补什么？

三种最常用的做法（手写，不用现成库）：
  zero    : 补 0
  edge    : 复制最近的边缘像素
  reflect : 以边缘为轴镜像（不含边缘本身重复）
用两个实验看它们差在哪：
  A. 一张纯常数图（0.8）过 31×31 均值核 —— 只有 zero 会在四周压出一条黑边；
  B. 真实胸片的左上角，9×9 均值 —— 对比三种填充在边上的像素差多少，并与 OpenCV 核对。

出图：out/04_border.png
运行：python 04_border.py
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from common import OUT, REAL_CXR, load_gray, setup_font

PAD_MODE = {"zero": "constant", "edge": "edge", "reflect": "reflect"}  # numpy.pad 的对应名字


def conv2d(img, kernel, pad="reflect"):
    k = np.asarray(kernel, np.float32)
    r = k.shape[0] // 2
    kw = dict(mode=PAD_MODE[pad])
    if pad == "zero":
        kw.update(constant_values=0)
    p = np.pad(img.astype(np.float32), r, **kw)
    win = sliding_window_view(p, k.shape)
    return np.einsum("ijkl,kl->ij", win, k, optimize=True)


def main():
    setup_font()

    # ---------------- A. 常数图 + 31×31 均值 ----------------
    const = np.full((180, 180), 0.8, np.float32)
    k31 = np.ones((31, 31), np.float32) / (31 * 31)
    outs_a = {name: conv2d(const, k31, name) for name in PAD_MODE}
    print("【A. 常数图 0.8 过 31×31 均值】")
    for name, o in outs_a.items():
        print(f"  {name:8s}: 左上角像素 = {o[0, 0]:.4f}（原图 0.8），全图最小值 = {o.min():.4f}")
    theory = 0.8 * (16 * 16) / (31 * 31)  # 角落处 31×31 窗口只有 16×16 落在图内，其余是补的 0
    print(f"  理论验算：角落窗口只有 16×16=256 个真实像素，0.8×256/961 = {theory:.4f}，和 zero 的实测一致")

    # ---------------- B. 真实胸片角落 + 9×9 均值 ----------------
    full = load_gray(REAL_CXR)
    corner = full[:220, -220:]                      # 右上角（干净无字：暗背景 + 一侧软组织）
    k9 = np.ones((9, 9), np.float32) / 81.0
    outs_b = {name: conv2d(corner, k9, name) for name in PAD_MODE}
    print("\n【B. 真实胸片右上角 220×220 过 9×9 均值】")
    for name in ("edge", "reflect"):
        d = np.abs(outs_b["zero"] - outs_b[name])
        print(f"  zero vs {name:8s}: 4px 边框带内最大差 {d[:4, :].max():.2f} / {d[:, :4].max():.2f} 灰阶，全图最大差 {d.max():.2f}")

    # 与 OpenCV 核对
    cv_codes = {"zero": cv2.BORDER_CONSTANT, "edge": cv2.BORDER_REPLICATE, "reflect": cv2.BORDER_REFLECT_101}
    print("\n【与 OpenCV 核对】")
    for name, code in cv_codes.items():
        c = cv2.filter2D(corner.astype(np.float32), -1, k9, borderType=code)
        print(f"  {name:8s} 手写 vs cv2.filter2D 最大差 = {np.abs(outs_b[name] - c).max():.5f}")

    # ---------------- 出图 ----------------
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    axes[0, 0].imshow(const, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("A · 常数图（0.8）\n不过滤，整幅一样亮", fontsize=11)
    for i, name in enumerate(("zero", "edge", "reflect"), start=1):
        ax = axes[0, i]
        ax.imshow(outs_a[name], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"A · {name}  +  31×31 均值\n角落值 {outs_a[name][0, 0]:.3f}（应为 0.800）", fontsize=11)
    for ax in axes[0]:
        ax.axis("off")

    axes[1, 0].imshow(corner, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("B · 真实胸片右上角 220×220\n原图", fontsize=11)
    for i, name in enumerate(("zero", "edge", "reflect"), start=1):
        ax = axes[1, i]
        ax.imshow(outs_b[name], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"B · {name}  +  9×9 均值", fontsize=11)
    for ax in axes[1]:
        ax.axis("off")

    fig.suptitle("04 · 边界填充：zero 会把边缘压暗，edge / reflect 保持亮度；OpenCV 默认 reflect(101)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "04_border.png"
    fig.savefig(out, dpi=125, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
