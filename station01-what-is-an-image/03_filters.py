"""第 1 站 · 任务 C（本站核心）：手写卷积 + 三种滤波对比。

做五件事：
  ① 按数学定义用 4 重 for 循环写 conv2d_naive（64×64 小块），再用 sliding_window_view 写向量化 conv2d，验证两者逐像素一致；
  ② 手写 3×3 均值核、3×3 高斯核、3×3 中值滤波（中值不是卷积）；
  ③ 在同一块胸野上分别跑三种滤波，看纹理与边缘的变化；
  ④ 同一块加 5% 椒盐噪声后再跑，算 PSNR：看谁最干净；
  ⑤ 用 cv2.filter2D / cv2.medianBlur 当「标准答案」核对，证明手写没写错。

出图：out/03_filters.png
运行：python 03_filters.py
"""
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from common import OUT, REAL_CXR, load_gray, setup_font

# 胸片上一块含肺纹理（血管分支）的区域：y0:y0+S, x0:x0+S
Y0, X0, S = 980, 600, 320

MEAN3 = np.ones((3, 3), np.float32) / 9.0
GAUSS3 = np.array([[1, 2, 1],
                   [2, 4, 2],
                   [1, 2, 1]], np.float32) / 16.0


# ---------------------------------------------------------------- 手写实现
def conv2d_naive(img, kernel, mode="reflect"):
    """完全照定义：输出(i,j)= Σ_u Σ_v padded[i+u, j+v] * kernel[u, v]。最慢但最诚实。"""
    k = np.asarray(kernel, np.float64)
    r = k.shape[0] // 2
    p = np.pad(img.astype(np.float64), r, mode=mode)
    H, W = img.shape
    out = np.zeros((H, W), np.float64)
    for i in range(H):
        for j in range(W):
            s = 0.0
            for u in range(k.shape[0]):
                for v in range(k.shape[1]):
                    s += p[i + u, j + v] * k[u, v]
            out[i, j] = s
    return out


def conv2d(img, kernel, mode="reflect"):
    """同一个定义的向量化版：把每个像素周围 3×3 摊成窗口，再和核逐元素相乘求和。"""
    k = np.asarray(kernel, np.float32)
    r = k.shape[0] // 2
    p = np.pad(img.astype(np.float32), r, mode=mode)
    win = sliding_window_view(p, k.shape)          # shape = H×W×kh×kw
    return np.einsum("ijkl,kl->ij", win, k, optimize=True)


def median3(img):
    """3×3 中值：取窗口里第 5 小的数。注意：不是加权求和，所以它不是卷积。"""
    p = np.pad(img, 1, mode="edge")
    win = sliding_window_view(p, (3, 3)).reshape(*img.shape, 9)
    return np.partition(win, 4, axis=-1)[..., 4]


def psnr(a, b, data_max=255.0):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(data_max ** 2 / mse)


def add_salt_pepper(img, ratio=0.05, seed=7):
    """盐 = 255 白点，椒 = 0 黑点，各占 ratio 的一半。"""
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape)
    out[m < ratio / 2] = 0         # 椒（黑点）
    out[m > 1 - ratio / 2] = 255   # 盐（白点）
    return out


def to_u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def main():
    setup_font()
    full = load_gray(REAL_CXR)
    clean = full[Y0:Y0 + S, X0:X0 + S]          # uint8，320×320

    # ---------- ① 两种写法互相验证 ----------
    k = GAUSS3
    small = clean[:64, :64]
    t0 = time.perf_counter()
    naive_out = conv2d_naive(small, k)
    t_naive = time.perf_counter() - t0
    t0 = time.perf_counter()
    vec_out = conv2d(small, k)
    t_vec = time.perf_counter() - t0
    diff = np.abs(naive_out - vec_out).max()
    print("【① 两种写法是否一致】")
    print(f"  64×64 小块：for 循环 {t_naive * 1000:.1f} ms，向量化 {t_vec * 1000:.2f} ms，加速 ≈ {t_naive / t_vec:.0f}×")
    print(f"  逐像素最大绝对差 = {diff:.6f}  （< 0.01 视为一致）")

    # ---------- ⑤ 用 OpenCV 核对（先在这里做，因为它也是"我写对了吗"的证据） ----------
    g = conv2d(clean, GAUSS3)
    g_cv = cv2.filter2D(clean.astype(np.float32), -1, GAUSS3, borderType=cv2.BORDER_REFLECT_101)
    m = conv2d(clean, MEAN3)
    m_cv = cv2.filter2D(clean.astype(np.float32), -1, MEAN3, borderType=cv2.BORDER_REFLECT_101)
    med = median3(clean)
    med_cv = cv2.medianBlur(clean, 3)
    print("\n【⑤ 与 OpenCV 核对】")
    print(f"  高斯 conv2d vs cv2.filter2D 最大差 = {np.abs(g - g_cv).max():.5f}")
    print(f"  均值 conv2d vs cv2.filter2D 最大差 = {np.abs(m - m_cv).max():.5f}")
    print(f"  中值 median3 vs cv2.medianBlur 最大差 = {np.abs(med.astype(int) - med_cv.astype(int)).max()}（逐像素完全相同）")

    # ---------- 速度：全图尺寸下我们的写法 vs OpenCV ----------
    big = full[:1024, :1024].astype(np.float32)
    t0 = time.perf_counter(); conv2d(big, GAUSS3); t_ours = time.perf_counter() - t0
    t0 = time.perf_counter(); cv2.filter2D(big, -1, GAUSS3); t_cv = time.perf_counter() - t0
    print(f"\n【速度】1024×1024 高斯卷积：我们的 numpy 写法 {t_ours * 1000:.0f} ms，OpenCV {t_cv * 1000:.1f} ms（OpenCV 是 C++ 多线程，快是正常的）")

    # ---------- ③ 干净图：三种滤波对比 ----------
    print("\n【③ 干净图上的 PSNR（相对原图，越高越像原图）】")
    print(f"  均值3×3 : {psnr(m, clean):.2f} dB")
    print(f"  高斯3×3 : {psnr(g, clean):.2f} dB")
    print(f"  中值3×3 : {psnr(med, clean):.2f} dB")

    # ---------- ④ 椒盐噪声：三种滤波谁最干净 ----------
    noisy = add_salt_pepper(clean, ratio=0.05)
    m_n = conv2d(noisy, MEAN3)
    g_n = conv2d(noisy, GAUSS3)
    med_n = median3(noisy)
    print(f"\n【④ 加 5% 椒盐噪声（{int((noisy != clean).sum())} 个像素被改成 0 或 255）后，各滤波输出的 PSNR（相对干净原图）】")
    print(f"  加噪未处理: {psnr(noisy, clean):.2f} dB")
    print(f"  均值3×3   : {psnr(m_n, clean):.2f} dB")
    print(f"  高斯3×3   : {psnr(g_n, clean):.2f} dB")
    print(f"  中值3×3   : {psnr(med_n, clean):.2f} dB  ← 谁最干净一目了然")

    # ---------- 出图 ----------
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.8))
    top = [
        (clean, "原图 320×320（含肺纹理）"),
        (to_u8(m), f"均值 3×3\nPSNR {psnr(m, clean):.2f} dB"),
        (to_u8(g), f"高斯 3×3\nPSNR {psnr(g, clean):.2f} dB"),
        (to_u8(med), f"中值 3×3\nPSNR {psnr(med, clean):.2f} dB"),
    ]
    bottom = [
        (noisy, "原图 + 5% 椒盐噪声"),
        (to_u8(m_n), f"均值 3×3\nPSNR {psnr(m_n, clean):.2f} dB"),
        (to_u8(g_n), f"高斯 3×3\nPSNR {psnr(g_n, clean):.2f} dB"),
        (to_u8(med_n), f"中值 3×3\nPSNR {psnr(med_n, clean):.2f} dB"),
    ]
    for row, items in enumerate([top, bottom]):
        for col, (im, title) in enumerate(items):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(title, fontsize=11)
            ax.axis("off")
    fig.suptitle("03 · 均值 / 高斯 / 中值：上排干净图看模糊与边缘，下排椒盐噪声看谁最干净",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / "03_filters.png"
    fig.savefig(out, dpi=125, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
