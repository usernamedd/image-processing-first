"""第 2 站 · Step 3：频域三把刀 —— 低通 / 高通 / 陷波（本站核心）

做五件事，每一排一张图（out/03_freq_filters_r1..r5.png），并拼成一张 out/03_freq_filters.png：
  r1  高斯低通：频谱上乘「中心 1、往外 exp(-D²/2D0²) 衰减」的遮罩 → 图变糊（D0 = 8 / 24 / 64）
  r2  理想低通（半径 R 的圆内保留、圆外清零）vs 高斯低通：同一半径 24，硬切 vs 软降
  r3  高通 = 1 − 低通：只剩边缘和轮廓，平坦区变中灰（0）
  r4  陷波：在纯正弦条纹图的频谱上把 ±16 那一对点挖掉 → 图变成一块均匀的灰
  r5  验证「频域乘 ≡ 空域卷积」：频域乘高斯遮罩 == 空域卷积同一个高斯核（最大差 ~1e-12）

运行：python 03_freq_filters.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import convolve as nd_convolve
from scipy.ndimage import gaussian_filter

from common import (OUT, REAL_CXR_S1, STRIPES, load_gray, psnr_u8, setup_font,
                    stack_rows)

N = 1024  # 真实胸片中心裁剪边长


def gauss_mask(rad, d0):
    """高斯低通遮罩：H(D) = exp(-D² / (2·D0²))。D0 处 H≈0.606。"""
    return np.exp(-(rad ** 2) / (2.0 * d0 ** 2))


def ideal_mask(rad, r):
    """理想低通遮罩：半径 R 的圆内保留（1）、圆外清零。硬切。"""
    return (rad <= r).astype(np.float64)


def recon(f_shift, h):
    """把（已 fftshift 的）频谱乘遮罩 H，再逆变换回实图像。"""
    return np.fft.ifft2(np.fft.ifftshift(f_shift * h)).real


def energy_frac(f_shift, h):
    """遮罩后保留了原频谱多少能量（平方和占比）。"""
    p = np.abs(f_shift) ** 2
    return float((p * h ** 2).sum() / p.sum())


def save_row(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print(f"已保存 {p}")
    return p


def main():
    setup_font()

    # ---------------- 准备：真实胸片中心 1024×1024（8 位） ----------------
    full = load_gray(REAL_CXR_S1)
    h0, w0 = full.shape
    y0, x0 = (h0 - N) // 2, (w0 - N) // 2
    img = full[y0:y0 + N, x0:x0 + N].astype(np.float64)
    c = N // 2
    yy, xx = np.mgrid[0:N, 0:N]
    rad = np.hypot(yy - c, xx - c)
    F = np.fft.fftshift(np.fft.fft2(img))
    rows = []

    print("=" * 72)
    print("Step 3 · 频域三把刀（输入 = 真实胸片中心 1024×1024，8 位，均值 %.2f）" % img.mean())

    # ============================================================
    #  r1 · 高斯低通 D0 = 8 / 24 / 64
    # ============================================================
    d0_list = [8, 24, 64]
    res_g = {}
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.5))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("原图（输入）\n真实胸片中心 1024×1024", fontsize=11, fontweight="bold")
    for ax, d0 in zip(axes[1:], d0_list):
        h = gauss_mask(rad, d0)
        rec = recon(F, h)
        res_g[d0] = rec
        ef = energy_frac(F, h)
        p = psnr_u8(img, rec)
        print(f"  [r1 高斯低通] D0={d0:<3} 能量保留 {100*ef:6.2f}%  PSNR(相对原图) {p:5.2f} dB  "
              f"结果范围 [{rec.min():.1f}, {rec.max():.1f}]")
        ax.imshow(rec, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"高斯低通 D0={d0}\n能量保留 {100*ef:.1f}% · PSNR {p:.1f} dB", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 3 · ① 高斯低通：频谱上乘一个「中心 1、往外越来越小」的遮罩（D0 越大糊得越狠）",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    rows.append(save_row(fig, "03_freq_filters_r1.png"))

    # ============================================================
    #  r2 · 理想低通 vs 高斯低通（同一半径 24）
    # ============================================================
    R = 24
    h_id = ideal_mask(rad, R)
    rec_id = recon(F, h_id)
    h_ga = gauss_mask(rad, R)
    rec_ga = res_g[R]
    ef_id, ef_ga = energy_frac(F, h_id), energy_frac(F, h_ga)
    p_id, p_ga = psnr_u8(img, rec_id), psnr_u8(img, rec_ga)
    # 振铃强度：理想低通结果相对高斯低通结果的「多余起伏」，取最平区域（大块均匀处）看
    ring_std = float(np.std(rec_id - rec_ga))
    print(f"  [r2 理想低通] R={R}  能量保留 {100*ef_id:6.2f}%  PSNR {p_id:5.2f} dB  （高斯 D0=24：{100*ef_ga:.2f}% / {p_ga:.2f} dB）")
    print(f"  [r2 振铃] 理想结果 − 高斯结果 的标准差 = {ring_std:.2f} 灰阶（理想低通多出来的波纹）")

    z0, z1 = c - 80, c + 80  # 遮罩只看中心 161×161（±80 周期/幅），不然 1024 幅里只有一个小点
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.5))
    axes[0].imshow(h_ga[z0:z1, z0:z1], cmap="inferno", vmin=0, vmax=1)
    axes[0].set_title("高斯遮罩 D0=24（中心 ±80 放大）\n中心 1 → 往外平滑降到 0（软降）", fontsize=11, fontweight="bold")
    axes[1].imshow(h_id[z0:z1, z0:z1], cmap="inferno", vmin=0, vmax=1)
    axes[1].set_title("理想遮罩 R=24（中心 ±80 放大）\n圆内 1、圆外 0，边界一刀切（硬切）", fontsize=11, fontweight="bold")
    axes[2].imshow(rec_id, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"理想低通 R=24\n能量保留 {100*ef_id:.1f}% · PSNR {p_id:.1f} dB", fontsize=11, fontweight="bold")
    axes[3].imshow(rec_ga, cmap="gray", vmin=0, vmax=255)
    axes[3].set_title(f"高斯低通 D0=24\n能量保留 {100*ef_ga:.1f}% · PSNR {p_ga:.1f} dB", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 3 · ② 理想低通（硬切）vs 高斯低通（软降）：同样是半径 24，切法不一样",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    rows.append(save_row(fig, "03_freq_filters_r2.png"))

    # ============================================================
    #  r3 · 高通 = 1 − 低通
    # ============================================================
    res_hp = {}
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.5))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("原图（输入）", fontsize=11, fontweight="bold")
    for ax, d0 in zip(axes[1:], d0_list):
        hp = recon(F, 1.0 - gauss_mask(rad, d0))
        res_hp[d0] = hp
        ef = energy_frac(F, 1.0 - gauss_mask(rad, d0))
        s = float(np.percentile(np.abs(hp), 99.5))
        print(f"  [r3 高通] D0={d0:<3} 能量保留 {100*ef:5.2f}%  均值 {hp.mean():+.4f}  "
              f"范围 [{hp.min():+.1f}, {hp.max():+.1f}]  显示截到 ±{s:.1f}")
        ax.imshow(hp, cmap="gray", vmin=-s, vmax=s)
        ax.set_title(f"高通 = 1 − 低通（D0={d0}）\n能量保留 {100*ef:.2f}% · 只剩边缘 / 纹理", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 3 · ③ 高通 = 1 − 低通：把低频（大块明暗）扣掉，只剩高频（边缘 / 纹理 / 噪声），中灰 = 0",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    rows.append(save_row(fig, "03_freq_filters_r3.png"))

    # ============================================================
    #  r4 · 陷波：stripes_sine 的 ±16 一对点挖掉
    # ============================================================
    st = load_gray(STRIPES).astype(np.float64)
    n = st.shape[0]
    cs = n // 2
    Fs = np.fft.fftshift(np.fft.fft2(st))
    mag = np.abs(Fs)
    yy2, xx2 = np.mgrid[0:n, 0:n]
    rad2 = np.hypot(yy2 - cs, xx2 - cs)
    work = mag.copy()
    work[rad2 <= 10] = 0  # 把中心直流附近挖掉，剩下最强的就是条纹峰
    py, px = np.unravel_index(np.argmax(work), work.shape)
    dy, dx = py - cs, px - cs
    # 陷波遮罩：在 (dy, dx) 和它的对称点 (-dy, -dx) 各挖一个半径 3 的小圆
    r_notch = 3
    Hn = np.ones((n, n))
    for sy, sx in ((dy, dx), (-dy, -dx)):
        Hn[np.hypot(yy2 - (cs + sy), xx2 - (cs + sx)) <= r_notch] = 0.0
    st_notch = np.fft.ifft2(np.fft.ifftshift(Fs * Hn)).real
    print(f"  [r4 陷波] 自动找峰：去掉中心半径 10 后最强点在 (dy={dy:+d}, dx={dx:+d})，|F|={mag[py,px]:,.0f}，"
          f"对称点 |F|={mag[cs-dy, cs-dx]:,.0f}")
    print(f"  [r4 陷波] 挖掉 ±({dy},{dx}) 半径 {r_notch} 的两个小圆（共 {int((Hn==0).sum())} 个频点，"
          f"占 {100*(Hn==0).sum()/n/n:.3f}%）")
    print(f"  [r4 陷波] 原图 范围 [{st.min():.0f}, {st.max():.0f}] 标准差 {st.std():.3f}  →  "
          f"陷波后 范围 [{st_notch.min():.1f}, {st_notch.max():.1f}] 标准差 {st_notch.std():.4f}")
    print(f"  [r4 陷波] 陷波后与常数 128 的最大偏差 = {np.abs(st_notch - 128).max():.4f} 灰阶")

    L0 = np.log1p(np.abs(Fs))[cs - 48:cs + 48, cs - 48:cs + 48]
    vhi = float(L0.max()) + 0.3
    vlo = 11.5  # 下限抬高：沿竖线的弱毛刺（log 4.8~9.4）是 uint8 取整的痕迹，不画出来

    def spec_panel(ax, Fx, title, marks=None):
        L = np.log1p(np.abs(Fx))[cs - 48:cs + 48, cs - 48:cs + 48]
        ax.imshow(L, cmap="magma", vmin=vlo, vmax=vhi)
        if marks:
            for my, mx in marks:
                ax.scatter([48 + mx], [48 + my], s=180, facecolors="none", edgecolors="#5cf2ff", linewidths=1.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])

    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.5))
    axes[0].imshow(st, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("原图：纯正弦横纹\n周期 32 px · 振幅 100", fontsize=11, fontweight="bold")
    spec_panel(axes[1], Fs, "它的频谱（中心 ±48 放大 · 色标 11.5~17.6）\n只有 DC + 上下两个亮点（青圈）", marks=[(dy, dx), (-dy, -dx)])
    axes[2].imshow(st_notch, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(f"陷波后：挖掉那一对点\n整张图变成均匀灰 {st_notch.mean():.1f}（标准差 {st_notch.std():.2f}）",
                      fontsize=11, fontweight="bold")
    spec_panel(axes[3], Fs * Hn, "陷波后的频谱\n两个亮点被挖成黑洞，其余一个没动")
    for ax in [axes[0], axes[2]]:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 3 · ④ 陷波：在频谱上把指定位置挖掉 —— 只干掉「那一种条纹」，别的频率一个不动",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    rows.append(save_row(fig, "03_freq_filters_r4.png"))

    # ============================================================
    #  r5 · 验证：频域乘遮罩 ≡ 空域卷积高斯核
    # ============================================================
    sigma = 4.0            # 空域高斯核的标准差（像素）
    ks = 61                # 核大小 61×61（±7.5σ，尾巴截断误差 ~1e-12）
    ax_k = np.arange(ks) - ks // 2
    ky_, kx_ = np.meshgrid(ax_k, ax_k, indexing="ij")
    kernel = np.exp(-(kx_ ** 2 + ky_ ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    # 频域对应遮罩：H(D) = exp(-D² / (2 σf²))，σf = N / (2πσ)  （D 单位：周期/幅）
    d0_eq = N / (2 * np.pi * sigma)
    H_eq = gauss_mask(rad, d0_eq)
    rec_freq = recon(F, H_eq)
    # 空域卷积：把 61×61 核放到 N×N 中心，scipy 环绕边界（wrap）= 周期延拓，和 FFT 的边界假设一致
    Kpad = np.zeros((N, N))
    Kpad[:ks, :ks] = kernel
    Kpad = np.roll(Kpad, (-(ks // 2), -(ks // 2)), axis=(0, 1))
    # 卷积 = ifft(fft(img)·fft(K))；这里直接用 scipy.ndimage 的 wrap 卷积做「独立的空域实现」
    rec_spatial = nd_convolve(img, kernel, mode="wrap")
    rec_reflect = gaussian_filter(img, sigma=sigma, mode="reflect", truncate=4.0)
    diff = rec_freq - rec_spatial
    max_diff = float(np.abs(diff).max())
    max_diff_reflect = float(np.abs(rec_freq - rec_reflect).max())
    interior = slice(80, N - 80)
    max_diff_reflect_in = float(np.abs(rec_freq - rec_reflect)[interior, interior].max())
    print(f"  [r5 验证] σ={sigma} px ↔ D0 = N/(2πσ) = {d0_eq:.2f} 周期/幅；空域核 {ks}×{ks}（权重和 1）")
    print(f"  [r5 验证] 频域乘遮罩 vs 空域 wrap 卷积：最大绝对差 = {max_diff:.3e} 灰阶（浮点误差量级）")
    print(f"  [r5 验证] 频域乘遮罩 vs scipy gaussian_filter(mode='reflect')：整图最大差 {max_diff_reflect:.2f} 灰阶，"
          f"去掉四周 80 px 后 {max_diff_reflect_in:.3e} 灰阶 → 差别只在边界假设")

    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.5))
    kshow = kernel[ks // 2 - 10:ks // 2 + 11, ks // 2 - 10:ks // 2 + 11]
    axes[0].imshow(kshow, cmap="inferno")
    axes[0].set_title(f"空域：高斯核 {ks}×{ks}（σ={sigma} px）\n图中只显示中心 21×21", fontsize=11, fontweight="bold")
    axes[1].imshow(rec_freq, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"频域做法：FFT × 遮罩 D0={d0_eq:.1f}\n再逆变换", fontsize=11, fontweight="bold")
    axes[2].imshow(rec_spatial, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("空域做法：拿同一个高斯核\n直接卷积（环绕边界）", fontsize=11, fontweight="bold")
    axes[3].imshow(diff * 1e12, cmap="RdBu_r", vmin=-6, vmax=6)
    axes[3].set_title(f"两者相减再放大 10¹² 倍\n最大差 {max_diff:.1e} 灰阶 ≈ 0（只剩浮点误差）", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 3 · ⑤ 验证「频域乘一个遮罩 ≡ 空域卷积一个核」：两种做法算出来的是同一张图",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    rows.append(save_row(fig, "03_freq_filters_r5.png"))

    big = stack_rows(rows, OUT / "03_freq_filters.png")
    print(f"已拼合 {big}")


if __name__ == "__main__":
    main()
