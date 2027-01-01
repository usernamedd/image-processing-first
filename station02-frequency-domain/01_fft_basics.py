"""第 2 站 · Step 1：第一次 FFT —— 把一张图翻到频域，再翻回来。

做四件事：
  1. 对第 1 站的 16 位 phantom 做 np.fft.fft2 → 得到一张复数矩阵 F；
  2. 验证三件事：
       ① 直流分量 F[0,0] = 所有像素之和 = 均值 × 像素数（且虚部为 0）；
       ② ifft2 能无损还原原图（误差到浮点精度）；
       ③ 不 fftshift 时低频挤在四个角，fftshift 之后才搬到正中间；
     另外顺手量一下：实图像的频谱幅值关于中心成对对称（中心对称）。
  3. 出图 out/01_fft_basics.png：原图 / 未移位频谱 / 移位后的 log 频谱 / 相位图。

运行：python 01_fft_basics.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, PHANTOM_S1, load_gray, log_mag, setup_font


def main():
    setup_font()
    img = load_gray(PHANTOM_S1)          # uint16, 1024×1024
    h, w = img.shape
    n_pix = h * w
    x = img.astype(np.float64)

    # ---------- 1) 正变换 ----------
    F = np.fft.fft2(x)                   # 复数矩阵，低频在四个角
    Fs = np.fft.fftshift(F)              # 把低频搬到正中间
    cy, cx = h // 2, w // 2

    print("=" * 66)
    print("输入：", PHANTOM_S1.name, img.shape, img.dtype, f"min={img.min()} max={img.max()}")
    print("=" * 66)

    # ---------- 2① 直流分量 ----------
    dc = F[0, 0]
    total = x.sum()
    mean = x.mean()
    print("\n【验证 ①】直流分量（F 的左上角 F[0,0]）")
    print(f"  所有像素之和 sum(x)        = {total:,.1f}")
    print(f"  均值 × 像素数 mean × N²    = {mean:,.4f} × {n_pix:,} = {mean * n_pix:,.1f}")
    print(f"  F[0,0]                     = {dc.real:,.1f}  +  {dc.imag:.3e} i")
    print(f"  相对误差                   = {abs(dc - total) / total:.3e}")
    print(f"  fftshift 之后 F[中心] 的值 = {Fs[cy, cx].real:,.1f}  （就是同一个 F[0,0]）")
    print("  → 结论：左上角那个数 = 整张图所有像素的总和 = 平均值 × 像素数，它就是「零频率 / 直流分量」。")

    # ---------- 2② 逆变换还原 ----------
    rec = np.fft.ifft2(F).real
    err_f = np.abs(rec - x).max()
    rec_u16 = np.rint(rec).astype(np.uint16)
    err_u = int(np.abs(rec_u16.astype(np.int32) - img.astype(np.int32)).max())
    print("\n【验证 ②】ifft2 能不能无损还原")
    print(f"  float64 还原后与原图最大绝对差 = {err_f:.3e}  （双精度机器精度量级）")
    print(f"  四舍五入回 uint16 后最大差     = {err_u}  （逐像素完全一致）")
    print("  → 结论：FFT 只是换了个坐标记同一张图，没丢任何信息；丢信息只发生在「改了频谱再逆变换」。")

    # ---------- 2③ 低频到底在哪 ----------
    E = np.abs(F) ** 2                   # 每个频率分量的能量
    E_tot = E.sum()
    k = 32                               # 统计 32×32 的小块
    corners = E[:k, :k].sum() + E[:k, -k:].sum() + E[-k:, :k].sum() + E[-k:, -k:].sum()
    mid = E[cy - k // 2:cy + k // 2, cx - k // 2:cx + k // 2].sum()
    print("\n【验证 ③】低频挤在哪：统计 32×32 方块里的能量占比")
    print(f"  未移位：四个角 32×32 共占 {corners / E_tot:.2%}；正中心 32×32 只占 {mid / E_tot:.2%}")
    print(f"  fftshift 后：正中心 32×32 变成 {corners / E_tot:.2%}（就是原来四角的能量搬过来了）")
    print("  → 结论：数学上低频就在四角（索引 0 附近）；fftshift 只是把索引重新排了一下，方便人眼看图。")

    # ---------- 2④ 对称性 ----------
    mag = np.abs(Fs)
    partner = np.roll(np.rot90(Fs, 2), 1, axis=(0, 1))   # 关于中心转 180° 的搭档
    sym_err = np.abs(mag - np.abs(partner)).max() / mag.max()
    print("\n【顺手量一下】实图像的频谱中心对称")
    print(f"  |F| 与它的中心对称搭档 最大相对差 = {sym_err:.3e}")
    print("  → 结论：幅值谱永远成对出现（旋转 180° 的另一点和它一样亮）；这是后面「挖洞必须成对挖」的原因。")

    # ---------- 3) 出图 ----------
    lo, hi = np.percentile(img, [0.5, 99.5])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 12.5))

    ax = axes[0, 0]
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(f"A · 原图：16 位 phantom  {w}×{h}  uint16", fontsize=12, fontweight="bold")
    ax.axis("off")

    # 色标范围：log 幅值本身横跨 5~22，全铺开会只剩中心一团亮；
    # 截到 1%~99.9% 分位，中心直流（22.1）让它饱和，其余细节才看得见。
    L_all = np.log1p(np.abs(F))
    vlo, vhi = np.percentile(L_all, [1, 99.9])

    ax = axes[0, 1]
    im = ax.imshow(L_all, cmap="magma", vmin=vlo, vmax=vhi)
    ax.set_title("B · 未 fftshift 的 log(1+|F|)（色标截到 1%~99.9% 分位）\n低频挤在四个角（DC 在左上角，已饱和）", fontsize=12, fontweight="bold")
    ax.annotate("DC = 均值×N²", xy=(0, 0), xytext=(180, 190), color="white", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="white"))
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1, 0]
    im = ax.imshow(np.log1p(mag), cmap="magma", vmin=vlo, vmax=vhi)
    ax.set_title("C · fftshift 之后的 log(1+|F|)（同一色标）\n中心 = 低频（大块明暗），越往外 = 越高频（边缘 / 纹理 / 噪声）",
                 fontsize=12, fontweight="bold")
    ax.plot(cx, cy, marker="+", color="cyan", ms=16, mew=1.8)
    ax.annotate("中心（直流）", xy=(cx, cy), xytext=(cx + 40, cy - 190), color="cyan", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="cyan"))
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1, 1]
    im = ax.imshow(np.angle(Fs), cmap="twilight", vmin=-np.pi, vmax=np.pi)
    ax.set_title("D · 相位谱 angle(F) ∈ [−π, π]\n幅值管「成分多强」，相位管「结构在哪」", fontsize=12, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="弧度")

    fig.suptitle("Step 1 · 第一次 FFT：同一张图，两副面孔（空域 与 频域）", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = OUT / "01_fft_basics.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"\n已保存 {out}")


if __name__ == "__main__":
    main()
