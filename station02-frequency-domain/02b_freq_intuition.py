"""第 2 站 · Step 2 直观补课：一张图到了频域变成什么？频域的基本成分长什么样？

两张图（都是「看懂」用的示意图，数字不多）：
  out/02b_freq_basis.png
      频域的基本零件 = 一张张「条纹图」（二维正弦波 cos(2π(kx·x + ky·y)/N)）。
      第 1 行：同一方向、越来越密（周期 64 → 8 px）
      第 2 行：不同方向（横 / 斜 / 斜 / 更密）
      第 3 行：三张条纹图按强度相加 → 一个变复杂的图案（图像 = 很多条纹图叠起来）
      第 4 行：把这 8 个零件标在频谱坐标系上 + 读图要点
  out/02b_band_reconstruct.png
      真实胸片（中心 1024×1024）只保留部分频谱系数再逆变换：
      只剩直流 / 半径≤8 / ≤32 / ≤128 / 只留高频 → 各自重建出什么、PSNR 多少

运行：python 02b_freq_intuition.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, REAL_CXR_S1, load_gray, setup_font

N = 256  # 条纹示意图的分辨率（只影响示意图，不影响下面的真实胸片重建）


def grating(kx, ky, n=N):
    """二维正弦条纹：cos(2π(kx·x + ky·y)/n)，取值 -1..1。"""
    yy, xx = np.mgrid[0:n, 0:n]
    return np.cos(2 * np.pi * (kx * xx + ky * yy) / n)


def main():
    setup_font()

    # ============================================================
    #  图 A：频域的基本零件 = 条纹图
    # ============================================================
    # (编号, kx, ky, 说明, 在地图上的标签偏移)
    parts = [
        (4, 0, "竖条纹 · 周期 64 px", (0, 5.6)),
        (8, 0, "竖条纹 · 周期 32 px", (0, -6.2)),
        (16, 0, "竖条纹 · 周期 16 px", (0, 5.6)),
        (32, 0, "竖条纹 · 周期 8 px", (0, 5.6)),
        (0, 4, "横条纹 · 周期 64 px", (-0.5, 6.4)),
        (8, 4, "斜条纹 · 周期 29 px", (5.2, -1.8)),
        (4, -8, "斜条纹（另一头歪）· 周期 29 px", (0, -5.2)),
        (12, 8, "斜条纹 · 更密 · 周期 18 px", (0.5, 4.6)),
    ]
    marks = "①②③④⑤⑥⑦⑧"
    colors = ["#ffd34d", "#ffd34d", "#ffd34d", "#ffd34d", "#7fe3ff", "#ff8f6b", "#ff8f6b", "#c79bff"]

    fig = plt.figure(figsize=(13.6, 18.0))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1.12],
                          hspace=0.34, wspace=0.10,
                          left=0.07, right=0.985, top=0.93, bottom=0.03)

    row_notes = {0: "同一方向\n越来越密 →", 1: "方向不同 →", 2: "叠加 →"}

    for i, (kx, ky, desc, _off) in enumerate(parts):
        r, cidx = divmod(i, 4)
        ax = fig.add_subplot(gs[r, cidx])
        ax.imshow(grating(kx, ky), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"{marks[i]}  kx={kx}, ky={ky}\n{desc}", fontsize=10.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        if cidx == 0:
            ax.set_ylabel(row_notes[r], fontsize=11.5, fontweight="bold", labelpad=10)

    # ---- 第 3 行：三张条纹图按强度相加 ----
    terms = [(0.55, (8, 0), "0.55 × ②"),
             (0.50, (0, 4), "＋ 0.50 × ⑤"),
             (0.50, (8, 4), "＋ 0.50 × ⑥")]
    total = sum(w * grating(*k) for w, k, _ in terms)
    span = float(np.abs(total).max())
    for j, (w, k, label) in enumerate(terms):
        ax = fig.add_subplot(gs[2, j])
        ax.imshow(w * grating(*k), cmap="gray", vmin=-w, vmax=w)
        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(row_notes[2], fontsize=11.5, fontweight="bold", labelpad=10)
    ax = fig.add_subplot(gs[2, 3])
    ax.imshow(total, cmap="gray", vmin=-span, vmax=span)
    ax.set_title("＝ 加起来：变复杂了", fontsize=10.5, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    # ---- 第 4 行：这 8 个零件在频谱坐标系里的位置 + 读图要点 ----
    ax = fig.add_subplot(gs[3, 0:2])
    lim = 46
    ax.set_facecolor("#101018")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color="0.45", lw=0.8); ax.axvline(0, color="0.45", lw=0.8)
    ax.scatter([0], [0], s=40, c="white", zorder=6)
    for i, (kx, ky, desc, off) in enumerate(parts):
        for sx, sy in ((kx, ky), (-kx, -ky)):
            ax.scatter([sx], [sy], s=95, c=colors[i], edgecolor="white", linewidth=0.8, zorder=5)
        ax.text(kx + off[0], ky + off[1], marks[i], color=colors[i], fontsize=16, fontweight="bold",
                ha="center", va="center", zorder=7)
    ax.annotate("中心 = 直流（DC）\n整张图的平均亮度", xy=(0, 0), xytext=(12, -40),
                color="white", fontsize=10, arrowprops=dict(arrowstyle="->", color="white", lw=1.3))
    ax.set_xlabel("kx（横向的周期数 / 幅）→ 往右偏 = 竖条纹越来越密", fontsize=10.5, color="0.15")
    ax.set_ylabel("ky（纵向的周期数 / 幅）→ 往上偏 = 横条纹越来越密", fontsize=9.8, color="0.15")
    ax.tick_params(colors="0.25", labelsize=8.5)
    ax.set_title("把这 8 个零件标在「频谱坐标系」上（只画中心 ±46 周期/幅）", fontsize=11.5, fontweight="bold", pad=8)

    axt = fig.add_subplot(gs[3, 2:4])
    axt.axis("off")
    notes = [
        ("怎么读这张地图", True),
        ("", False),
        ("· 中心白点 = 直流（DC）= 整张图的平均亮度", False),
        ("· 每个彩点 = 上面的一张条纹图（一维正弦波搬到二维）", False),
        ("· 余弦条纹在实图里总成对出现 → 每个编号都有对称的两个点", False),
        ("· 离中心越远 = 条纹越密（周期越短）", False),
        ("· 往右偏 = 竖条纹；往上偏 = 横条纹；斜着偏 = 斜条纹", False),
        ("· 一张图 = 每个点的条纹图 × 该点的强度，全部加起来", False),
        ("", False),
        ("「频谱」就是这张图：", True),
        ("  位置 → 用哪种条纹（多密、什么方向）", False),
        ("  亮度 → 这种条纹在图里有多强（振幅）", False),
        ("  相位 → 条纹往旁边挪了多少（后面 Step 5 讲）", False),
    ]
    y = 0.97
    for line, bold in notes:
        if line == "":
            y -= 0.05
            continue
        axt.text(0.02, y, line, transform=axt.transAxes, fontsize=11.2 if bold else 10.6,
                 fontweight="bold" if bold else "normal", color="0.12" if bold else "0.25",
                 va="top", ha="left")
        y -= 0.075 if bold else 0.078
    axt.set_title("读图要点", fontsize=11.5, fontweight="bold", pad=8)

    fig.suptitle("Step 2 直观补课 A · 频域的基本零件：一张张「条纹图」（二维正弦波）", fontsize=16, fontweight="bold")
    out1 = OUT / "02b_freq_basis.png"
    fig.savefig(out1, dpi=140)
    plt.close(fig)
    print(f"已保存 {out1}")

    # ============================================================
    #  图 B：真实胸片只留一部分频谱系数 → 重建出什么
    # ============================================================
    full = load_gray(REAL_CXR_S1)
    h, w = full.shape
    n = 1024
    y0, x0 = (h - n) // 2, (w - n) // 2
    crop = full[y0:y0 + n, x0:x0 + n].astype(np.float64)
    c = n // 2
    F = np.fft.fftshift(np.fft.fft2(crop))
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(yy - c, xx - c)

    def recon(mask):
        return np.fft.ifft2(np.fft.ifftshift(F * mask)).real

    def psnr(a, b):
        mse = float(np.mean((a - b) ** 2))
        return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")

    print("=" * 70)
    print("【直观补课 B】真实胸片（中心 1024×1024 裁剪）只保留部分频谱系数：")
    print(f"  系数总数 = {n*n:,}，原图均值 = {crop.mean():.2f}（= 直流系数 / N²）")

    panels = [(crop, "原图：真实胸片中心 1024×1024 裁剪\n（输入）", 0, 255)]
    for R in (0, 8, 32, 128):
        mask = rad <= R
        rec = recon(mask)
        cnt = int(mask.sum())
        p = psnr(crop, rec)
        print(f"  半径≤{R:<4} 系数 {cnt:>7,} 个（{100*cnt/n/n:.4g}%）  PSNR {p:6.2f} dB  重建范围 [{rec.min():.1f}, {rec.max():.1f}]")
        if R == 0:
            title = f"只剩直流：1 个系数（0.0001%）\n= 整张图一个均匀的灰（均值 {rec.mean():.0f}）· PSNR {p:.1f} dB"
        else:
            title = f"留半径 ≤ {R}：{cnt:,} 个系数（{100*cnt/n/n:.2g}%）\nPSNR {p:.1f} dB"
        panels.append((rec, title, 0, 255))

    hp = recon(rad > 8)
    p_hp = psnr(crop, hp)
    print(f"  只留高频(>8)  系数 {int((rad>8).sum()):>7,} 个  （均值 {hp.mean():.2f}，范围 [{hp.min():.1f}, {hp.max():.1f}]）")
    s = float(np.percentile(np.abs(hp), 99.0))
    panels.append((hp, "只留高频（把半径 ≤ 8 的低频挖掉）\n只剩边缘 / 纹理 / 噪声（中灰 = 0）", -s, s))

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 11.8))
    for ax, (im, title, vmin, vmax) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.885, bottom=0.02, wspace=0.06, hspace=0.2)
    fig.suptitle("Step 2 直观补课 B · 只保留一部分频谱系数，真实胸片重建出来是什么样？", fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.5, 0.938,
             "左上 = 原图；其余 = 把它翻到频域、只留一部分系数、再翻回来。系数越少图越糊：先出来大块的明暗（低频），细节、边缘、噪声（高频）最后才补上。",
             ha="center", fontsize=11, color="0.25")
    out2 = OUT / "02b_band_reconstruct.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    print(f"已保存 {out2}")


if __name__ == "__main__":
    main()
