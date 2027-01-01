"""第 2 站 · Step 4：实战 —— 陷波去条纹

输入：data/phantom_striped_16bit.tif（第 1 站的 16 位 phantom + 周期 8 px、振幅 ±240 的横纹）
参照：../station01-what-is-an-image/data/phantom_dr_16bit.tif（干净原图，只读）

做四件事（每排一张图 out/04_notch_destripe_r1..r4.png，并拼成 out/04_notch_destripe.png）：
  r1  问题长什么样：干净参照 / 带条纹输入 / 两者的局部 256×256 放大
  r2  靶点在哪：频谱上「挖掉中心半径 100 的低频区，找剩下最强点」→ 自动定位 (dy=±128, dx=0)；
      以及陷波（挖半径 r 的小圆）前后的频谱局部放大
  r3  结果：陷波去条纹后的全图 + 局部放大，并与空域均值 3×3 / 高斯 3×3 对比（看谁把肺纹理也糊了）
  r4  陷波半径 r 怎么选：PSNR（相对干净原图）随 r 变化的曲线 + 各方法 PSNR 柱状图

运行：python 04_notch_destripe.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from common import (OUT, PHANTOM_S1, PHANTOM_STRIPED, load_gray, setup_font,
                    stack_rows)

N = 1024
FULL = 16383.0  # 14 位满量程（PSNR 的分母尺度）


def psnr16(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 10 * np.log10(FULL ** 2 / mse) if mse > 0 else float("inf")


def notch_mask(n, peaks, r):
    """在 peaks（[(dy,dx), ...]，相对中心）各挖一个半径 r 的圆（置 0），其余为 1。"""
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    h = np.ones((n, n))
    for dy, dx in peaks:
        h[np.hypot(yy - (c + dy), xx - (c + dx)) <= r] = 0.0
    return h


def recon(f_shift, h):
    return np.fft.ifft2(np.fft.ifftshift(f_shift * h)).real


def main():
    setup_font()

    clean = load_gray(PHANTOM_S1).astype(np.float64)
    striped = load_gray(PHANTOM_STRIPED).astype(np.float64)
    assert clean.shape == striped.shape == (N, N)
    c = N // 2
    yy, xx = np.mgrid[0:N, 0:N]
    rad = np.hypot(yy - c, xx - c)

    F = np.fft.fftshift(np.fft.fft2(striped))
    mag = np.abs(F)
    Fc = np.fft.fftshift(np.fft.fft2(clean))

    print("=" * 72)
    print("Step 4 · 陷波去条纹（输入 phantom_striped_16bit.tif，1024×1024，uint16）")
    print(f"  带条纹输入 vs 干净原图：PSNR = {psnr16(striped, clean):.2f} dB（这就是「不处理」的基线）")
    print(f"  条纹本身：振幅 240，范围 [{striped.min():.0f}, {striped.max():.0f}]，均值 {striped.mean():.2f}（干净图均值 {clean.mean():.2f}）")

    # ---------- 自动找峰：挖掉中心半径 100 的低频区，找剩下最强点 ----------
    search_r = 100
    work = mag.copy()
    work[rad <= search_r] = 0
    py, px = np.unravel_index(np.argmax(work), work.shape)
    dy, dx = py - c, px - c
    partner = (-dy, -dx)
    peaks = [(dy, dx), partner]
    amp_before = 2 * mag[py, px] / N ** 2
    ring = (rad >= 110) & (rad <= 146)
    log_spec = np.log1p(mag)
    print(f"  [自动找峰] 挖掉中心半径 {search_r} 的低频区后，最强点在 (dy={dy:+d}, dx={dx:+d})："
          f"|F| = {mag[py, px]:,.0f}，log = {log_spec[py, px]:.2f}")
    print(f"  [自动找峰] 对称搭档 (dy={partner[0]:+d}, dx={partner[1]:+d})：|F| = {mag[c + partner[0], c + partner[1]]:,.0f}")
    print(f"  [自动找峰] 反算振幅 2|F|/N² = {amp_before:.2f}（造图时设的 240）；周期 = {N}/{abs(dy)} = {N // abs(dy)} px")
    print(f"  [自动找峰] 同位置干净图 |F| = {np.abs(Fc[py, px]):,.0f}（log {np.log1p(np.abs(Fc[py, px])):.2f}），"
          f"环带 110~146 中位 log = {np.median(log_spec[ring]):.2f}")

    # ---------- 半径扫描 ----------
    radii = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48]
    sweep = []
    for r in radii:
        h = notch_mask(N, peaks, r)
        rec = recon(F, h)
        sweep.append((r, psnr16(rec, clean), 2 * np.abs((F * h)[py, px]) / N ** 2, int((h == 0).sum())))
        print(f"  [半径扫描] r={r:<3} 挖掉 {int((h==0).sum()):>5} 个频点（{100*(h==0).sum()/N/N:.4f}%）  "
              f"PSNR = {sweep[-1][1]:6.2f} dB  峰值残余振幅 = {sweep[-1][2]:.4f}")
    best_r, best_psnr = max(((r, p) for r, p, _, _ in sweep), key=lambda t: t[1])
    print(f"  [半径扫描] 最小半径 r={best_r} 就够：PSNR {best_psnr:.2f} dB；r 越大 PSNR 单调下降（r=48 只剩 {sweep[-1][1]:.2f} dB）")

    # ---------- 选定 r，出结果 ----------
    # 理论最小 r=1 已够（88.2 dB）；工程上取 r=2，在峰值周围多留一圈余量，防真实条纹不纯 / 有相位漂移
    r_use = 2
    H = notch_mask(N, peaks, r_use)
    destriped = recon(F, H)
    destriped_u16 = np.clip(np.rint(destriped), 0, 65535)
    amp_after = 2 * np.abs((F * H)[py, px]) / N ** 2

    # ---------- 空域对照：均值 3×3 / 高斯 3×3 / 中值 3×3 ----------
    from scipy.ndimage import median_filter, uniform_filter
    mean3 = uniform_filter(striped, size=3, mode="reflect")
    gauss3 = gaussian_filter(striped, sigma=0.8, mode="reflect")
    med3 = median_filter(striped, size=3, mode="reflect")
    base = {"带条纹输入（不处理）": psnr16(striped, clean),
            f"频域陷波 r={r_use}": psnr16(destriped, clean),
            "空域均值 3×3": psnr16(mean3, clean),
            "空域高斯 3×3": psnr16(gauss3, clean),
            "空域中值 3×3": psnr16(med3, clean)}
    print(f"  [结果] 陷波 r={r_use} 后：峰值残余振幅 {amp_after:.6f}（原 {amp_before:.2f}），"
          f"PSNR = {psnr16(destriped, clean):.2f} dB，取整回 uint16 后 = {psnr16(destriped_u16, clean):.2f} dB")
    for k, v in base.items():
        print(f"  [对比] {k:<16} PSNR = {v:6.2f} dB")
    # 纹理保留：与干净图的高频（细节）相关程度 —— 用 5×5 均值残差当「纹理」
    def detail(x):
        return x - uniform_filter(x, size=9, mode="reflect")
    d_clean = detail(clean)
    for name, x in [("陷波", destriped), ("均值3×3", mean3), ("高斯3×3", gauss3), ("中值3×3", med3)]:
        dx_ = detail(x)
        corr = float(np.corrcoef(d_clean.ravel(), dx_.ravel())[0, 1])
        ratio = float(dx_.std() / d_clean.std())
        print(f"  [纹理保留] {name:<8} 细节与干净图相关系数 {corr:.4f}，细节幅度是干净图的 {100*ratio:5.1f}%")

    # ============================================================
    #  画图
    # ============================================================
    rows = []
    # 局部放大区域：取含肺纹理 + 肋骨的一块 256×256
    y0, x0 = 300, 300
    zs = (slice(y0, y0 + 256), slice(x0, x0 + 256))

    # ---- r1 问题 ----
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.6))
    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=FULL)
    axes[0].set_title("干净参照：第 1 站 phantom\n（没有条纹，PSNR 的「标准答案」）", fontsize=11, fontweight="bold")
    axes[1].imshow(striped, cmap="gray", vmin=0, vmax=FULL)
    axes[1].set_title(f"带条纹输入\n+240·cos(2π·128y/1024)：周期 8 px、±240", fontsize=11, fontweight="bold")
    axes[2].imshow(striped[zs], cmap="gray", vmin=0, vmax=FULL)
    axes[2].set_title("输入 · 局部 256×256 放大\n能看见一层细横纹", fontsize=11, fontweight="bold")
    axes[3].imshow(clean[zs], cmap="gray", vmin=0, vmax=FULL)
    axes[3].set_title("干净参照 · 同一块放大\n（对比用）", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 4 · ① 问题：胸片模体上叠了一层肉眼几乎看不见的细横纹（模拟滤线栅残留）",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.02, wspace=0.05)
    p = OUT / "04_notch_destripe_r1.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    # ---- r2 靶点 + 陷波前后频谱 ----
    L = log_spec
    half = 256
    Ls = L[c - half:c + half, c - half:c + half]
    vlo, vhi = np.percentile(Ls, [2, 99.8])
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.6))
    axes[0].imshow(Ls, cmap="magma", vmin=vlo, vmax=vhi)
    axes[0].scatter([half + dx], [half + dy], s=420, facecolors="none", edgecolors="#5cf2ff", linewidths=2.2)
    axes[0].scatter([half - dx], [half - dy], s=420, facecolors="none", edgecolors="#5cf2ff", linewidths=2.2)
    axes[0].set_title("它的频谱（中心 ±256 周期/幅）\n青圈 = 自动找到的条纹峰 (dy=±128, dx=0)", fontsize=11, fontweight="bold")
    # 峰值附近局部放大 ±24
    z1 = (slice(py - 24, py + 24), slice(px - 24, px + 24))
    La = L[z1]
    llo, lhi = float(La.min()), float(La.max())
    axes[1].imshow(La, cmap="magma", vmin=llo, vmax=lhi)
    axes[1].set_title(f"靶点附近放大（±24 周期）· 陷波前\n中心一根针：|F|={mag[py,px]:,.0f}（log {L[py,px]:.2f}）", fontsize=11, fontweight="bold")
    Lb = np.log1p(np.abs((F * H)[z1]))
    axes[2].imshow(Lb, cmap="magma", vmin=llo, vmax=lhi)
    axes[2].set_title(f"同一块 · 陷波后（挖半径 {r_use} 的圆）\n针被挖掉，周围一个频点没动", fontsize=11, fontweight="bold")
    axes[3].imshow(H[z1], cmap="gray", vmin=0, vmax=1)
    axes[3].set_title(f"陷波遮罩（放大到同一块）\n黑圆 = 置 0，白 = 保留", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 4 · ② 靶点：自动找峰 + 陷波 —— 只在一个半径几像素的小圆里动手，其余频谱原封不动",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.02, wspace=0.05)
    p = OUT / "04_notch_destripe_r2.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    # ---- r3 结果 + 与空域滤波对比（局部放大） ----
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.6))
    axes[0].imshow(destriped, cmap="gray", vmin=0, vmax=FULL)
    axes[0].set_title(f"频域陷波 r={r_use} · 全图\nPSNR {psnr16(destriped, clean):.2f} dB", fontsize=11, fontweight="bold")
    axes[1].imshow(destriped[zs], cmap="gray", vmin=0, vmax=FULL)
    axes[1].set_title(f"陷波后 · 局部 256×256\n条纹没了，肺纹理 / 肋骨还在", fontsize=11, fontweight="bold")
    axes[2].imshow(mean3[zs], cmap="gray", vmin=0, vmax=FULL)
    axes[2].set_title(f"空域均值 3×3 · 同一块\nPSNR {psnr16(mean3, clean):.2f} dB · 纹理被糊", fontsize=11, fontweight="bold")
    axes[3].imshow(clean[zs], cmap="gray", vmin=0, vmax=FULL)
    axes[3].set_title("干净参照 · 同一块\n（对比用）", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 4 · ③ 结果：陷波去条纹后，条纹消失而肺纹理保住 —— 空域滤波做不到「只去条纹不糊别的」",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.02, wspace=0.05)
    p = OUT / "04_notch_destripe_r3.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    # ---- r4 半径扫描曲线 + 柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
    rs = [r for r, _, _, _ in sweep]
    ps = [p for _, p, _, _ in sweep]
    axes[0].plot(rs, ps, "o-", color="#2a6fdb", lw=2.0, ms=6)
    axes[0].axhline(base["空域均值 3×3"], color="#d95f02", ls="--", lw=1.5)
    axes[0].text(rs[-1], base["空域均值 3×3"] + 0.5, f"空域均值 3×3 = {base['空域均值 3×3']:.1f} dB", ha="right", color="#d95f02", fontsize=10.5)
    axes[0].axhline(base["空域高斯 3×3"], color="#7570b3", ls=":", lw=1.6)
    axes[0].text(rs[-1], base["空域高斯 3×3"] - 1.4, f"空域高斯 3×3 = {base['空域高斯 3×3']:.1f} dB", ha="right", color="#7570b3", fontsize=10.5)
    axes[0].annotate(f"r={best_r} 就够：{best_psnr:.1f} dB\n（只挖峰值 + 紧邻 4 点）", xy=(best_r, best_psnr),
                     xytext=(best_r + 2.2, best_psnr - 16), fontsize=10.5, fontweight="bold", color="#2a6fdb",
                     arrowprops=dict(arrowstyle="->", color="#2a6fdb"))
    axes[0].annotate(f"本次取 r={r_use}：{psnr16(destriped, clean):.1f} dB\n（多留一圈余量）", xy=(r_use, psnr16(destriped, clean)),
                     xytext=(r_use + 3.2, psnr16(destriped, clean) - 4.5), fontsize=10.5, color="#1b9e77",
                     arrowprops=dict(arrowstyle="->", color="#1b9e77"))
    axes[0].set_ylim(min(ps), max(ps) + 3)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(rs)
    axes[0].set_xticklabels([str(r) for r in rs], fontsize=9)
    axes[0].set_xlabel("陷波圆半径 r（频点，1 频点 = 1 周期/幅）")
    axes[0].set_ylabel("PSNR（相对干净原图，dB）")
    axes[0].set_title("陷波半径 r 扫描：太小挖不干净，太大把胸片细节也挖掉", fontsize=12, fontweight="bold")
    axes[0].grid(alpha=0.3)

    names = list(base.keys())
    vals = [base[k] for k in names]
    colors = ["#999999", "#2a6fdb", "#d95f02", "#7570b3", "#1b9e77"]
    bars = axes[1].bar(range(len(names)), vals, color=colors)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(["不处理", f"频域陷波\nr={r_use}", "空域均值\n3×3", "空域高斯\n3×3", "空域中值\n3×3"], fontsize=10)
    axes[1].set_ylim(0, max(vals) + 5)
    axes[1].set_ylabel("PSNR（相对干净原图，dB）")
    axes[1].set_title("各方法 PSNR 对比（越高越接近干净原图）", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Step 4 · ④ 半径怎么选 & 和空域滤波比一比：频域陷波赢在「只动那两个点」",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.13, wspace=0.18)
    p = OUT / "04_notch_destripe_r4.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    big = stack_rows(rows, OUT / "04_notch_destripe.png")
    print(f"已拼合 {big}")


if __name__ == "__main__":
    main()
