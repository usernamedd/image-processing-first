"""第 2 站 · Step 2：读频谱 —— 三张图「原图 + 频谱」对照 + 一张 3D 地形图。

做三件事：
  1. 对三张测试图各做 fft2 → fftshift → log(1+|F|)，原图与频谱并排看；
  2. 用数字把「眼睛看到的图案」对回频率：
       - shapes：方块 / 圆 / 斜边 / 细竖线 → 十字、环、斜线
       - stripes_sine：纯正弦 → 只有 3 个显著频点（DC 与 ±16），振幅能从峰值反算出来
       - phantom_striped：低频山丘（胸片）+ 在 ±128 处冒出的两根针（条纹）；
         与干净 phantom 对比同一位置的幅值，并自动检出条纹峰、反算条纹振幅
  3. 出两张图：
       out/02_spectrum_gallery.png  三行两列：原图 | 频谱
       out/02_spectrum_3d.png       3D 地形图：高度 = log(1+|F|)

运行：python 02_read_spectrum.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from common import (OUT, PHANTOM_S1, PHANTOM_STRIPED, SHAPES, STRIPES,
                    load_gray, setup_font)


def spectrum(a):
    """返回 fftshift 之后的复数频谱 F 与 log(1+|F|)。"""
    f = np.fft.fftshift(np.fft.fft2(a.astype(np.float64)))
    return f, np.log1p(np.abs(f))


def top_peaks(F, k=6, rmin=0):
    """F 已是 fftshift 后的频谱；列出幅值最大的 k 个点 (dy, dx, log幅值)，可排除中心半径 rmin 内。"""
    n = F.shape[0]
    c = n // 2
    M = np.abs(F).copy()
    if rmin > 0:
        yy, xx = np.mgrid[0:n, 0:n]
        M[np.hypot(yy - c, xx - c) < rmin] = 0
    idx = np.argsort(M.ravel())[-k:][::-1]
    return [(int(i // n - c), int(i % n - c), float(np.log1p(M.ravel()[i]))) for i in idx]


def main():
    setup_font()
    shapes = load_gray(SHAPES)
    stripes = load_gray(STRIPES)
    striped = load_gray(PHANTOM_STRIPED)
    clean = load_gray(PHANTOM_S1)

    F_sh, L_sh = spectrum(shapes)
    F_st, L_st = spectrum(stripes)
    F_sp, L_sp = spectrum(striped)
    F_cl, L_cl = spectrum(clean)

    # ============================================================
    #  控制台：把「看到的」变成数字
    # ============================================================
    print("=" * 70)
    print("【1】shapes_8bit.tif —— 几何形状的频谱长什么样")
    n = shapes.shape[0]; c = n // 2
    print(f"  shape={shapes.shape} dtype={shapes.dtype} 均值={shapes.mean():.2f}  DC=sum={F_sh[c, c].real:,.0f}")
    E = np.abs(F_sh) ** 2
    axis = np.zeros_like(E, dtype=bool); axis[c, :] = True; axis[:, c] = True; axis[c, c] = False
    share = E[axis].sum() / (E.sum() - E[c, c])
    print(f"  非直流能量中，落在中央「十字轴」（第 {c} 行 / 第 {c} 列）上的占 {share:.1%}")
    print("  除 DC 外最强的 6 个频点 (dy, dx, log1p|F|):", top_peaks(F_sh, 6, 5))
    print("  → 能量一半以上集中在横竖两条轴上：方块的水平/竖直直边把能量推到轴上 → 十字亮线；")
    print("    斜面三角的斜边 → 从中心斜着射出的亮线；圆形 → 环状散射（图上可见但被十字盖住一部分）。")

    print("\n" + "=" * 70)
    print("【2】stripes_sine_8bit.tif —— 纯正弦条纹的频谱最干净")
    n = stripes.shape[0]; c = n // 2
    M = np.abs(F_st)
    n_sig = int((M > 1e-3 * M.max()).sum())
    share3 = (M[c, c] ** 2 + M[c - 16, c] ** 2 + M[c + 16, c] ** 2) / (M ** 2).sum()
    print(f"  shape={stripes.shape} dtype={stripes.dtype} 均值={stripes.mean():.4f}  DC=sum={M[c, c]:,.0f}")
    print(f"  幅值超过峰值 0.1% 的频点只有 {n_sig} 个；前 3 个频点（DC、±16）占总能量 {share3:.6%}")
    print("  除 DC 外最强的 6 个频点:", [(dy, dx, round(v, 2)) for dy, dx, v in top_peaks(F_st, 6, 1)])
    amp = 2 * M[c - 16, c] / n ** 2
    print(f"  峰值 |F(k=±16)| = {M[c - 16, c]:,.0f}；反算振幅 2|F|/N² = {amp:.2f}（造图时设的是 100）")
    print("  → 一条纯正弦横条纹只占一对对称频点 (±16, 0)；周期 = N/16 = 32 px。")

    print("\n" + "=" * 70)
    print("【3】phantom_striped_16bit.tif —— 在胸片频谱里找出条纹")
    n = striped.shape[0]; c = n // 2
    Msp = np.abs(F_sp)
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(yy - c, xx - c)
    Mask = Msp.copy(); Mask[rad < 100] = 0
    i = int(np.argmax(Mask.ravel())); dy, dx = int(i // n - c), int(i % n - c)
    peak = Msp.ravel()[i]
    amp = 2 * peak / n ** 2
    clean_at = np.abs(F_cl[c + dy, c + dx])
    print(f"  自动检测：把中心半径 100 的低频区挖掉后，最强点出现在 (dy={dy:+d}, dx={dx:+d})，log1p|F|={np.log1p(peak):.2f}")
    print(f"  对称搭档 (dy={-dy:+d}, dx={-dx:+d}) 幅值 = {Msp[c - dy, c - dx]:,.0f}（相等 → 成对）")
    print(f"  反算条纹振幅 2|F|/N² = {amp:.2f}（造图时设的是 240）；周期 = N/|dy| = {n / abs(dy):.0f} px")
    print(f"  同一位置在干净 phantom 里 |F| = {clean_at:,.0f}（log1p={np.log1p(clean_at):.2f}）→ 条纹把它放大了 {peak / clean_at:,.0f} 倍")
    ring = (rad >= 110) & (rad <= 146)
    print(f"  半径 110~146 环带内 log1p|F| 中位数 = {np.median(np.log1p(Msp[ring])):.2f}，登记一个条纹点高出 {np.log1p(peak) - np.median(np.log1p(Msp[ring])):.2f}")
    print("  → 胸片本身是中心那团低频山丘；条纹只是在 ±128 周期/幅处多出的一对针尖亮点。")

    # ============================================================
    #  图 1：三行两列 gallery
    # ============================================================
    fig = plt.figure(figsize=(13.2, 18.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.22], hspace=0.22, wspace=0.08)

    # ---- Row 1 shapes ----
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(shapes, cmap="gray", vmin=0, vmax=255)
    ax.set_title("A1 · shapes_8bit.tif 原图\n512×512  uint8：亮方块 / 中灰圆 / 斜面三角 / 细竖线", fontsize=11, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(L_sh, cmap="magma", vmin=5.0, vmax=12.8)
    ax.set_title("A2 · 它的 log(1+|F|)（全幅 512×512，DC 饱和）\n能量一半以上压在横竖十字轴上 → 方块的水平 / 竖直直边", fontsize=11, fontweight="bold")
    c = 256
    ax.annotate("十字亮线\n（水平 / 竖直直边）", xy=(c + 110, c), xytext=(c + 20, c - 150),
                color="white", fontsize=10, arrowprops=dict(arrowstyle="->", color="white", lw=1.6))
    ax.annotate("斜线（斜面三角的斜边）", xy=(c - 110, c + 110), xytext=(c - 245, c + 165),
                color="cyan", fontsize=10, arrowprops=dict(arrowstyle="->", color="cyan", lw=1.6))
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    # ---- Row 2 stripes ----
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(stripes, cmap="gray", vmin=0, vmax=255)
    ax.set_title("B1 · stripes_sine_8bit.tif 原图\n512×512  uint8：纯正弦横条纹，周期 32 px（16 条）", fontsize=11, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(L_st, cmap="magma", vmin=0.0, vmax=16.4)
    ax.set_title("B2 · 它的 log(1+|F|)（全幅）\n水平方向不变 → 能量全挤在 kx=0 一条竖线上，整幅看只有一根线", fontsize=11, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    # 中心放大 inset
    ins = ax.inset_axes([0.10, 0.08, 0.42, 0.42])
    ins.imshow(L_st[c - 40:c + 41, c - 40:c + 41], cmap="magma", vmin=0.0, vmax=16.4,
               extent=(-40, 40, 40, -40))
    ins.add_patch(Circle((0, -16), 3.2, fill=False, ec="cyan", lw=1.4))
    ins.add_patch(Circle((0, 16), 3.2, fill=False, ec="cyan", lw=1.4))
    ins.annotate("±16", xy=(0, -16), xytext=(10, -29), color="cyan", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="cyan", lw=1.2))
    ins.set_title("中心放大 ±40", fontsize=9, color="black", pad=2)
    ins.tick_params(labelsize=7)
    ax.annotate("放大看这里 →", xy=(c, c), xytext=(c + 120, c + 200), color="white", fontsize=10,
                arrowprops=dict(arrowstyle="->", color="white", lw=1.6))

    # ---- Row 3 striped phantom ----
    ax = fig.add_subplot(gs[2, 0])
    lo, hi = np.percentile(striped, [0.5, 99.5])
    ax.imshow(striped, cmap="gray", vmin=lo, vmax=hi)
    ax.set_title("C1 · phantom_striped_16bit.tif 原图\n1024×1024  uint16：胸片模体 + 周期 8 px 横纹（±240 灰阶）", fontsize=11, fontweight="bold")
    ax.axis("off")

    ax = fig.add_subplot(gs[2, 1])
    crop = L_sp[c - 256:c + 256, c - 256:c + 256]
    im = ax.imshow(crop, cmap="magma", vmin=10.5, vmax=18.8, extent=(-256, 256, 256, -256))
    ax.set_title("C2 · 它的 log(1+|F|)（中心 512×512，即 ±256 周期/幅）\n胸片 = 中心那团低频山丘；±128 处多出的一对亮点 = 条纹", fontsize=11, fontweight="bold")
    for dy_ in (-128, 128):
        ax.add_patch(Circle((0, dy_), 12, fill=False, ec="cyan", lw=1.7))
    ax.annotate("条纹亮点：ky = ±128 周期/幅\n→ 周期 = 1024/128 = 8 px", xy=(0, -128), xytext=(45, -210),
                color="cyan", fontsize=10, arrowprops=dict(arrowstyle="->", color="cyan", lw=1.6))
    ax.set_xlabel("kx（周期 / 幅）", fontsize=10); ax.set_ylabel("ky（周期 / 幅）", fontsize=10)
    ax.grid(alpha=0.15, color="white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle("Step 2 · 读频谱：三张图的「原图 与 频谱」对照", fontsize=16, fontweight="bold", y=0.985)
    out1 = OUT / "02_spectrum_gallery.png"
    fig.savefig(out1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n已保存 {out1}")

    # ============================================================
    #  图 2：3D 地形图（高度 = log(1+|F|)）
    # ============================================================
    fig = plt.figure(figsize=(16.5, 7.6))

    # 左：纯正弦条纹 ±24（只看三根主峰，避开 ±32 的弱谐波）
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    half = 24; c = 256
    sub = L_st[c - half:c + half + 1, c - half:c + half + 1]
    f = np.arange(-half, half + 1); X, Y = np.meshgrid(f, f)
    ax.plot_surface(X, Y, sub, cmap="magma", rcount=49, ccount=49, linewidth=0, antialiased=False)
    ax.set_title("A · stripes_sine（中心 ±24 周期/幅）\n三根主峰：中间直流 + 上下 ±16 各一根\n（脊上的小刺是 uint8 取整带来的微弱谐波）",
                 fontsize=11, fontweight="bold", pad=12)
    ax.text2D(0.02, 0.90, "高度 = log(1+|F|)", transform=ax.transAxes, fontsize=10, color="0.3")
    ax.set_xlabel("kx（周期/幅）"); ax.set_ylabel("ky（周期/幅）"); ax.set_zlabel("log(1+|F|)")
    ax.view_init(elev=32, azim=-58)

    # 右：带条纹的胸片 ±160
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    half = 160; c = 512
    sub = L_sp[c - half:c + half + 1, c - half:c + half + 1]
    f = np.arange(-half, half + 1); X, Y = np.meshgrid(f, f)
    ax.plot_surface(X, Y, sub, cmap="magma", rcount=150, ccount=150, linewidth=0, antialiased=False)
    # 两根针很细，容易在表面里看不清：在峰顶各立一条青色标记线
    # 注意：数组下标是 [ky, kx]；峰在 (kx=0, ky=±128) → 下标 [c∓128, c]
    ph = float(L_sp[c - 128, c])          # 实际取的是 18.65
    for ky_ in (-128, 128):
        ax.plot([0, 0], [ky_, ky_], [12.5, ph + 0.5], color="cyan", lw=1.6, zorder=20)
        ax.scatter([0], [ky_], [ph + 0.7], s=70, c="cyan", marker="v", depthshade=False, zorder=21)
        ax.text(0, ky_, ph + 1.1, f"  ky={ky_:+d}", color="cyan", fontsize=9, zorder=22)
    ax.set_title("B · phantom_striped（中心 ±160 周期/幅）\n中央隆起 = 胸片本身的低频；青色标记 = ky ±128 的两根针（周期 8 px 的条纹）",
                 fontsize=11, fontweight="bold", pad=12)
    ax.text2D(0.02, 0.90, "高度 = log(1+|F|)", transform=ax.transAxes, fontsize=10, color="0.3")
    ax.set_xlabel("kx（周期/幅）"); ax.set_ylabel("ky（周期/幅）"); ax.set_zlabel("log(1+|F|)")
    ax.view_init(elev=24, azim=0)

    fig.suptitle("Step 2 · 频谱 3D 地形图：峰越高 = 这个频率的成分越强", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out2 = OUT / "02_spectrum_3d.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    print(f"已保存 {out2}")


if __name__ == "__main__":
    main()
