"""第 2 站 · Step 5：坑 —— 振铃、相位、对称性

三件事（每排一张图 out/05_ringing_phase_r1..r3.png，并拼成 out/05_ringing_phase.png）：
  r1  振铃：理想低通（圆内 1 圆外 0，硬切）在台阶边缘旁压出一圈圈波纹；同尺寸高斯低通（软降）没有
  r2  相位 vs 幅值：把两张图的相位互换（幅值各留各的）→ 重建出来的「结构」跟相位走，幅值只管强弱
  r3  对称性：实图像的频谱关于中心 180° 成对；只挖一个点、不挖它对称的搭档 → 逆变换变成复数，
      实部多出条纹、虚部不再为 0。必须成对地挖。

运行：python 05_ringing_phase.py
"""
import matplotlib.pyplot as plt
import numpy as np

from common import (OUT, PHANTOM_S1, PHANTOM_STRIPED, SHAPES, load_gray,
                    setup_font, stack_rows)


def gauss_mask(rad, d0):
    return np.exp(-(rad ** 2) / (2.0 * d0 ** 2))


def recon(f_shift, h):
    return np.fft.ifft2(np.fft.ifftshift(f_shift * h)).real


def main():
    setup_font()
    rows = []
    print("=" * 72)
    print("Step 5 · 坑：振铃 / 相位 / 对称性")

    # ============================================================
    #  r1 · 振铃：合成「亮圆盘 + 台阶边」512×512，干净无噪声
    # ============================================================
    n = 512
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(yy - c, xx - c)
    lo, hi = 0.25, 0.85
    disc = np.where(rad <= 120, hi, lo)  # 一个锐利台阶边
    Fd = np.fft.fftshift(np.fft.fft2(disc))
    R = 12
    id_res = recon(Fd, (rad <= R).astype(np.float64))
    ga_res = recon(Fd, gauss_mask(rad, R))
    step = hi - lo
    over_id = (id_res.max() - hi) / step * 100
    under_id = (lo - id_res.min()) / step * 100
    over_ga = (ga_res.max() - hi) / step * 100
    under_ga = (lo - ga_res.min()) / step * 100
    print(f"  [r1 振铃] 合成圆盘：亮 {hi} / 暗 {lo}，台阶高度 {step:.2f}（= 1.0 满量程的 60%）")
    print(f"  [r1 振铃] 理想低通 R={R}：过冲 +{over_id:.1f}%、下冲 -{under_id:.1f}%（相对台阶高度）；"
          f"结果范围 [{id_res.min():.4f}, {id_res.max():.4f}]")
    print(f"  [r1 振铃] 高斯低通 D0={R}：过冲 +{over_ga:.2f}%、下冲 -{under_ga:.2f}%；"
          f"结果范围 [{ga_res.min():.4f}, {ga_res.max():.4f}]")

    fig = plt.figure(figsize=(15.6, 4.9))
    gs = fig.add_gridspec(1, 4, wspace=0.12, left=0.01, right=0.99, top=0.79, bottom=0.08)
    ax0 = fig.add_subplot(gs[0, 0]); ax1 = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 3])
    for ax, im, t in [
        (ax0, disc, "原图（合成）：亮圆盘 + 锐利台阶边\n亮 0.85 / 暗 0.25 · 无噪声"),
        (ax1, id_res, f"理想低通 R={R}（硬切）\n边缘旁一圈圈波纹 = 振铃 · 过冲 +{over_id:.1f}%"),
        (ax2, ga_res, f"高斯低通 D0={R}（软降）\n边缘平滑过渡、没有波纹 · 过冲 +{over_ga:.1f}%"),
    ]:
        ax.imshow(im, cmap="gray", vmin=0.1, vmax=1.0)
        ax.set_title(t, fontsize=10.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    xs = np.arange(60, 452)
    ax3.plot(xs, disc[c, 60:452], color="0.55", lw=2.2, label="原图（台阶）")
    ax3.plot(xs, id_res[c, 60:452], color="#d62728", lw=1.6, label=f"理想低通 R={R}")
    ax3.plot(xs, ga_res[c, 60:452], color="#2a6fdb", lw=1.8, label=f"高斯低通 D0={R}")
    ax3.axhline(hi, color="0.8", ls=":", lw=1.0); ax3.axhline(lo, color="0.8", ls=":", lw=1.0)
    ax3.set_title("过圆心的一行像素（剖面线）\n红线上冲下冲 = 振铃；蓝线只变圆滑", fontsize=10.5, fontweight="bold")
    ax3.set_xlabel("x（像素）"); ax3.set_ylabel("亮度")
    ax3.legend(fontsize=8.5, loc="upper right", framealpha=0.9)
    ax3.grid(alpha=0.25)
    ax3.tick_params(labelsize=8.5)
    fig.suptitle("Step 5 · ① 振铃：理想低通在频谱上「一刀切」→ 空域里就变成台阶旁一圈圈波纹；软降（高斯）不会",
                 fontsize=14.5, fontweight="bold", y=0.985)
    p = OUT / "05_ringing_phase_r1.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    # ============================================================
    #  r2 · 相位 vs 幅值：互换两张图的相位
    # ============================================================
    ph = load_gray(PHANTOM_S1).astype(np.float64)
    m = 512
    p0 = (ph.shape[0] - m) // 2
    A = ph[p0:p0 + m, p0:p0 + m]                      # 胸片模体（结构：椭圆 / 肺 / 脊柱）
    B = load_gray(SHAPES).astype(np.float64)           # 几何形状（方块 / 圆 / 三角 / 竖线）
    FA = np.fft.fftshift(np.fft.fft2(A))
    FB = np.fft.fftshift(np.fft.fft2(B))
    magA, phA = np.abs(FA), np.angle(FA)
    magB, phB = np.abs(FB), np.angle(FB)

    def from_mag_phase(mag, phs):
        return np.fft.ifft2(np.fft.ifftshift(mag * np.exp(1j * phs))).real

    AB = from_mag_phase(magA, phB)   # A 的幅值 + B 的相位
    BA = from_mag_phase(magB, phA)   # B 的幅值 + A 的相位

    def corr(x, y):
        x = x.ravel() - x.mean(); y = y.ravel() - y.mean()
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))

    print(f"  [r2 相位] 图 A = phantom 中心 512×512 裁剪（胸片模体）；图 B = shapes_8bit（方块 / 圆 / 三角 / 竖线）")
    print(f"  [r2 相位] 「A 幅值 + B 相位」与 B 的相关系数 {corr(AB, B):+.3f}，与 A 的 {corr(AB, A):+.3f}")
    print(f"  [r2 相位] 「B 幅值 + A 相位」与 A 的相关系数 {corr(BA, A):+.3f}，与 B 的 {corr(BA, B):+.3f}")
    print(f"  [r2 相位] 说明：结果长得像谁，由「相位」决定；幅值只决定明暗强弱对比")

    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.9))
    panels = [
        (A, "图 A：胸片模体（输入 1）\n结构 = 椭圆胸廓 / 双肺 / 脊柱"),
        (B, "图 B：几何形状（输入 2）\n结构 = 方块 / 圆 / 三角 / 竖线"),
        (AB, f"A 的幅值 + B 的相位\n→ 长成 B 的样子（与 B 相关 {corr(AB, B):+.2f}）"),
        (BA, f"B 的幅值 + A 的相位\n→ 长成 A 的样子（与 A 相关 {corr(BA, A):+.2f}）"),
    ]
    for ax, (im, t) in zip(axes, panels):
        vlo, vhi = np.percentile(im, [1, 99])
        ax.imshow(im, cmap="gray", vmin=vlo, vmax=vhi)
        ax.set_title(t, fontsize=10.5, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 5 · ② 相位管「结构长在哪」，幅值管「成分有多强」：把相位换掉，图就变成对方的形状",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    p = OUT / "05_ringing_phase_r2.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    # ============================================================
    #  r3 · 对称性：只挖一个点 vs 成对挖
    # ============================================================
    clean = load_gray(PHANTOM_S1).astype(np.float64)
    striped = load_gray(PHANTOM_STRIPED).astype(np.float64)
    N = clean.shape[0]
    cc = N // 2
    F = np.fft.fftshift(np.fft.fft2(striped))
    yy2, xx2 = np.mgrid[0:N, 0:N]
    rad2 = np.hypot(yy2 - cc, xx2 - cc)
    work = np.abs(F).copy()
    work[rad2 <= 100] = 0
    py, px = np.unravel_index(np.argmax(work), work.shape)
    dy, dx = py - cc, px - cc
    r = 2

    def disk(cy_, cx_):
        return np.hypot(yy2 - cy_, xx2 - cx_) <= r

    H_pair = np.ones((N, N)); H_pair[disk(cc + dy, cc + dx)] = 0; H_pair[disk(cc - dy, cc - dx)] = 0
    H_one = np.ones((N, N)); H_one[disk(cc + dy, cc + dx)] = 0   # 只挖一个点

    def psnr16(a, b):
        mse = float(np.mean((a - b) ** 2))
        return 10 * np.log10(16383.0 ** 2 / mse) if mse > 0 else float("inf")

    pair_res = recon(F, H_pair)
    one_c = np.fft.ifft2(np.fft.ifftshift(F * H_one))
    one_re, one_im = one_c.real, one_c.imag
    print(f"  [r3 对称] 靶点 (dy={dy:+d}, dx={dx:+d})，挖半径 {r} 的圆")
    print(f"  [r3 对称] 成对挖：结果纯实数，虚部最大 {np.abs(np.fft.ifft2(np.fft.ifftshift(F * H_pair)).imag).max():.2e}，"
          f"PSNR（对干净原图）= {psnr16(pair_res, clean):.2f} dB")
    print(f"  [r3 对称] 只挖一个点：逆变换是复数 —— 实部 PSNR = {psnr16(one_re, clean):.2f} dB（残留半条条纹），"
          f"虚部最大 |imag| = {np.abs(one_im).max():.1f}（本来应该恒为 0）")
    print(f"  [r3 对称] 只挖一个点时频谱的「共轭对称」被破坏：F'[k] ≠ conj(F'[-k])，所以逆变换不再是实图像")

    zs = (slice(300, 556), slice(300, 556))
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 4.9))
    axes[0].imshow(pair_res[zs], cmap="gray", vmin=0, vmax=16383)
    axes[0].set_title(f"成对挖（正确）· 局部放大\n条纹干净消失 · PSNR {psnr16(pair_res, clean):.1f} dB", fontsize=10.5, fontweight="bold")
    axes[1].imshow(one_re[zs], cmap="gray", vmin=0, vmax=16383)
    axes[1].set_title(f"只挖一个点 → 取实部 · 同一块\n残留半条条纹 · PSNR {psnr16(one_re, clean):.1f} dB", fontsize=10.5, fontweight="bold")
    axes[2].imshow(np.abs(one_im)[zs], cmap="magma")
    axes[2].set_title(f"只挖一个点 → 虚部幅值 · 同一块\n本该是 0，却有 ±{np.abs(one_im).max():.0f} 的「假条纹」", fontsize=10.5, fontweight="bold")
    # 频谱局部：一边被挖、一边还在
    z1 = (slice(py - 24, py + 24), slice(px - 24, px + 24))
    z2 = (slice(cc - dy - 24, cc - dy + 24), slice(cc - dx - 24, cc - dx + 24))
    La = np.log1p(np.abs(F[z1]))
    Lb = np.log1p(np.abs((F * H_one)[z1]))
    Lc = np.log1p(np.abs((F * H_one)[z2]))
    lo_ = float(min(La.min(), Lb.min(), Lc.min())); hi_ = float(La.max())
    # 第 4 格：上下拼「上边被挖的点 / 下边没挖的搭档」
    combo = np.vstack([np.rot90(Lb, 0), np.full((4, 48), hi_), np.rot90(Lc, 0)])
    axes[3].imshow(combo, cmap="magma", vmin=lo_, vmax=hi_)
    axes[3].set_title("只挖一个点后的频谱（局部）\n上：被挖的峰变黑洞 · 下：对称搭档还在", fontsize=10.5, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Step 5 · ③ 对称性：实图像的频谱一定关于中心 180° 成对 —— 动频谱必须成对地动，否则逆变换变复数",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.05)
    p = OUT / "05_ringing_phase_r3.png"; fig.savefig(p, dpi=140); plt.close(fig); rows.append(p)
    print(f"已保存 {p}")

    big = stack_rows(rows, OUT / "05_ringing_phase.png")
    print(f"已拼合 {big}")


if __name__ == "__main__":
    main()
