"""第 2 站 · Step 0：造三张「看频谱专用」的测试图。

为什么需要它们：
  - shapes_8bit.tif         方块 / 圆 / 斜边 —— 几何形状的频谱最容易认：直边出十字、圆出同心环
  - stripes_sine_8bit.tif   纯正弦条纹     —— 频谱上只有几个亮点，最容易看出「亮点 = 一个频率成分」
  - phantom_striped_16bit.tif  第 1 站的 16 位胸片模体叠一层均匀周期条纹
                            —— 模拟滤线栅残留 / 固定图案噪声，后面 Step 4 拿它练「陷波去条纹」
  - 另外把第 1 站的两张图（16 位模体、真实 8 位胸片）只读复用，不复制、不改动

运行：python 00_make_test_images.py
"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import (OUT, PHANTOM_S1, PHANTOM_STRIPED, SHAPES, STRIPES,
                    load_gray, setup_font)

N = 512


def make_shapes(n=N):
    """深灰底 + 白方块 + 中灰圆 + 斜边三角。三样东西分别对应频谱里的十字、同心环、斜十字。"""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    img = np.full((n, n), 28.0, np.float32)

    # 1) 亮正方形（左上）：水平/竖直的直边 → 频谱出十字星
    sq = (xx >= 70) & (xx < 190) & (yy >= 70) & (yy < 190)
    img[sq] = 235.0

    # 2) 中灰实心圆（右上）：圆形 → 频谱出同心环 / X 形
    circle = (xx - 360) ** 2 + (yy - 130) ** 2 <= 62 ** 2
    img[circle] = 150.0

    # 3) 斜面三角（下方）：斜边用抗锯齿过渡，避免硬台阶
    edge = np.clip((yy - (n - 120)) - 0.9 * (xx - 150), -1, 1)   # 一条斜线的模糊过渡
    tri = (yy > 300) & (xx > 110) & (xx < 430) & (yy < 430) & (edge > 0)
    img[tri] = 205.0

    # 4) 一条细竖线（右侧，宽 3 px）：看高频成分都被推到哪里去了
    img[:, 448:451] = 255.0

    return np.clip(img, 0, 255).astype(np.uint8)


def make_sine_stripes(n=N, cycles=16):
    """纯正弦横条纹：只有一个频率成分（水平方向完全不变 → 频谱只在竖轴上冒两个点）。"""
    yy = np.arange(n, dtype=np.float32)[:, None]
    s = 128.0 + 100.0 * np.sin(2 * np.pi * cycles * yy / n)
    return np.clip(np.repeat(s, n, axis=1), 0, 255).astype(np.uint8)


def make_phantom_striped():
    """第 1 站 16 位胸片模体 + 周期条纹（模拟栅格残留）。

    条纹：周期 8 px 的正弦，振幅 ±240（约 1.5% 满量程）——肉眼能看见，但不盖住肺野。
    后面 Step 4 会把它当成「要清掉的东西」：频谱上它只是偏离中心的一对亮点。
    """
    ph = load_gray(PHANTOM_S1).astype(np.float32)
    n = ph.shape[0]
    yy = np.arange(n, dtype=np.float32)[:, None]
    stripes = 240.0 * np.cos(2 * np.pi * (n // 8) * yy / n)   # 周期 8 px → 频率 128 周期/幅
    out = np.clip(ph + stripes, 0, 16383).astype(np.uint16)
    return out


if __name__ == "__main__":
    s = make_shapes()
    Image.fromarray(s).save(SHAPES)
    print(f"[1/3] {SHAPES.name}: shape={s.shape} dtype={s.dtype} range=[{s.min()}, {s.max()}]")

    t = make_sine_stripes()
    Image.fromarray(t).save(STRIPES)
    print(f"[2/3] {STRIPES.name}: shape={t.shape} dtype={t.dtype} range=[{t.min()}, {t.max()}]  "
          f"条纹周期 = 32 px，共 16 个周期")

    p = make_phantom_striped()
    Image.fromarray(p).save(PHANTOM_STRIPED)
    print(f"[3/3] {PHANTOM_STRIPED.name}: shape={p.shape} dtype={p.dtype} range=[{p.min()}, {p.max()}]  "
          f"条纹周期 = 8 px，振幅 ±240")

    # 拼一张预览图 out/00_test_images.png：三张新图各一块
    setup_font()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, arr, title in zip(
        axes,
        [s, t, p],
        ["shapes_8bit.tif  512×512  uint8\n方块 / 圆 / 斜面三角 / 细竖线",
         "stripes_sine_8bit.tif  512×512  uint8\n纯正弦横条纹：周期 32 px，共 16 条",
         "phantom_striped_16bit.tif  1024×1024  uint16\n胸片模体 + 周期 8 px 的横向条纹（±240 灰阶）"],
    ):
        if arr.dtype == np.uint16:
            lo, hi = np.percentile(arr, [0.5, 99.5])
            ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi)
        else:
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("Step 0 · 备料：三张「看频谱专用」测试图", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    prev = OUT / "00_test_images.png"
    fig.savefig(prev, dpi=130)
    plt.close(fig)
    print(f"预览图已保存 {prev}")

    # 只用只读方式确认第 1 站两张图仍在
    for path in (PHANTOM_S1,):
        a = load_gray(path)
        print(f"[复用·只读] {path.name}: shape={a.shape} dtype={a.dtype}")
    print("提示：第 1 站真实胸片 cxr_normal_pa_8bit.tif 也按需只读引用（Step 3/5 用）")
