"""第 0 步 · 造一张「像 DR 的 16 位胸片」练习图。

真实的 DR 原图是 14~16 位、几千×几千像素的，网上不好随便拿。
这里用纯数学合成一张 1024×1024、14 位有效灰阶（存在 uint16 容器里）的胸片风格模体：
空气 + 胸廓 + 双肺 + 纵隔心影 + 脊柱 + 平滑的背景厚度梯度 + 量子噪声。

为什么需要它：
  - 真胸片（data/cxr_normal_pa_8bit.tif）只有 8 位 → 只能练「空间」相关的东西；
  - 这张 phantom 有 16000 多级灰阶 → 才能练「位深 / 窗宽窗位 / 为什么 16 位不能直接 >>8」。

运行：python 00_make_phantom.py
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from common import DATA, PHANTOM


def ellipse(n, cx, cy, rx, ry, soft=4.0):
    """椭圆软掩膜：中心 1，外部 0，边缘用高斯过渡，避免锯齿。"""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    return gaussian_filter((d < 1.0).astype(np.float32), soft)


def make_phantom(n=1024, seed=42):
    rng = np.random.default_rng(seed)
    c = n / 2.0

    # 1) 空气 + 散射线底噪
    img = np.full((n, n), 1100.0, np.float32)
    # 轻微的整体厚度梯度：一侧厚一侧薄
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    img += 900.0 * (1.0 - xx / n)

    # 2) 胸廓（软组织，约 +9000）
    body = ellipse(n, c, c * 0.97, 0.395 * n, 0.36 * n, soft=7)
    img += 9000.0 * body

    # 3) 双肺（含气，信号低，-7000），带一点肺纹理
    lung_l = ellipse(n, c - 0.165 * n, c * 0.96, 0.125 * n, 0.215 * n, soft=6)
    lung_r = ellipse(n, c + 0.165 * n, c * 0.96, 0.125 * n, 0.215 * n, soft=6)
    lungs = np.clip(lung_l + lung_r, 0, 1)
    texture = gaussian_filter(rng.normal(0, 1, (n, n)).astype(np.float32), 3)
    texture = texture / (texture.std() + 1e-6)
    img -= (6200.0 + 420.0 * texture) * lungs

    # 4) 纵隔 + 心影（软组织更厚，+3500）
    heart = ellipse(n, c + 0.035 * n, c + 0.085 * n, 0.105 * n, 0.135 * n, soft=7)
    img += 1500.0 * heart * (1 - 0.6 * lungs)

    # 5) 脊柱：竖条，中间最亮向两边衰减
    spine = np.exp(-((xx - c) / (0.035 * n)) ** 2)
    img += 7000.0 * spine * body

    # 6) 肋骨：几条很淡的横向弧带（正弦调制），让画面不那么"几何"
    ribs = np.sin((yy - c) / (0.055 * n) * np.pi)
    img += 350.0 * ribs * body * (1 - 0.6 * lungs)

    # 7) 量子噪声：光子数服从泊松，再按比例还原成信号
    gain = 0.25
    noisy = rng.poisson(np.clip(img, 1, None) * gain) / gain
    # 8) 轻微电子噪声
    noisy += rng.normal(0, 35, (n, n)).astype(np.float32)

    # 9) 整体线性缩放到 14 位满量程（避免高光被截断），再量化进 uint16 容器
    noisy = noisy * (16383.0 * 0.998 / noisy.max())
    out = np.clip(noisy, 0, 16383).astype(np.uint16)
    return out


if __name__ == "__main__":
    a = make_phantom()
    Image.fromarray(a).save(PHANTOM)
    print(f"已写入 {PHANTOM}")
    print(f"shape={a.shape} dtype={a.dtype} min={a.min()} max={a.max()}")
