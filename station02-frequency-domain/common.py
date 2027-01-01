"""第二站「频域」公共小工具：路径、字体、读图、FFT 显示工具。

约定：所有脚本都在 station02-frequency-domain/ 目录下运行。
  - data/  放本目录自己的测试图（脚本 00 生成）
  - out/   放每一步的产出图（文件名带步骤号）
  - 第 1 站的图只读引用，不修改
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只出图，不弹窗
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

STATION1_DATA = HERE.parent / "station01-what-is-an-image" / "data"

# 本目录自己的三张测试图（00_make_test_images.py 生成）
SHAPES = DATA / "shapes_8bit.tif"                  # 方块 / 圆 / 斜边 —— 看频谱十字与同心
STRIPES = DATA / "stripes_sine_8bit.tif"           # 纯正弦条纹 —— 频谱上几个亮点
PHANTOM_STRIPED = DATA / "phantom_striped_16bit.tif"  # 16 位胸片模体 + 周期条纹

# 第 1 站的两张图（只读）
PHANTOM_S1 = STATION1_DATA / "phantom_dr_16bit.tif"
REAL_CXR_S1 = STATION1_DATA / "cxr_normal_pa_8bit.tif"


def setup_font():
    """让 matplotlib 能显示中文。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_gray(path):
    """读成 numpy 数组，保持原始 dtype（uint8 还是 uint16 不会变）。"""
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    return a


def to8(a):
    """把任意位深的图线性拉伸到 0..255（只用于显示，不用于计算）。"""
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, np.uint8)
    return np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def fft2_shifted(a):
    """返回 (原始 F, 移位后的 F)。输入整型会先转 float64。"""
    f = np.fft.fft2(a.astype(np.float64))
    return f, np.fft.fftshift(f)


def log_mag(fspec):
    """频谱幅值取 log(1+|F|) —— 不然动态范围太大，图上看不见细节。"""
    return np.log1p(np.abs(fspec))


def stack_rows(paths, out_path):
    """把几张「单排小图」竖着拼成一张大图（保留每排小图本身，Notion 里直接贴单排图）。"""
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)
    h = sum(i.height for i in ims)
    canvas = Image.new("RGB", (w, h), "white")
    y = 0
    for im in ims:
        canvas.paste(im, (0, y))
        y += im.height
    canvas.save(out_path, optimize=True)
    return out_path


def psnr_u8(a, b):
    """两张 0..255 尺度的图之间的 PSNR（dB）。"""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")


def main_center(a, frac=0.5):
    """截取中心 frac 比例的区域（频谱图用来看低频团块）。"""
    h, w = a.shape
    hh, ww = int(h * frac / 2), int(w * frac / 2)
    cy, cx = h // 2, w // 2
    return a[cy - hh:cy + hh, cx - ww:cx + ww]
