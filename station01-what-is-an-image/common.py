"""公共小工具：路径、字体、读取灰度图。所有脚本都在本目录下运行。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 只出图，不弹窗
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

PHANTOM = DATA / "phantom_dr_16bit.tif"   # 合成 16 位 DR 模体（胸片风格）
REAL_CXR = DATA / "cxr_normal_pa_8bit.tif"  # 真实胸片（CC0，8 位）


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
