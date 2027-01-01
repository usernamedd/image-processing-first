"""把一张多格拼图按「行 / 单个小图」裁开，供 Notion 记录里图文混排用。

一张大图里塞了 4 格、8 格，读者要在文字和整张图之间来回跳。
裁开之后每一块可以紧挨着它自己的那段说明放。

用法（在 image-processing-first/ 下）：
    python tools/split_figures.py

裁剪框是按每张图的留白实测出来的（行与行之间、图与图之间没有墨的地方），
改了画图脚本（标题长短、字号）之后要重新量一遍再改这里。
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
S1 = ROOT / "station01-what-is-an-image" / "out"
S2 = ROOT / "station02-frequency-domain" / "out"

# 源图 -> [(输出文件名, (x0, y0, x1, y1)), ...]
CROPS = {
    S1 / "01_inspect.png": [
        ("01_inspect_r1.png", (0, 0, 1591, 680)),      # 上排：16 位模体 + 直方图
        ("01_inspect_r2.png", (0, 680, 1591, 1345)),   # 下排：真实胸片 + 直方图
    ],
    S1 / "02_window_level.png": [
        ("02_window_level_r1.png", (0, 0, 2029, 588)),    # 第一行：固定 WL 扫 WW
        ("02_window_level_r2.png", (0, 588, 2029, 1131)), # 第二行：固定 WW 扫 WL
    ],
    S1 / "02_bitdepth.png": [
        ("02_bitdepth_r1.png", (0, 0, 1907, 597)),     # 上排：整图对比 + 直方图
        ("02_bitdepth_r2.png", (0, 597, 1907, 970)),   # 下排：局部 / 剖面 / 局部直方图
    ],
    S1 / "03_filters.png": [
        ("03_filters_r1.png", (0, 0, 2048, 623)),      # 第一行：干净图输入
        ("03_filters_r2.png", (0, 623, 2048, 1084)),   # 第二行：椒盐噪声输入
    ],
    S1 / "04_border.png": [
        ("04_border_r1.png", (0, 0, 2029, 574)),       # A：常数图 31x31
        ("04_border_r2.png", (0, 574, 2029, 1059)),    # B：胸片右上角 9x9
    ],
    S2 / "00_test_images.png": [
        ("00_shapes.png", (0, 0, 652, 728)),
        ("00_stripes.png", (652, 0, 1296, 728)),
        ("00_phantom_striped.png", (1296, 0, 1950, 728)),
    ],
    S2 / "01_fft_basics.png": [
        ("01_fft_r1.png", (0, 0, 1890, 937)),          # A 原图 | B 未移位谱
        ("01_fft_r2.png", (0, 937, 1890, 1750)),       # C fftshift 后 | D 相位
    ],
    S2 / "02_spectrum_gallery.png": [
        ("02_gallery_A.png", (0, 0, 1489, 906)),       # A shapes
        ("02_gallery_B.png", (0, 906, 1489, 1610)),    # B stripes
        ("02_gallery_C.png", (0, 1610, 1489, 2357)),   # C phantom_striped
    ],
    S2 / "02_spectrum_3d.png": [
        ("02_3d_A.png", (0, 0, 1188, 1064)),           # 左：stripes ±24
        ("02_3d_B.png", (1188, 0, 2310, 1064)),        # 右：striped ±160
    ],
    S2 / "02b_band_reconstruct.png": [
        ("02b_band_r1.png", (0, 0, 2016, 877)),        # 上排：原图 / DC / R<=8
        ("02b_band_r2.png", (0, 877, 2016, 1652)),     # 下排：R<=32 / R<=128 / 只剩高频
    ],
    S2 / "02b_freq_basis.png": [
        ("02b_basis_r1.png", (0, 0, 1904, 666)),       # 第 1 行：竖条纹 64/32/16/8
        ("02b_basis_r2.png", (0, 666, 1904, 1270)),    # 第 2 行：横 / 斜条纹
        ("02b_basis_r3.png", (0, 1270, 1904, 1850)),   # 第 3 行：三张叠加
        ("02b_basis_r4.png", (0, 1850, 1904, 2520)),   # 第 4 行：标在频谱坐标系上
    ],
}


def main():
    n = 0
    for src, pieces in CROPS.items():
        im = Image.open(src)
        for name, box in pieces:
            x0, y0, x1, y1 = box
            if x1 > im.width or y1 > im.height:
                raise ValueError(f"{src.name}: crop {box} out of {im.size}")
            out = src.parent / name
            im.crop(box).save(out, optimize=True)
            print(f"{src.name:28s} -> {name:26s} {x1 - x0}x{y1 - y0}  {out.stat().st_size // 1024} KB")
            n += 1
    print(f"共 {n} 块")


if __name__ == "__main__":
    main()
