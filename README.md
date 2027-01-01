# image-processing-first

图像处理入门 · 六站学习路线的实验仓库。每一站一个目录：能跑的代码 + 数据 + 产出图 + 结论。
详细的计划与每一步的实跑记录在 Notion《六站学习路线》页对应站的折叠块里，这里只放代码和结果。

## 六站

| 站 | 主题 | 状态 | 目录 |
|---|---|---|---|
| 1 | 图像是什么（像素 · 位深 · 直方图 · 卷积 · 边界） | ✅ 实验完成 | `station01-what-is-an-image/` |
| 2 | 频域（FFT、频谱、低通 / 高通 / 陷波） | 未开始 | — |
| 3 | 多尺度（高斯 / 拉普拉斯金字塔、小波） | 未开始 | — |
| 4 | 后处理全家桶（DR 增强、MUSICA、参数） | 未开始 | — |
| 5 | 尺子（MTF / NNPS / DQE / EI·DI） | 未开始 | — |
| 6 | 回到自己的黑盒（DRENHANCE.js WASM） | 未开始 | — |

## 环境

Python 3.13 + 依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

## 运行第 1 站

```bash
cd station01-what-is-an-image
python run_all.py        # 一键跑完 00~04，产出图在 out/
python 05_selfcheck.py   # 交互式自测 10 题，≥ 8 分过关
```

第 1 站的过关自述与关键数字速查：`station01-what-is-an-image/SUMMARY.md`

## 数据来源

- `station01-what-is-an-image/data/cxr_normal_pa_8bit.tif`
  真实正常人后前位（PA）胸片，1929×2207，8 位灰度。源自 Wikimedia Commons「Normal posteroanterior (PA) chest radiograph (X-ray)」，
  作者 Mikael Häggström，**CC0 公共领域**；仅做 JPG→灰度 TIF 转换，未做任何处理。
- `station01-what-is-an-image/data/phantom_dr_16bit.tif`
  由 `00_make_phantom.py` 合成的 1024×1024 胸片风格模体，uint16，取值 0..16383（14 位有效灰阶），含胸廓 / 双肺 / 心影 / 脊柱 / 肋骨 / 厚度梯度 / 量子噪声。可随时重新生成，完全可复现（seed=42）。
