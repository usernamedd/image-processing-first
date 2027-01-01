"""一条命令跑完第 2 站除自测以外的全部脚本：python run_all.py

按顺序执行 00→05，各自打印结果并存图到 out/；最后提示自测怎么跑。
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    ("Step 0 · 备料：三张测试图", "00_make_test_images.py"),
    ("Step 1 · 第一次 FFT：把图翻到频域", "01_fft_basics.py"),
    ("Step 2 · 读频谱：三张图 + 3D 地形图", "02_read_spectrum.py"),
    ("Step 2+ · 直观补课：条纹图 + 只留部分系数重建", "02b_freq_intuition.py"),
    ("Step 3 · 频域三把刀：低通 / 高通 / 陷波 / 频域乘=空域卷积", "03_freq_filters.py"),
    ("Step 4 · 实战：陷波去条纹", "04_notch_destripe.py"),
    ("Step 5 · 坑：振铃 / 相位 / 对称性", "05_ringing_phase.py"),
]


def main():
    ok = True
    t_all = time.perf_counter()
    for title, script in SCRIPTS:
        print("\n" + "=" * 72)
        print(f"▶ {title}   （python {script}）")
        print("=" * 72)
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(HERE / script)], cwd=str(HERE))
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            print(f"✗ {script} 失败（退出码 {r.returncode}）")
            ok = False
            break
        print(f"✓ {script} 完成，用时 {dt:.1f} s")
    print("\n" + "=" * 72)
    if ok:
        print(f"全部脚本跑完，总用时 {time.perf_counter() - t_all:.1f} s。图都在 out/ 目录。")
        print("下一步：python 06_selfcheck.py   （交互式自测 10 题，≥ 8 分过关）")
    else:
        print("有脚本失败，请看上面的报错。")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
