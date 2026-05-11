#!/usr/bin/env python3
"""快速 FFT 频谱分析测试"""

import sys
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from ai_image_detector import (
    analyze_frequency_decay,
    detect_periodic_artifacts,
    analyze_high_freq_noise,
)


def detailed_fft_analysis(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"无法读取: {image_path}"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # FFT
    f = np.fft.fft2(gray.astype(np.float64))
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    log_mag = np.log1p(magnitude)

    decay = analyze_frequency_decay(gray)
    artifacts = detect_periodic_artifacts(gray)
    noise = analyze_high_freq_noise(gray)

    return {
        "path": image_path,
        "size": f"{w}x{h}",
        "alpha": decay["alpha"],
        "residual": decay["residual"],
        "peak_count": artifacts["peak_count"],
        "peak_strength": artifacts["peak_strength"],
        "high_freq_ratio": noise["high_freq_ratio"],
        "cv": noise["coefficient_of_variation"],
        "magnitude": magnitude,
        "log_mag": log_mag,
    }


def plot_comparison(results: list[dict]):
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))

    if n == 1:
        axes = axes.reshape(2, 1)

    for i, r in enumerate(results):
        if "error" in r:
            axes[0, i].text(0.5, 0.5, r["error"], ha="center", va="center")
            axes[1, i].text(0.5, 0.5, r["error"], ha="center", va="center")
            continue

        # 原图
        img = cv2.imread(r["path"])
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img_rgb)
        label = os.path.basename(r["path"])
        axes[0, i].set_title(f'{label}', fontsize=12)
        axes[0, i].axis("off")

        # 频谱图
        log_mag = r["log_mag"]
        axes[1, i].imshow(log_mag, cmap="jet")
        axes[1, i].set_title(
            f'α={r["alpha"]:.2f}  peaks={r["peak_count"]}  hf_ratio={r["high_freq_ratio"]:.4f}',
            fontsize=10,
        )
        axes[1, i].axis("off")

    plt.tight_layout()
    out = os.path.join(os.path.dirname(results[0]["path"]), "fft_comparison.png")
    plt.savefig(out, dpi=150)
    print(f"\n频谱对比图已保存: {out}")
    plt.close()


def main():
    images = sys.argv[1:] if len(sys.argv) > 1 else ["gpt-clear.png", "rotate_and_crop.jpg"]
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    results = []
    for img in images:
        print(f"\n{'='*50}")
        print(f"分析: {img}")
        print(f"{'='*50}")
        r = detailed_fft_analysis(img)
        results.append(r)

        if "error" in r:
            print(f"  错误: {r['error']}")
            continue

        print(f"  尺寸: {r['size']}")
        print(f"  频谱衰减 α: {r['alpha']:.4f}")
        print(f"  衰减残差:    {r['residual']:.4f}")
        print(f"  周期峰值数:  {r['peak_count']}")
        print(f"  峰值强度:    {r['peak_strength']:.2f}")
        print(f"  高低频比:    {r['high_freq_ratio']:.6f}")
        print(f"  高频变异系数: {r['cv']:.4f}")

    print()
    plot_comparison(results)


if __name__ == "__main__":
    main()