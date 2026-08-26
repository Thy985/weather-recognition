"""
run_noise_ablation.py: 5 noise 类型单变量训练
  顺序按"对高频/小目标特征影响"假设排序:
    1. JPEG compression  (高频信息杀手)
    2. Motion Blur       (运动模糊 → 边缘模糊)
    3. Gaussian Blur     (失焦)
    4. Gaussian Noise    (传感器噪声)
    5. Salt-Pepper Noise (坏点)

  每个实验:
    1. 改 config.py: enable=True, enabled_types=[X]
    2. 跑 train.py (subprocess, 18 epochs)
    3. 解析 best_val_f1
    4. 保存模型到 models/best_efficientnet_b0_weather_N{i}_{name}.pth
  5 个跑完后: config 还原到 F1 baseline
  总成本: ~2.5h, ~$60 (5 × ~30 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

PROJECT = Path("D:/Projects/weather/天气识别")
CONFIG_PATH = PROJECT / "config.py"

EXPERIMENTS = [
    ("N1_jpeg",          ["jpeg"]),
    ("N2_motion_blur",   ["motion_blur"]),
    ("N3_gaussian_blur", ["blur"]),
    ("N4_gaussian",      ["gaussian"]),
    ("N5_salt_pepper",   ["salt_pepper"]),
]

# F1 baseline (噪声全关)
F1_BLOCK = '''NOISE_AUGMENTATION = {
    "enable": False,            # F1 baseline: Noise OFF
    "enabled_types": [],
    "gaussian_std_range": [0, 30],
    "salt_pepper_amount": 0.02,
    "blur_prob": 0.2,
    "blur_radius": 2,
    "motion_blur_prob": 0.2,
    "motion_blur_length": 15,
    "probability": 0.4,
}'''

NOISE_RE = re.compile(r"NOISE_AUGMENTATION = \{[^}]*\}", re.DOTALL)


def replace_noise_block(text: str, new_block: str) -> str:
    new_text, n = NOISE_RE.subn(new_block, text, count=1)
    if n != 1:
        raise RuntimeError(f"expected to replace 1 NOISE_AUGMENTATION block, got {n}")
    return new_text


def set_noise_config(types):
    text = CONFIG_PATH.read_text(encoding="utf-8")
    new_block = f'''NOISE_AUGMENTATION = {{
    "enable": True,
    "enabled_types": {types!r},
    "gaussian_std_range": [0, 30],
    "salt_pepper_amount": 0.02,
    "blur_prob": 0.2,
    "blur_radius": 2,
    "motion_blur_prob": 0.2,
    "motion_blur_length": 15,
    "probability": 0.4,
}}'''
    CONFIG_PATH.write_text(replace_noise_block(text, new_block), encoding="utf-8")


def reset_to_f1():
    text = CONFIG_PATH.read_text(encoding="utf-8")
    CONFIG_PATH.write_text(replace_noise_block(text, F1_BLOCK), encoding="utf-8")


def get_f1_from_output(output_text):
    m = re.search(r"\[done\] best_val_f1=([\d.]+)", output_text)
    if m:
        return float(m.group(1))
    m = re.search(r"\[final\] F1 macro = ([\d.]+)", output_text)
    if m:
        return float(m.group(1))
    return None


def main():
    print("="*60)
    print("Noise Ablation: 5 single-noise-type trainings")
    print("="*60)
    print(f"  GPU: NVIDIA RTX 4060 Laptop (~30 min per training)")
    print(f"  Total ETA: ~2.5h, ~$60 cost")
    print()

    # Backup current best (F1)
    f1_src = PROJECT / "models/best_efficientnet_b0_weather.pth"
    f1_dst = PROJECT / "models/best_efficientnet_b0_weather_F1_backup.pth"
    if f1_src.exists() and not f1_dst.exists():
        shutil.copy2(f1_src, f1_dst)
        print(f"  F1 backed up → {f1_dst.name}\n")

    results = []
    t_total = time.time()
    for i, (exp_name, types) in enumerate(EXPERIMENTS, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(EXPERIMENTS)}] {exp_name}  (enabled_types={types})")
        print(f"{'='*60}")

        set_noise_config(types)
        print(f"  config → enable=True, types={types}")

        t0 = time.time()
        proc = subprocess.run(
            ["python", "train.py"],
            cwd=PROJECT,
            capture_output=True,
            text=True,
        )
        elapsed = time.time() - t0

        f1 = get_f1_from_output(proc.stdout)
        status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        print(f"  training {status}  F1={f1}  elapsed={elapsed:.0f}s")

        if f1 is None:
            print("  WARNING: could not parse F1 from output")
            print("  --- last 500 chars of stdout ---")
            print(proc.stdout[-500:])
            print("  --- stderr ---")
            print(proc.stderr[-500:])

        # Save model with experiment name
        src = PROJECT / "models/best_efficientnet_b0_weather.pth"
        dst = PROJECT / f"models/best_efficientnet_b0_weather_{exp_name}.pth"
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  model saved → {dst.name}")

        # Save per-experiment history/curves
        for src_name, dst_suffix in [
            ("models/training_history.json", f"training_history_{exp_name}.json"),
            ("models/training_curves.png", f"training_curves_{exp_name}.png"),
        ]:
            sp = PROJECT / src_name
            if sp.exists():
                shutil.copy2(sp, PROJECT / "models" / dst_suffix)

        results.append({
            "exp": exp_name,
            "types": types,
            "f1": f1,
            "elapsed_sec": elapsed,
            "status": status,
        })

    total_elapsed = time.time() - t_total

    # Reset config to F1 baseline
    reset_to_f1()
    print(f"\n  config restored → F1 baseline (Noise OFF)")

    # Summary
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS  (total {total_elapsed/60:.1f} min)")
    print(f"{'='*60}")
    print(f"  F1 (Noise OFF, baseline):  0.9329")
    print()
    for r in results:
        f1 = r['f1']
        delta_str = f"{f1 - 0.9329:+.4f}" if f1 is not None else "N/A"
        print(f"  {r['exp']:<22}  F1={f1}  Δ_vs_F1={delta_str}")

    # Rank by F1
    valid = [r for r in results if r['f1'] is not None]
    if valid:
        print(f"\n  Ranked worst → best (lower = more harmful):")
        ranked = sorted(valid, key=lambda r: r['f1'])
        for r in ranked:
            delta_str = f"{r['f1'] - 0.9329:+.4f}"
            marker = "  ← most harmful" if r == ranked[0] else ("  ← most benign" if r == ranked[-1] else "")
            print(f"    {r['exp']:<22}  F1={r['f1']:.4f}  Δ={delta_str}{marker}")

    out_json = PROJECT / "results/noise_ablation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "f1_baseline": 0.9329,
            "experiments": results,
            "total_elapsed_sec": total_elapsed,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  results JSON → {out_json}")


if __name__ == "__main__":
    main()
