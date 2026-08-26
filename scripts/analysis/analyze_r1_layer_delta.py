"""
R1: Layer-wise Delta (E02 2-stage vs E03 Full FT)
  目标: 找出 E02 → E03 之间,EffNet-B0 哪些 block 变化最猛
  方法: 按 state_dict key 归类到 block,计算 L2 范数相对变化 ‖ΔW‖/‖W_E02‖
  产物: results/r1_layer_delta.png (双图:绝对 L2 + 相对 %)
        results/r1_layer_delta.json (数值)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import json
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

E02_PATH = "models/best_efficientnet_b0_weather_Stage3A.pth"
E03_PATH = "models/best_efficientnet_b0_weather_E03.pth"
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


def block_of_key(key: str) -> str:
    """state_dict key → block name
    features.0.0.weight            → features.0
    features.5.block.0.0.weight    → features.5
    classifier.1.1.weight          → classifier
    """
    parts = key.split(".")
    if parts[0] == "features":
        return f"features.{parts[1]}"
    if parts[0] == "classifier":
        return "classifier"
    return parts[0]


def compute_block_deltas(sd_e02, sd_e03):
    blocks = defaultdict(lambda: {"abs_delta_sq": 0.0, "w_e02_sq": 0.0, "n_params": 0})

    common = set(sd_e02.keys()) & set(sd_e03.keys())
    only_e02 = set(sd_e02.keys()) - common
    only_e03 = set(sd_e03.keys()) - common
    if only_e02 or only_e03:
        print(f"  [warn] key diff: only E02={len(only_e02)} only E03={len(only_e03)}")

    for k in common:
        w2 = sd_e02[k].float()
        w3 = sd_e03[k].float()
        if not w2.is_floating_point():
            continue
        delta = w3 - w2
        b = block_of_key(k)
        blocks[b]["abs_delta_sq"] += float(delta.norm() ** 2)
        blocks[b]["w_e02_sq"] += float(w2.norm() ** 2)
        blocks[b]["n_params"] += w2.numel()

    out = {}
    for b, v in blocks.items():
        abs_delta = float(np.sqrt(v["abs_delta_sq"]))
        w_e02 = float(np.sqrt(v["w_e02_sq"]))
        out[b] = {
            "abs_delta": abs_delta,
            "w_e02": w_e02,
            "rel_delta": abs_delta / max(w_e02, 1e-9),
            "n_params": v["n_params"],
        }
    return out


def plot_block_deltas(blocks, out_path):
    def sort_key(b):
        if b == "classifier":
            return (2, 0, 0)
        if b.startswith("features."):
            return (1, int(b.split(".")[1]), 0)
        return (0, 0, 0)
    sorted_blocks = sorted(blocks.items(), key=lambda kv: sort_key(kv[0]))
    names = [b for b, _ in sorted_blocks]
    abs_d = [v["abs_delta"] for _, v in sorted_blocks]
    rel_d = [v["rel_delta"] * 100 for _, v in sorted_blocks]
    n_p = [v["n_params"] for _, v in sorted_blocks]

    x = np.arange(len(names))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 5))

    a1b = a1.twinx()
    a1.bar(x, abs_d, color="steelblue", alpha=0.7, label="‖ΔW‖_F")
    a1.set_ylabel("‖ΔW‖_F  (absolute L2)", color="steelblue")
    a1b.plot(x, n_p, "ro-", alpha=0.5, label="# params")
    a1b.set_ylabel("# params", color="red")
    a1b.set_yscale("log")
    a1.set_xticks(x); a1.set_xticklabels(names, rotation=45, ha="right")
    a1.set_title("Per-block absolute L2 delta  (E02 2-stage → E03 Full FT)")
    a1.grid(True, alpha=0.3)

    bars = a2.bar(x, rel_d, color="darkorange", alpha=0.75)
    for xi, v in zip(x, rel_d):
        a2.text(xi, v + 0.05, f"{v:.2f}%", ha="center", fontsize=8)
    a2.set_ylabel("‖ΔW‖ / ‖W_E02‖  (%)", color="darkorange")
    a2.set_xticks(x); a2.set_xticklabels(names, rotation=45, ha="right")
    a2.set_title("Per-block RELATIVE L2 delta  (E02 2-stage → E03 Full FT)")
    a2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    print("[R1] Loading checkpoints...")
    sd_e02 = torch.load(E02_PATH, map_location="cpu", weights_only=False)["model_state_dict"]
    sd_e03 = torch.load(E03_PATH, map_location="cpu", weights_only=False)["model_state_dict"]
    print(f"  E02 keys: {len(sd_e02)}    E03 keys: {len(sd_e03)}")

    blocks = compute_block_deltas(sd_e02, sd_e03)

    print(f"\n[R1] Per-block summary (sorted by abs_delta desc):")
    print(f"  {'block':<14} {'#params':>10} {'‖W_E02‖':>12} {'‖ΔW‖':>12} {'rel%':>8}")
    for name, v in sorted(blocks.items(), key=lambda kv: -kv[1]["abs_delta"]):
        print(f"  {name:<14} {v['n_params']:>10,} {v['w_e02']:>12.2f} "
              f"{v['abs_delta']:>12.2f} {v['rel_delta']*100:>7.3f}%")

    plot_path = OUT_DIR / "r1_layer_delta.png"
    plot_block_deltas(blocks, plot_path)
    print(f"\n[R1] plot → {plot_path}")

    data_path = OUT_DIR / "r1_layer_delta.json"
    with open(data_path, "w") as f:
        json.dump(blocks, f, indent=2)
    print(f"[R1] data → {data_path}")

    # 关键归类:deep (features.6-9) vs shallow (features.0-5)
    deep_keys = [b for b in blocks if b.startswith("features.") and int(b.split(".")[1]) >= 6]
    shallow_keys = [b for b in blocks if b.startswith("features.") and int(b.split(".")[1]) < 6]
    deep_avg = np.mean([blocks[b]["rel_delta"] for b in deep_keys]) * 100
    shallow_avg = np.mean([blocks[b]["rel_delta"] for b in shallow_keys]) * 100
    cls_rel = blocks.get("classifier", {"rel_delta": 0})["rel_delta"] * 100

    print(f"\n[R1] Aggregate analysis:")
    print(f"  Shallow (features.0-5) avg rel delta:  {shallow_avg:.3f}%")
    print(f"  Deep    (features.6-9) avg rel delta:  {deep_avg:.3f}%")
    print(f"  Classifier         rel delta:          {cls_rel:.3f}%")
    print(f"  Deep / Shallow ratio: {deep_avg / max(shallow_avg, 0.001):.2f}x")


if __name__ == "__main__":
    main()
