"""根据视觉审核结果生成 audit_results.csv"""
import csv
from pathlib import Path

HERE = Path(__file__).parent.parent  # 上溯到 Cloudy Audit/

# 审核结果: idx -> (verdict, note)
# verdict 取值: true_cloudy, looks_sunny, looks_rainy, looks_snowy, ambiguous
results = {
    1: ("true_cloudy", "天空灰白无阳光"),
    2: ("true_cloudy", "云层密布，光线阴暗"),
    3: ("true_cloudy", "天空被云层覆盖"),
    4: ("true_cloudy", "天空灰暗多云"),
    5: ("true_cloudy", "天空阴沉，云量多"),
    6: ("true_cloudy", "天空阴沉，云量多"),
    7: ("true_cloudy", "天空阴沉多云"),
    8: ("true_cloudy", "天空阴沉多云"),
    9: ("true_cloudy", "阴天无直射阳光，无明显雨迹"),
    10: ("true_cloudy", "云量较多"),
    11: ("ambiguous", "云量超2成但有蓝天阳光"),
    12: ("true_cloudy", "云量约5成，属多云"),
    13: ("true_cloudy", "天空多云，无直射光"),
    14: ("true_cloudy", "天空阴沉，云层厚"),
    15: ("true_cloudy", "云量较多"),
    16: ("true_cloudy", "天空被灰云完全覆盖"),
    17: ("true_cloudy", "阴天，无直射光"),
    18: ("true_cloudy", "天空灰白，无直射阳光"),
    19: ("true_cloudy", "天空阴沉多云"),
    20: ("true_cloudy", "天空阴沉，地面湿润"),
    21: ("true_cloudy", "天空灰白，无直射光影"),
    22: ("true_cloudy", "天空大部被云覆盖"),
    23: ("true_cloudy", "天空阴沉，云层密布"),
    24: ("true_cloudy", "天空大部被云覆盖"),
    25: ("true_cloudy", "无明显光影"),
    26: ("true_cloudy", "厚云覆盖，阴天"),
    27: ("true_cloudy", "阴天，云量多"),
    28: ("true_cloudy", "天空阴沉布满灰云"),
    29: ("ambiguous", "云量超2成但有蓝天"),
    30: ("true_cloudy", "天空阴沉无阳光"),
    31: ("true_cloudy", "天空阴沉，云量多"),
    32: ("true_cloudy", "多云，无降水"),
    33: ("true_cloudy", "云量较多"),
    34: ("true_cloudy", "天空灰暗，无蓝天和阳光"),
    35: ("true_cloudy", "仅见厚重乌云，无明显雨迹"),
    36: ("true_cloudy", "天空大部分被云覆盖"),
    37: ("looks_rainy", "太阳雨，阳光与雨丝并存"),
    38: ("true_cloudy", "云量较多，光线柔和"),
    39: ("true_cloudy", "阴天，天空灰白"),
    40: ("true_cloudy", "天空灰暗无阳光"),
    41: ("true_cloudy", "天空云量较多"),
    42: ("true_cloudy", "天空灰暗无阳光"),
    43: ("looks_sunny", "蓝天为主，建筑有明显直射阳光"),
    44: ("true_cloudy", "天空阴沉多云"),
    45: ("true_cloudy", "天空布满灰云"),
    46: ("true_cloudy", "阴天，云层厚"),
    47: ("true_cloudy", "云量多，天空阴沉"),
    48: ("true_cloudy", "天空大部被云覆盖"),
    49: ("ambiguous", "云量约3-5成，超出sunny标准"),
    50: ("true_cloudy", "天空乌云密布"),
    51: ("looks_snowy", "地面有明显积雪"),
    52: ("true_cloudy", "天空灰白，无直射光硬阴影"),
    53: ("true_cloudy", "云量较多，无降水"),
    54: ("true_cloudy", "天空多云，光线平淡"),
    55: ("ambiguous", "黑白老照片，天空缺乏云层细节"),
    56: ("true_cloudy", "天空被云层覆盖，无明显阳光"),
    57: ("true_cloudy", "天空有较多云层"),
    58: ("true_cloudy", "天空灰暗无阳光"),
    59: ("ambiguous", "云量超2成，但有蓝天阳光"),
    60: ("true_cloudy", "云量多，呈阴天"),
    61: ("true_cloudy", "天空灰白，无蓝天"),
    62: ("true_cloudy", "天空布满灰白云层"),
    63: ("true_cloudy", "天空云层密布"),
    64: ("true_cloudy", "云层厚重，光线暗弱"),
    65: ("true_cloudy", "天空被灰云完全覆盖"),
    66: ("true_cloudy", "天空灰白无蓝天，光线漫反射无硬阴影"),
    67: ("true_cloudy", "阴天，天空灰暗满云"),
    68: ("true_cloudy", "天空阴沉多云"),
    69: ("true_cloudy", "天空大部被云覆盖"),
    70: ("true_cloudy", "天空云层密布"),
    71: ("true_cloudy", "大面积云层覆盖"),
    72: ("true_cloudy", "天空云量较多"),
    73: ("true_cloudy", "天空多云"),
    74: ("true_cloudy", "天空被厚云覆盖"),
    75: ("true_cloudy", "天空阴沉，云层厚"),
    76: ("true_cloudy", "云量超过五成"),
    77: ("true_cloudy", "云量较多，无降水"),
    78: ("true_cloudy", "云量较多"),
    79: ("true_cloudy", "天空灰暗多云"),
    80: ("true_cloudy", "天空多云，阴天"),
    81: ("true_cloudy", "云层厚重，阴天"),
    82: ("true_cloudy", "天空阴沉云量多"),
    83: ("true_cloudy", "天空布满云层"),
    84: ("true_cloudy", "天空灰暗，无明显阳光"),
    85: ("true_cloudy", "无明显雨丝，主要为浓雾和阴天"),
    86: ("true_cloudy", "云层较厚，光线暗淡"),
    87: ("true_cloudy", "阴天，天空灰白"),
    88: ("true_cloudy", "云层厚重，光线暗"),
    89: ("true_cloudy", "天空布满灰云"),
    90: ("true_cloudy", "乌云密布，阴天"),
    91: ("true_cloudy", "云量较多"),
    92: ("true_cloudy", "阴天，云层较厚"),
    93: ("true_cloudy", "天空完全被云层覆盖"),
    94: ("true_cloudy", "天空灰白，光线平淡"),
    95: ("true_cloudy", "天空布满灰云"),
    96: ("true_cloudy", "天空灰白，无光影"),
    97: ("true_cloudy", "天空多云，无阳光"),
    98: ("true_cloudy", "云量约5至8成"),
    99: ("true_cloudy", "天空多云，光线柔和"),
    100: ("looks_rainy", "空中可见明显下垂的局部雨幕"),
}

# 验证完整性
assert len(results) == 100, f"只有 {len(results)} 个结果"
assert sorted(results.keys()) == list(range(1, 101)), "idx 缺失"

# 读取原 CSV 模板保留原始信息
original_rows = {}
with open(HERE / "audit_results.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        original_rows[int(row["idx"])] = row

# 写入审核结果
with open(HERE / "audit_results.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["idx", "filename", "original_label", "audit_verdict", "notes"])
    for idx in range(1, 101):
        orig = original_rows[idx]
        verdict, note = results[idx]
        writer.writerow([idx, orig["filename"], orig["original_label"], verdict, note])

print(f"已写入 {len(results)} 条审核结果到 audit_results.csv")

# 简要统计
from collections import Counter
c = Counter(v for v, _ in results.values())
print("\n[分布]")
for v, n in c.most_common():
    print(f"  {v:<14} : {n:>3}")
wrong = sum(1 for v, _ in results.values() if v.startswith("looks_"))
ambig = sum(1 for v, _ in results.values() if v == "ambiguous")
print(f"\n错标率 = {wrong}/100 = {wrong}%")
print(f"ambiguous = {ambig}/100 = {ambig}%")