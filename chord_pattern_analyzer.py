# -*- coding: utf-8 -*-
"""
chord_pattern_analyzer.py -- 分析 MIDI Progressions 中的和弦进行模式

从文件名提取和弦进行模式，按音乐理论分类，输出模式清单和组合规则。
"""
import argparse
import glob
import json
import os
import re
from collections import Counter, defaultdict

# 罗马数字映射
ROMAN_MAP = {
    'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7,
    'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5, 'vi': 6, 'vii': 7,
    'IIM': 2, 'IIIM': 3, 'IIM': 2, 'IIIM': 3, 'IVM': 4, 'VM': 5, 'VIM': 6, 'VIIM': 7,
    'bII': -1, 'bIII': -2, 'bIV': -3, 'bV': -4, 'bVI': -5, 'bVII': -6,
    'bIIM': -1, 'bIIIM': -2, 'bIVM': -3, 'bVM': -4, 'bVIM': -5, 'bVIIM': -6,
    '#IV': 4, '#V': 5,  # 增四度/减五度
}

# 转位标记
INVERSION_MARKERS = {
    '6': 1,  # 第一转位
    '64': 2,  # 第二转位
    '7': 0,  # 七和弦（无转位）
    'M7': 0,  # 大七和弦
}


def parse_chord_name(name):
    """解析和弦名，返回(级数, 转位, 是否三和弦/七和弦)"""
    degree = None
    inversion = 0
    chord_type = 'triad'  # triad / 7th

    # 移除转位标记
    if name.endswith('6'):
        inversion = 1
        name = name[:-1]
    elif name.endswith('64'):
        inversion = 2
        name = name[:-2]
    elif name.endswith('7'):
        chord_type = '7th'
        name = name[:-1]
    elif name.endswith('M7'):
        chord_type = '7th'
        name = name[:-2]

    # 匹配级数
    for roman, num in ROMAN_MAP.items():
        if name == roman:
            degree = num
            break

    return degree, inversion, chord_type


def extract_pattern_from_filename(filename):
    """从文件名提取和弦进行模式
    例: "A - I I IV iii.mid" -> ["I", "I", "IV", "iii"]
    """
    basename = os.path.splitext(filename)[0]
    # 跳过可能的前缀数字（如 "1_groove_8beat.mid"）
    parts = basename.split(' - ')
    if len(parts) < 2:
        return None

    chord_part = parts[-1]  # 取最后一部分（和弦进行）
    chords = chord_part.split()
    return chords


def classify_pattern(chords):
    """按音乐理论分类和弦进行"""
    if not chords or len(chords) < 2:
        return 'unknown'

    # 解析成级数列表
    degrees = []
    for c in chords:
        deg, inv, _ = parse_chord_name(c)
        if deg is not None:
            degrees.append(deg)

    if len(degrees) < 2:
        return 'unknown'

    # 简单分类规则
    # 完全终止：V-I
    if degrees[-2:] == [5, 1]:
        return 'perfect_cadence'
    
    # 阻碍终止：V-vi
    if degrees[-2:] == [5, 6]:
        return 'deceptive_cadence'
    
    # 半终止：I-V
    if degrees[-2:] == [1, 5]:
        return 'half_cadence'
    
    # 变格终止：IV-I
    if degrees[-2:] == [4, 1]:
        return 'plagal_cadence'
    
    # ii-V-I
    if degrees[-3:] == [2, 5, 1]:
        return 'ii_V_I'
    
    # I-IV-V-I
    if degrees == [1, 4, 5, 1]:
        return 'I_IV_V_I'
    
    # I-vi-IV-V
    if degrees == [1, 6, 4, 5]:
        return 'I_vi_IV_V'
    
    # 卡农型：I-V-vi-iii-IV-I-IV-V
    if len(degrees) >= 5 and degrees[:5] == [1, 5, 6, 3, 4]:
        return 'canon'
    
    # 其他
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="H:/Program Files/Ardour8/share/ardour8/media/MIDI Progressions")
    ap.add_argument("--out", default="chord_patterns.json")
    ap.add_argument("--rules-out", default="combination_rules.json")
    args = ap.parse_args()

    # 扫描所有MIDI文件
    major_files = glob.glob(os.path.join(args.src, "Major", "*.mid"))
    minor_files = glob.glob(os.path.join(args.src, "Minor", "*.mid"))
    all_files = major_files + minor_files

    print(f"扫描 {len(all_files)} 个MIDI文件...")

    # 统计模式
    pattern_counter = Counter()
    pattern_class_counter = Counter()
    pattern_to_files = defaultdict(list)

    for f in all_files:
        filename = os.path.basename(f)
        chords = extract_pattern_from_filename(filename)
        if chords:
            pattern_str = '-'.join(chords)
            pattern_counter[pattern_str] += 1
            pattern_class = classify_pattern(chords)
            pattern_class_counter[pattern_class] += 1
            pattern_to_files[pattern_str].append({
                'file': filename,
                'class': pattern_class,
                'mode': 'Major' if f in major_files else 'Minor'
            })

    # 按频率排序
    sorted_patterns = pattern_counter.most_common()
    sorted_classes = pattern_class_counter.most_common()

    # 生成组合规则（基于音乐理论）
    # 同一类的进行可以互相接
    combination_rules = defaultdict(list)
    class_to_patterns = defaultdict(list)
    for pattern, count in sorted_patterns:
        chords = pattern.split('-')
        cls = classify_pattern(chords)
        class_to_patterns[cls].append(pattern)

    # 规则：同一类的进行可以接同类的进行
    for cls, patterns in class_to_patterns.items():
        combination_rules[cls] = patterns

    # 输出结果
    result = {
        'total_files': len(all_files),
        'unique_patterns': len(pattern_counter),
        'patterns': [{'pattern': p, 'count': c} for p, c in sorted_patterns],
        'pattern_classes': [{'class': c, 'count': n} for c, n in sorted_classes],
        'pattern_details': dict(pattern_to_files)
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    rules_result = {
        'combination_rules': dict(combination_rules),
        'class_to_patterns': dict(class_to_patterns)
    }

    with open(args.rules_out, 'w', encoding='utf-8') as f:
        json.dump(rules_result, f, ensure_ascii=False, indent=2)

    print(f"完成：发现 {len(pattern_counter)} 个独特模式")
    print(f"  前10个模式：")
    for p, c in sorted_patterns[:10]:
        print(f"    {p}: {c} 次")
    print(f"  模式分类：")
    for cls, n in sorted_classes:
        print(f"    {cls}: {n} 次")
    print(f"  输出：{args.out}, {args.rules_out}")


if __name__ == "__main__":
    main()
