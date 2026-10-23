# -*- coding: utf-8 -*-
"""
rhythm_pattern_analyzer.py -- 分析 MIDI Beats 中的节奏模块

扫描 MIDI Beats 目录，识别节奏型（groove/kick/snare），按风格分类。
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict


def extract_rhythm_info(filename):
    """从文件名提取节奏信息
    例: "1_groove_8beat.mid" -> (1, "groove", "8beat")
    """
    basename = os.path.splitext(filename)[0]
    parts = basename.split('_')
    
    if len(parts) >= 3:
        seq_num = parts[0]  # 序号
        rhythm_type = parts[1]  # groove/kick/snare
        beat_type = parts[2]  # 8beat/16beat等
        return seq_num, rhythm_type, beat_type
    return None, None, None


def classify_rhythm_style(beat_type):
    """按拍号和风格分类"""
    if 'ballad' in beat_type:
        return 'ballad'
    elif 'swing' in beat_type:
        return 'swing'
    elif 'pop' in beat_type:
        return 'pop'
    elif 'rock' in beat_type:
        return 'rock'
    elif 'soul' in beat_type:
        return 'soul'
    elif 'march' in beat_type:
        return 'march'
    elif 'dance' in beat_type:
        return 'dance'
    elif 'motown' in beat_type:
        return 'motown'
    else:
        return 'standard'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="H:/Program Files/Ardour8/share/ardour8/media/MIDI Beats")
    ap.add_argument("--out", default="rhythm_patterns.json")
    args = ap.parse_args()

    # 扫描所有MIDI文件
    all_files = glob.glob(os.path.join(args.src, "*", "*.mid"))
    print(f"扫描 {len(all_files)} 个MIDI文件...")

    # 统计节奏模式
    rhythm_counter = Counter()
    style_counter = Counter()
    type_counter = Counter()
    rhythm_to_files = defaultdict(list)

    for f in all_files:
        filename = os.path.basename(f)
        seq_num, rhythm_type, beat_type = extract_rhythm_info(filename)
        if rhythm_type and beat_type:
            pattern = f"{rhythm_type}_{beat_type}"
            rhythm_counter[pattern] += 1
            type_counter[rhythm_type] += 1
            style = classify_rhythm_style(beat_type)
            style_counter[style] += 1
            rhythm_to_files[pattern].append({
                'file': filename,
                'style': style,
                'seq_num': seq_num
            })

    # 按频率排序
    sorted_rhythms = rhythm_counter.most_common()
    sorted_styles = style_counter.most_common()
    sorted_types = type_counter.most_common()

    # 输出结果
    result = {
        'total_files': len(all_files),
        'unique_rhythms': len(rhythm_counter),
        'rhythms': [{'pattern': p, 'count': c} for p, c in sorted_rhythms],
        'rhythm_types': [{'type': t, 'count': c} for t, c in sorted_types],
        'styles': [{'style': s, 'count': c} for s, c in sorted_styles],
        'rhythm_details': dict(rhythm_to_files)
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"完成：发现 {len(rhythm_counter)} 个独特节奏模式")
    print(f"  前10个模式：")
    for p, c in sorted_rhythms[:10]:
        print(f"    {p}: {c} 次")
    print(f"  节奏类型分布：")
    for t, c in sorted_types:
        print(f"    {t}: {c} 次")
    print(f"  风格分布：")
    for s, c in sorted_styles:
        print(f"    {s}: {c} 次")
    print(f"  输出：{args.out}")


if __name__ == "__main__":
    main()
