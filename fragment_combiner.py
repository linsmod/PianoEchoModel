# -*- coding: utf-8 -*-
"""
fragment_combiner.py -- 基于音乐理论组合Ardour8碎片生成完整曲子

功能：
1. 从MIDI Progressions提取乐句碎片（4-8小节）
2. 解析MIDI内容，提取和弦进行、旋律轮廓、节奏型
3. 按音乐模式分类
4. 预设组合规则（什么可以和什么接）
5. 随机组合成完整曲子
6. 小范围衍生（力度±10%，抖动±10ms）

输入：
  chord_patterns.json（来自chord_pattern_analyzer.py）
  rhythm_patterns.json（来自rhythm_pattern_analyzer.py）
  H:/Program Files/Ardour8/share/ardour8/media/MIDI Progressions/

输出：
  dataset/music_composed/progressions/*.mid
"""
import argparse
import json
import os
import random
from collections import defaultdict

import pretty_midi

HERE = os.path.dirname(os.path.abspath(__file__))


class Fragment:
    """乐句碎片：包含MIDI内容和音乐特征"""
    def __init__(self, midi_path, pattern, mode, key):
        self.midi_path = midi_path
        self.pattern = pattern  # 如 "I-I-IV-iii"
        self.mode = mode  # Major/Minor
        self.key = key  # 如 "A"
        self.midi = None
        self.duration = None
        self.chords = None
        self.melody_contour = None
        self.rhythm_density = None
        
    def load(self):
        """加载MIDI并提取特征"""
        self.midi = pretty_midi.PrettyMIDI(self.midi_path)
        self.duration = self.midi.get_end_time()
        self._extract_chords()
        self._extract_melody_contour()
        self._extract_rhythm_density()
        
    def _extract_chords(self):
        """提取和弦序列（从文件名）"""
        self.chords = self.pattern.split('-')
        
    def _extract_melody_contour(self):
        """提取旋律轮廓（上行/下行/平缓）"""
        notes = [n for ins in self.midi.instruments for n in ins.notes]
        if len(notes) < 2:
            self.melody_contour = 'flat'
            return
            
        pitches = [n.pitch for n in sorted(notes, key=lambda x: x.start)]
        up = sum(1 for i in range(len(pitches)-1) if pitches[i+1] > pitches[i])
        down = sum(1 for i in range(len(pitches)-1) if pitches[i+1] < pitches[i])
        
        if up > down * 1.5:
            self.melody_contour = 'up'
        elif down > up * 1.5:
            self.melody_contour = 'down'
        else:
            self.melody_contour = 'flat'
            
    def _extract_rhythm_density(self):
        """提取节奏密度（音符数/秒）"""
        notes = [n for ins in self.midi.instruments for n in ins.notes]
        if self.duration > 0:
            self.rhythm_density = len(notes) / self.duration
        else:
            self.rhythm_density = 0


class FragmentLibrary:
    """碎片库：管理所有碎片"""
    def __init__(self, progression_dir, patterns_json, rules_json):
        self.progression_dir = progression_dir
        self.fragments = []
        self.by_pattern = defaultdict(list)
        self.by_class = defaultdict(list)
        self.combination_rules = {}
        
        # 加载模式和规则
        if os.path.exists(patterns_json):
            with open(patterns_json, encoding='utf-8') as f:
                patterns_data = json.load(f)
                self.pattern_details = patterns_data.get('pattern_details', {})
        else:
            self.pattern_details = {}
            
        if os.path.exists(rules_json):
            with open(rules_json, encoding='utf-8') as f:
                rules_data = json.load(f)
                self.combination_rules = rules_data.get('combination_rules', {})
        else:
            self.combination_rules = {}
            
    def load_fragments(self):
        """加载所有碎片"""
        import glob
        major_files = glob.glob(os.path.join(self.progression_dir, "Major", "*.mid"))
        minor_files = glob.glob(os.path.join(self.progression_dir, "Minor", "*.mid"))
        
        print(f"加载碎片库...")
        for f in major_files + minor_files:
            filename = os.path.basename(f)
            # 从pattern_details查找
            pattern = None
            mode = 'Major' if f in major_files else 'Minor'
            key = filename.split()[0] if ' - ' in filename else 'C'
            
            # 尝试从pattern_details匹配
            for p, files in self.pattern_details.items():
                for file_info in files:
                    if file_info['file'] == filename:
                        pattern = p
                        mode = file_info['mode']
                        break
                if pattern:
                    break
            
            if not pattern:
                # 从文件名提取
                parts = filename.split(' - ')
                if len(parts) >= 2:
                    pattern = parts[-1].replace(' ', '-')
            
            if pattern:
                frag = Fragment(f, pattern, mode, key)
                frag.load()
                self.fragments.append(frag)
                self.by_pattern[pattern].append(frag)
                
                # 分类
                cls = self._classify_fragment(frag)
                self.by_class[cls].append(frag)
        
        print(f"  加载了 {len(self.fragments)} 个碎片")
        print(f"  模式数：{len(self.by_pattern)}")
        print(f"  分类数：{len(self.by_class)}")
        
    def _classify_fragment(self, frag):
        """分类碎片"""
        pattern = frag.pattern
        chords = frag.chords
        
        # 简单分类
        if 'I-IV-V-I' in pattern or len(chords) == 4 and chords[-1] == 'I':
            return 'tonic'
        elif 'ii-V-I' in pattern:
            return 'dominant'
        elif 'V-vi' in pattern:
            return 'deceptive'
        elif frag.melody_contour == 'up':
            return 'rising'
        elif frag.melody_contour == 'down':
            return 'falling'
        else:
            return 'neutral'
    
    def get_compatible_fragments(self, last_fragment):
        """获取与上一个碎片兼容的碎片"""
        if last_fragment is None:
            # 第一个碎片，随机选
            return random.choice(self.fragments)
        
        last_class = self._classify_fragment(last_fragment)
        
        # 规则：tonic后面接dominant，dominant后面接tonic等
        if last_class == 'tonic':
            # 接dominant类的
            candidates = self.by_class.get('dominant', []) + self.by_class.get('rising', [])
        elif last_class == 'dominant':
            # 接tonic类的
            candidates = self.by_class.get('tonic', []) + self.by_class.get('falling', [])
        elif last_class == 'deceptive':
            # 接任意
            candidates = self.fragments
        else:
            # 接任意
            candidates = self.fragments
        
        if not candidates:
            candidates = self.fragments
            
        return random.choice(candidates)


def minor_augment(midi, rng):
    """小范围衍生：力度±10%，抖动±10ms"""
    jitter_ms = rng.choice([-10, -5, 0, 5, 10]) / 1000.0
    vel_factor = rng.choice([0.9, 0.95, 1.0, 1.05, 1.1])
    
    for ins in midi.instruments:
        for n in ins.notes:
            n.start = max(0.0, n.start + jitter_ms)
            n.end = max(n.start + 0.05, n.end + jitter_ms)
            n.velocity = max(1, min(127, int(n.velocity * vel_factor)))
    
    return midi


def compose_piece(library, num_fragments=4, seed=42):
    """组合一首曲子"""
    rng = random.Random(seed)
    fragments = []
    
    last_frag = None
    for i in range(num_fragments):
        frag = library.get_compatible_fragments(last_frag)
        fragments.append(frag)
        last_frag = frag
    
    # 组合MIDI
    combined = pretty_midi.PrettyMIDI()
    current_time = 0.0
    
    for frag in fragments:
        # 复制乐器
        for ins in frag.midi.instruments:
            new_ins = pretty_midi.Instrument(
                program=ins.program,
                is_drum=ins.is_drum,
                name=ins.name
            )
            for n in ins.notes:
                new_ins.notes.append(pretty_midi.Note(
                    velocity=n.velocity,
                    pitch=n.pitch,
                    start=n.start + current_time,
                    end=n.end + current_time
                ))
            for cc in ins.control_changes:
                new_ins.control_changes.append(pretty_midi.ControlChange(
                    number=cc.number,
                    value=cc.value,
                    time=cc.time + current_time
                ))
            combined.instruments.append(new_ins)
        
        current_time += frag.duration
    
    # 小范围衍生
    combined = minor_augment(combined, rng)
    
    return combined, fragments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--progression-dir",
                    default="H:/Program Files/Ardour8/share/ardour8/media/MIDI Progressions")
    ap.add_argument("--patterns", default="chord_patterns.json")
    ap.add_argument("--rules", default="combination_rules.json")
    ap.add_argument("--out", default="dataset/music_composed/progressions")
    ap.add_argument("--num-pieces", type=int, default=100)
    ap.add_argument("--num-fragments", type=int, default=4,
                    help="每首曲子由几个碎片组成（默认4）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    
    # 加载碎片库
    library = FragmentLibrary(args.progression_dir, args.patterns, args.rules)
    library.load_fragments()
    
    # 生成曲子
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    
    print(f"\n生成 {args.num_pieces} 首曲子...")
    for i in range(args.num_pieces):
        combined, fragments = compose_piece(library, args.num_fragments, rng.randint(0, 10000))
        
        # 保存
        out_path = os.path.join(args.out, f"composed_{i:04d}.mid")
        combined.write(out_path)
        
        # 保存元信息
        meta = {
            'fragments': [f.pattern for f in fragments],
            'modes': [f.mode for f in fragments],
            'keys': [f.key for f in fragments],
            'durations': [f.duration for f in fragments]
        }
        meta_path = os.path.join(args.out, f"composed_{i:04d}.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i+1}/{args.num_pieces}")
    
    print(f"\n完成：生成了 {args.num_pieces} 首曲子到 {args.out}")


if __name__ == "__main__":
    main()
