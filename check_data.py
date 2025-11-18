#!/usr/bin/env python
# -*- coding:utf-8 -*-

import sys

dataset = sys.argv[1] if len(sys.argv) > 1 else 'rico'
data_paths = {
    'rico': './data/rico/test_prompt.txt',
    'publaynet': './data/publaynet/val_prompt.txt',
    'magazine': './data/magazine/test_prompt.txt',
}

path = data_paths[dataset]
print(f"Checking: {path}")

with open(path, 'r') as f:
    lines = f.readlines()[:5]

for i, line in enumerate(lines):
    parts = line.strip().split(' ', 1)  # ← FIXED: maxsplit=1
    if len(parts) == 2:
        name, label = parts[0], parts[1]
        elements = label.split(';')
        print(f"\n{i}: {name}")
        print(f"   Elements: {len(elements)}, Last 3: {elements[-3:]}")
        if len(elements) >= 3:
            try:
                W, H = elements[-3].split(',')
                print(f"   ✓ W={W}, H={H}, Type={elements[-1]}")
            except Exception as e:
                print(f"   ✗ ERROR parsing W,H: {e}")
    else:
        print(f"\n{i}: ✗ ERROR - Got {len(parts)} parts instead of 2")
        print(f"   Line: {line[:100]}")