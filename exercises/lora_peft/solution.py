#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Решение упражнения: LoRA: число обучаемых параметров и проверка слияния адаптера
"""

import pandas as pd
import numpy as np

CONFIGS = [('A', ['q_proj', 'v_proj'], 4), ('B', ['q_proj', 'v_proj'], 16),
           ('C', ['q_proj', 'k_proj', 'v_proj', 'o_proj'], 4),
           ('D', ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'down_proj'], 8)]


def main():
    layers = pd.read_csv('input.csv')
    total = int((layers['d_in'] * layers['d_out']).sum())
    rows = []
    for name, targets, r in CONFIGS:
        sel = layers[layers['matrix'].isin(targets)]
        trainable = int((r * (sel['d_in'] + sel['d_out'])).sum())
        rows.append((name + '_trainable', trainable))
        rows.append((name + '_share_pct', round(100 * trainable / total, 4)))
        print(f"{name}: {trainable} параметров, {100 * trainable / total:.4f}% от {total}")

    W = pd.read_csv('adapter_W.csv').to_numpy()
    A = pd.read_csv('adapter_A.csv').to_numpy()
    B = pd.read_csv('adapter_B.csv').to_numpy()
    X = pd.read_csv('x.csv').to_numpy()
    r, alpha = A.shape[0], 4.0
    s = alpha / r
    delta = s * (B @ A)
    merged = W + delta
    branch = X @ W.T + s * (X @ A.T) @ B.T
    rows.append(('delta_fro', round(float(np.sqrt((delta ** 2).sum())), 4)))
    rows.append(('merged_sum', round(float(merged.sum()), 4)))
    rows.append(('merge_ok', int(np.allclose(X @ merged.T, branch))))
    no_scale = X @ (W + B @ A).T
    rows.append(('no_scale_max_err', round(float(np.abs(no_scale - branch).max()), 4)))
    return pd.DataFrame(rows, columns=['item', 'value'])


if __name__ == "__main__":
    result = main()
    output_file = 'solution_output.csv'  # answer.csv — эталон, его не перезаписываем
    result.to_csv(output_file, index=False)
    print(f"\n✅ Результат сохранён в {output_file}")
    print(result.head(10))
