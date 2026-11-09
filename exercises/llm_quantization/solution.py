#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Решение упражнения: Квантизация LLM: int8 по тензору и по каналу
"""

import pandas as pd
import numpy as np

def quantize(W, axis=None):
    s = np.abs(W).max(axis=axis, keepdims=True) / 127
    q = np.clip(np.round(W / s), -127, 127)
    return q * s, s.size


def main():
    W = pd.read_csv('input.csv').to_numpy()
    n = W.size
    out_row = int(np.abs(W).max(axis=1).argmax())
    others = [i for i in range(W.shape[0]) if i != out_row]
    rows = []
    for scheme, axis in [('tensor', None), ('channel', 1)]:
        W_hat, n_scales = quantize(W, axis)
        mse = ((W - W_hat) ** 2).mean() * 1e6
        mse_other = ((W[others] - W_hat[others]) ** 2).mean() * 1e6
        memory = n * 1 + n_scales * 2
        rows.append({'scheme': scheme, 'mse_e6': mse, 'mse_other_rows_e6': mse_other,
                     'memory_bytes': memory, 'saving_pct': (1 - memory / (2 * n)) * 100})
        print(f"{scheme:>8}: MSE·1e6 = {mse:8.2f}, без строки-выброса {mse_other:8.2f}, "
              f"память {memory} байт")
    result = pd.DataFrame(rows)
    result[['mse_e6', 'mse_other_rows_e6', 'saving_pct']] = result[['mse_e6', 'mse_other_rows_e6', 'saving_pct']].round(2)
    return result


if __name__ == "__main__":
    result = main()
    output_file = 'solution_output.csv'  # answer.csv — эталон, его не перезаписываем
    result.to_csv(output_file, index=False)
    print(f"\n✅ Результат сохранён в {output_file}")
    print(result.head(10))
