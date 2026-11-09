#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Решение упражнения: Инференс LLM: размер KV-кэша и число одновременных запросов
"""

import pandas as pd
import numpy as np

def main():
    df = pd.read_csv('input.csv')
    rows = []
    for r in df.itertuples():
        per_token = 2 * r.layers * r.kv_heads * r.d_head * r.bytes_per_value
        per_request = per_token * r.seq_len                     # байт на один запрос
        free = round((r.gpu_gb - r.weights_gb - r.reserve_gb) * 1e9)
        n = max(0, free // per_request)
        used = (r.weights_gb + r.reserve_gb + n * per_request / 1e9) / r.gpu_gb * 100
        rows.append({'model': r.model, 'kv_bytes_per_token': per_token,
                     'kv_gb_per_request': round(per_request / 1e9, 4),
                     'max_requests': n, 'memory_used_pct': round(used, 2)})
        print(f"{r.model}: кэш {per_request / 1e9:7.3f} ГБ на запрос, запросов {n}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = main()
    output_file = 'solution_output.csv'  # answer.csv — эталон, его не перезаписываем
    result.to_csv(output_file, index=False)
    print(f"\n✅ Результат сохранён в {output_file}")
    print(result.head(10))
