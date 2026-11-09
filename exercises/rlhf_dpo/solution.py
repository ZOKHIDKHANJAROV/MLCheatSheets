#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Решение упражнения: DPO: потеря, точность предпочтений и KL по таблице логвероятностей
"""

import pandas as pd
import numpy as np

def main():
    d = pd.read_csv('input.csv')
    rows = []
    margin = (d['lp_w'] - d['ref_w']) - (d['lp_l'] - d['ref_l'])
    for beta in [0.05, 0.1, 0.5, 1.0]:
        z = beta * margin
        loss = float(np.logaddexp(0.0, -z).mean())
        rows.append((f'dpo_loss_beta_{beta}', round(loss, 4)))
        print(f"β = {beta}: потеря DPO {loss:.4f}")
    rows.append(('pref_acc_policy', round(float((d['lp_w'] > d['lp_l']).mean()), 4)))
    rows.append(('pref_acc_ref', round(float((d['ref_w'] > d['ref_l']).mean()), 4)))
    rows.append(('pref_acc_implicit', round(float((margin > 0).mean()), 4)))

    dist = pd.read_csv('dist.csv')
    dist['term'] = dist['p_policy'] * np.log(dist['p_policy'] / dist['p_ref'])
    kl = dist.groupby('prompt_id')['term'].sum()
    rows.append(('kl_mean', round(float(kl.mean()), 4)))
    rows.append(('kl_max_prompt', int(kl.idxmax())))
    print("KL по запросам:", kl.round(4).to_dict())
    return pd.DataFrame(rows, columns=['item', 'value'])


if __name__ == "__main__":
    result = main()
    output_file = 'solution_output.csv'  # answer.csv — эталон, его не перезаписываем
    result.to_csv(output_file, index=False)
    print(f"\n✅ Результат сохранён в {output_file}")
    print(result.head(10))
