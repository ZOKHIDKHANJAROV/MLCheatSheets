#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Решение упражнения: Структурированный вывод: валидатор JSON по схеме и маска допустимых токенов
"""

import pandas as pd
import numpy as np

import json

REQUIRED = ['name', 'age', 'role']
ROLES = {'admin', 'user', 'guest'}
CATEGORIES = ['err_not_json', 'err_missing_field', 'err_extra_field', 'err_wrong_type', 'err_bad_value']


def first_error(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return 'err_not_json'
    if not isinstance(obj, dict):
        return 'err_not_json'
    if any(k not in obj for k in REQUIRED):
        return 'err_missing_field'
    if any(k not in REQUIRED for k in obj):
        return 'err_extra_field'
    name, age, role = obj['name'], obj['age'], obj['role']
    if (not isinstance(name, str) or isinstance(age, bool) or not isinstance(age, int)
            or not isinstance(role, str)):
        return 'err_wrong_type'
    if name == '' or not 0 <= age <= 120 or role not in ROLES:
        return 'err_bad_value'
    return None


def main():
    replies = pd.read_csv('input.csv')
    errors = [first_error(t) for t in replies['text']]
    rows = [('schema_valid_share', round(sum(e is None for e in errors) / len(errors), 4))]
    for cat in CATEGORIES:
        rows.append((cat, sum(e == cat for e in errors)))

    steps = pd.read_csv('steps.csv')
    un_ok, co_ok, masked_mass, chosen = [], [], [], []
    for gen, g in steps.groupby('gen_id'):
        un_valid, co_valid = True, True
        for step, s in g.groupby('step'):
            s = s.reset_index(drop=True)
            top = s['prob'].idxmax()
            un_valid &= bool(s.loc[top, 'allowed'] == 1)
            pm = s['prob'] * s['allowed']
            masked_mass.append(float((s['prob'] * (1 - s['allowed'])).sum()))
            q = pm / pm.sum()
            pick = q.idxmax()
            co_valid &= bool(s.loc[pick, 'allowed'] == 1)
            chosen.append(float(q[pick]))
        un_ok.append(un_valid)
        co_ok.append(co_valid)
    rows.append(('unconstrained_valid_share', round(float(np.mean(un_ok)), 4)))
    rows.append(('constrained_valid_share', round(float(np.mean(co_ok)), 4)))
    rows.append(('mean_masked_mass', round(float(np.mean(masked_mass)), 4)))
    rows.append(('constrained_mean_chosen_prob', round(float(np.mean(chosen)), 4)))
    return pd.DataFrame(rows, columns=['item', 'value'])


if __name__ == "__main__":
    result = main()
    output_file = 'solution_output.csv'  # answer.csv — эталон, его не перезаписываем
    result.to_csv(output_file, index=False)
    print(f"\n✅ Результат сохранён в {output_file}")
    print(result.head(10))
