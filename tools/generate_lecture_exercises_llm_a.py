#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Генератор упражнений к лекциям группы «LLM, часть a»: LoRA и PEFT, выравнивание (RLHF, DPO),
структурированный вывод — только NumPy, pandas и стандартная библиотека (без сети и моделей,
результат детерминирован).

Темы: число обучаемых параметров LoRA для таблицы слоёв и проверка слияния W' = W + (α/r)·B·A;
потеря DPO, точность предпочтений и KL по таблицам логвероятностей; валидатор JSON-ответов по схеме
и доля валидных ответов после «ограниченного декодирования» (маска допустимых токенов).

Структура упражнения та же, что в tools/generate_basic_exercises.py: input.csv (+ доп. файлы),
task.md (условие, подсказки, проверка, разбор), solution.py и answer.key.

Запуск из корня репозитория:
    python tools/generate_lecture_exercises_llm_a.py
"""

import json

import numpy as np
import pandas as pd

from generate_basic_exercises import build


# ---------------------------------------------------------------- данные

def data_lora_peft(rng):
    rows = []
    for layer in range(1, 7):
        d = int(rng.choice([256, 384, 512]))
        kv, ffn = d // 4, 3 * d
        for matrix, d_in, d_out in [("q_proj", d, d), ("k_proj", d, kv), ("v_proj", d, kv),
                                    ("o_proj", d, d), ("up_proj", d, ffn), ("down_proj", ffn, d)]:
            rows.append({"layer": layer, "matrix": matrix, "d_in": d_in, "d_out": d_out})
    layers = pd.DataFrame(rows)

    d_out, d_in, r = 6, 8, 2
    W = rng.normal(0, 1, (d_out, d_in)).round(3)
    A = rng.normal(0, 0.5, (r, d_in)).round(3)
    B = rng.normal(0, 0.5, (d_out, r)).round(3)
    X = rng.normal(0, 1, (5, d_in)).round(3)
    cols = lambda n, p: [f"{p}{j}" for j in range(n)]
    return {"input.csv": layers,
            "adapter_W.csv": pd.DataFrame(W, columns=cols(d_in, "c")),
            "adapter_A.csv": pd.DataFrame(A, columns=cols(d_in, "c")),
            "adapter_B.csv": pd.DataFrame(B, columns=cols(r, "r")),
            "x.csv": pd.DataFrame(X, columns=cols(d_in, "c"))}


def data_rlhf_dpo(rng):
    n = 40
    ref_w = rng.normal(-30, 5, n)
    ref_l = ref_w + rng.normal(0, 3, n)                     # референс почти не отличает пары
    lp_w = ref_w + rng.normal(1.0, 1.5, n)                  # политика сдвинулась к выбранным ответам
    lp_l = ref_l + rng.normal(-1.0, 1.5, n)
    pairs = pd.DataFrame({"pair_id": np.arange(1, n + 1), "lp_w": lp_w.round(2), "lp_l": lp_l.round(2),
                          "ref_w": ref_w.round(2), "ref_l": ref_l.round(2)})

    rows = []
    for prompt in range(1, 7):
        p_ref = rng.dirichlet(np.ones(4))
        logits = np.log(p_ref) + rng.normal(0, 0.8, 4)
        p_pol = np.exp(logits) / np.exp(logits).sum()
        for resp in range(4):
            rows.append({"prompt_id": prompt, "response_id": resp + 1,
                         "p_policy": round(float(p_pol[resp]), 6), "p_ref": round(float(p_ref[resp]), 6)})
    return {"input.csv": pairs, "dist.csv": pd.DataFrame(rows)}


NAMES = ["Аня", "Борис", "Вера", "Глеб", "Дарья", "Егор", "Жанна", "Зоя", "Илья", "Карина", "Лев", "Мила"]


def data_structured_output(rng):
    kinds = (["ok"] * 20 + ["prose", "trailing_comma", "single_quotes", "missing", "missing", "extra", "extra",
                            "type_age", "type_age", "type_role", "type_bool", "type_float", "range_age",
                            "range_age", "bad_role", "empty_name", "range_neg", "ok", "ok", "prose"])
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    rows = []
    for i, kind in enumerate(kinds, start=1):
        obj = {"name": str(rng.choice(NAMES)), "age": int(rng.integers(18, 70)),
               "role": str(rng.choice(["admin", "user", "guest"]))}
        text = None
        if kind == "missing":
            del obj[str(rng.choice(["name", "age", "role"]))]
        elif kind == "extra":
            obj["email"] = "a@example.com"
        elif kind == "type_age":
            obj["age"] = str(obj["age"])
        elif kind == "type_role":
            obj["role"] = 1
        elif kind == "type_bool":
            obj["age"] = True
        elif kind == "type_float":
            obj["age"] = obj["age"] + 0.5
        elif kind == "range_age":
            obj["age"] = int(rng.choice([121, 150, 300]))
        elif kind == "range_neg":
            obj["age"] = -int(rng.integers(1, 10))
        elif kind == "bad_role":
            obj["role"] = "owner"
        elif kind == "empty_name":
            obj["name"] = ""
        if text is None:
            text = json.dumps(obj, ensure_ascii=False)
        if kind == "prose":
            text = "Вот результат: " + text
        elif kind == "trailing_comma":
            text = text[:-1] + ",}"
        elif kind == "single_quotes":
            text = text.replace('"', "'")
        rows.append({"reply_id": i, "text": text})
    replies = pd.DataFrame(rows)

    token_sets = {"role": (["admin", "user", "guest", "owner", "root"], [1, 1, 1, 0, 0]),
                  "age": (["25", "41", "-3", "abc", "200"], [1, 1, 0, 0, 0]),
                  "active": (["true", "false", "yes", "1", "null"], [1, 1, 0, 0, 0])}
    steps = []
    for gen in range(1, 31):
        for step, (kind, (tokens, allowed)) in enumerate(token_sets.items(), start=1):
            p = rng.dirichlet(np.full(5, 0.7))
            for tok, a, pv in zip(tokens, allowed, p):
                steps.append({"gen_id": gen, "step": step, "token": tok, "prob": round(float(pv), 6), "allowed": a})
    return {"input.csv": replies, "steps.csv": pd.DataFrame(steps)}


# ---------------------------------------------------------------- упражнения

EXERCISE_LIST = [
    {
        "name": "lora_peft",
        "title": "LoRA: число обучаемых параметров и проверка слияния адаптера",
        "data": data_lora_peft,
        "task": """
            **Часть 1. Параметры.** `input.csv` — таблица линейных слоёв маленькой модели: `layer, matrix, d_in, d_out`
            (6 слоёв по 6 матриц: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `down_proj`). Матрица имеет размер
            `d_out × d_in`, то есть `d_in·d_out` весов. LoRA-добавка к матрице с рангом `r` содержит
            `r·(d_in + d_out)` обучаемых чисел (матрицы A размера r × d_in и B размера d_out × r).

            Для четырёх конфигураций посчитайте число обучаемых параметров (сумма по всем строкам таблицы, чья матрица
            входит в набор целей) и долю от общего числа весов таблицы (сумма `d_in·d_out` по **всем** строкам), в процентах:

            | конфигурация | целевые матрицы | ранг r |
            |---|---|---|
            | A | `q_proj`, `v_proj` | 4 |
            | B | `q_proj`, `v_proj` | 16 |
            | C | `q_proj`, `k_proj`, `v_proj`, `o_proj` | 4 |
            | D | все шесть | 8 |

            **Часть 2. Слияние.** В файлах `adapter_W.csv` (матрица W, 6 × 8), `adapter_A.csv` (A, 2 × 8), `adapter_B.csv`
            (B, 6 × 2) и `x.csv` (пять входных векторов длины 8, по одному в строке) лежит один слой с LoRA, ранг `r = 2`,
            `α = 4`, масштаб `s = α / r`. Слитая матрица `W' = W + s·B·A`. Посчитайте:
            - `delta_fro` — норму Фробениуса добавки `s·B·A` (корень из суммы квадратов элементов);
            - `merged_sum` — сумму всех элементов `W'`;
            - `merge_ok` — 1, если для всех пяти векторов выход слитого слоя `W'·x` совпадает (`np.allclose`) с выходом ветвей
              `W·x + s·B·(A·x)`, иначе 0;
            - `no_scale_max_err` — максимальную по модулю разность между выходом слоя с «забытым» масштабом
              `(W + B·A)·x` и правильным выходом `W·x + s·B·(A·x)` по всем пяти векторам и всем выходным координатам.

            ## Подсказки

            - Размеры в частях 1 и 2 независимы. В части 1 удобно сначала посчитать столбец `r·(d_in + d_out)`, а затем
              отфильтровать строки по набору матриц через `isin`.
            - В части 2 читайте файлы как `pd.read_csv(...).to_numpy()`; векторы-строки `x` умножайте матрично: `X @ W.T`,
              где `X` имеет форму 5 × 8.
            - Проверьте себя: число параметров конфигурации B ровно в 4 раза больше, чем у A (те же матрицы, ранг в 4 раза
              больше), у C параметров ровно вдвое больше, чем у A (тот же ранг, но вдвое больше сумма `d_in + d_out`),
              а `merge_ok` должно получиться равным 1.

            ## Ожидаемый формат выходного файла

            CSV с колонками `item, value` — 12 строк в таком порядке: `A_trainable`, `A_share_pct`, `B_trainable`, `B_share_pct`,
            `C_trainable`, `C_share_pct`, `D_trainable`, `D_share_pct`, `delta_fro`, `merged_sum`, `merge_ok`,
            `no_scale_max_err`. Числа параметров — целые, остальные значения округлить до 4 знаков.
        """,
        "solution": """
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
        """,
        "review": """
            **Идея.** LoRA заменяет обучение матрицы d_out × d_in обучением двух тонких матриц с r·(d_in + d_out) числами, поэтому
            доля обучаемых параметров мала и растёт линейно с рангом и с числом адаптированных матриц. Слияние W' = W + (α/r)·B·A даёт
            матрицу прежней формы, которая работает точно так же, как слой с отдельной ветвью адаптера, — поэтому после слияния
            нет задержки на инференсе. Масштаб α/r при этом принадлежит добавке и обязан попасть в слияние.

            **Типичные ошибки:**
            - Считают `r·d_in·d_out` или `r·d_in + d_out` (без скобок) вместо `r·(d_in + d_out)`.
            - Делят на число параметров только целевых матриц, а не всей таблицы.
            - Для `q_proj` и `v_proj` берут одинаковые размеры, хотя у `v_proj` выход `d_out` меньше (в таблице есть строки с `d_out = d_in/4`).
            - Умножают в неверном порядке: `A @ B` вместо `B @ A` (формы не совпадают) или `W @ X` вместо `X @ W.T`.
            - Забывают масштаб `α/r` при слиянии — именно это показывает `no_scale_max_err`: добавка получается в 2 раза меньше нужной (здесь `α/r = 2`).
            - Сравнивают `merge_ok` через `==`, а не `np.allclose` (ошибки округления вещественных чисел).

            **Что вынести:** в LoRA ранг r и набор целевых матриц напрямую задают бюджет обучаемых параметров — его всегда стоит
            посчитать до обучения. Слитый адаптер эквивалентен живой ветви, но при слиянии нужно сохранить тот же масштаб α/r;
            если адаптеров много и их переключают по запросу, их не сливают.
            → шпаргалка «Параметро-эффективное дообучение (LoRA, PEFT)».
        """,
    },
    {
        "name": "rlhf_dpo",
        "title": "DPO: потеря, точность предпочтений и KL по таблице логвероятностей",
        "data": data_rlhf_dpo,
        "task": """
            `input.csv` — 40 пар предпочтений: `pair_id, lp_w, lp_l, ref_w, ref_l`. Это суммарные логвероятности выбранного (`w`)
            и отвергнутого (`l`) ответа под политикой (`lp_*`) и под референсной моделью (`ref_*`).

            **Потеря DPO.** Для пары
            `z = β·[(lp_w − ref_w) − (lp_l − ref_l)]`, потеря пары `−log σ(z)`, где `σ(z) = 1 / (1 + e^(−z))`.
            Посчитайте среднюю потерю по 40 парам для β = 0.05, 0.1, 0.5 и 1.0 (используйте устойчивую форму
            `np.logaddexp(0, -z)`).

            **Точность предпочтений.** Посчитайте долю пар, где
            - `pref_acc_policy`: политика даёт выбранному ответу большую логвероятность, чем отвергнутому (`lp_w > lp_l`);
            - `pref_acc_ref`: то же для референса (`ref_w > ref_l`);
            - `pref_acc_implicit`: неявная награда выбранного ответа выше (`z > 0`; знак `z` от β не зависит).

            **KL.** `dist.csv` — для шести запросов распределения по четырём ответам: `prompt_id, response_id, p_policy, p_ref`
            (вероятности внутри запроса суммируются в 1 с точностью до округления — не нормируйте их заново).
            Для каждого запроса `KL(π ‖ π_ref) = Σ p_policy·ln(p_policy / p_ref)`. Посчитайте `kl_mean` — среднее по шести
            запросам, и `kl_max_prompt` — `prompt_id` запроса с наибольшим KL.

            ## Подсказки

            - `z` считается векторно по всей таблице: `beta * ((d.lp_w - d.ref_w) - (d.lp_l - d.ref_l))`; потеря пары
              `np.logaddexp(0, -z)`, затем среднее.
            - Проверка: при β → 0 потеря стремится к `ln 2 ≈ 0.6931`, поэтому для β = 0.05 значение должно быть близко к нему;
              для больших β оно заметно отличается от `ln 2`.
            - KL считайте через `groupby('prompt_id')`: сумма `p_policy * np.log(p_policy / p_ref)` внутри каждой группы;
              для `kl_max_prompt` возьмите индекс максимума (`idxmax`) и приведите к `int`.

            ## Ожидаемый формат выходного файла

            CSV с колонками `item, value` — 9 строк в таком порядке: `dpo_loss_beta_0.05`, `dpo_loss_beta_0.1`, `dpo_loss_beta_0.5`,
            `dpo_loss_beta_1.0`, `pref_acc_policy`, `pref_acc_ref`, `pref_acc_implicit`, `kl_mean`, `kl_max_prompt`.
            Все значения, кроме `kl_max_prompt` (целое), округлить до 4 знаков.
        """,
        "solution": """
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
        """,
        "review": """
            **Идея.** Потеря DPO — это логистическая потеря на разности неявных наград β·log(π/π_ref) выбранного и отвергнутого
            ответа. Референс нужен для того, чтобы мерить не абсолютные логвероятности, а их сдвиг относительно исходной модели;
            β задаёт масштаб этого сдвига. Точность по неявной награде показывает, как часто политика ранжирует пару верно относительно
            референса, а KL — как далеко политика ушла от референса в целом.

            **Типичные ошибки:**
            - Считают разность без референса: `(lp_w - lp_l)` вместо `(lp_w - ref_w) - (lp_l - ref_l)` — тогда это просто сравнение
              политики и не отражает DPO.
            - Берут `-log(sigmoid(z))` напрямую и получают переполнение при больших |z|; устойчивая форма — `logaddexp(0, -z)`.
            - Путают направление KL: `KL(π ‖ π_ref)` усредняют по распределению политики (`p_policy * log(p_policy / p_ref)`), а не наоборот.
            - Нормируют вероятности заново или усредняют KL по всем 24 строкам вместо сумм по запросам и среднего по шести запросам.
            - Усредняют потерю по βs или считают точность `pref_acc_implicit` при каждом β отдельно (знак `z` от β не зависит).

            **Что вынести:** потеря DPO зависит от β только через масштаб `z`, а точность предпочтений по неявной награде — нет; малый β
            делает потерю почти постоянной (≈ ln 2), большой — чувствительной. Рост точности без контроля KL опасен: политика могла
            уйти далеко от референса. Поэтому при выравнивании смотрят на точность предпочтений и на KL одновременно.
            → шпаргалка «Выравнивание LLM (RLHF, DPO)».
        """,
    },
    {
        "name": "structured_output",
        "title": "Структурированный вывод: валидатор JSON по схеме и маска допустимых токенов",
        "data": data_structured_output,
        "task": """
            **Часть 1. Валидатор.** `input.csv` — 40 ответов модели (`reply_id, text`), которые должны быть JSON-объектом по схеме:
            - `name` — непустая строка;
            - `age` — целое число от 0 до 120 включительно (булево значение и число с дробной частью целыми не считаются);
            - `role` — строка из набора `admin`, `user`, `guest`;
            - все три поля обязательны, других полей быть не должно.

            Ответ невалиден, если нарушено хотя бы одно правило. Для невалидных определите **первую** по приоритету категорию ошибки
            (проверки идут в таком порядке):
            1. `err_not_json` — текст не разбирается `json.loads` или результат не объект (словарь);
            2. `err_missing_field` — нет хотя бы одного из обязательных полей;
            3. `err_extra_field` — есть поле, которого нет в схеме;
            4. `err_wrong_type` — неверный тип: `name` не строка, `age` не целое (bool тоже неверный), `role` не строка;
            5. `err_bad_value` — тип верный, но значение нарушает правило: пустое `name`, `age` вне 0…120, `role` вне набора.

            Посчитайте `schema_valid_share` — долю валидных ответов, и число невалидных ответов в каждой из пяти категорий.

            **Часть 2. Ограниченное декодирование.** `steps.csv` — 30 генераций по 3 шага (`gen_id, step, token, prob, allowed`):
            на каждом шаге пять токенов-кандидатов с вероятностями модели `prob` (внутри шага суммируются в 1 с точностью до
            округления) и флагом `allowed` — допускает ли токен грамматика (1 или 0). Модель выбирает токен с наибольшей вероятностью.
            - **Без ограничений:** на каждом шаге берётся `argmax prob`; генерация валидна, если на всех трёх шагах выбран
              токен с `allowed = 1`. `unconstrained_valid_share` — доля валидных генераций из 30.
            - **С маской:** вероятности недопустимых токенов обнуляются, остальные делятся на их сумму, выбирается `argmax` среди
              допустимых. `constrained_valid_share` — доля валидных генераций (проверьте это по данным, а не считайте заранее).
            - `mean_masked_mass` — средняя по всем 90 шагам суммарная вероятность недопустимых токенов (то, что маска отбрасывает);
            - `constrained_mean_chosen_prob` — средняя по 90 шагам **перенормированная** вероятность выбранного токена при маске.

            ## Подсказки

            - Валидатор удобно писать функцией, возвращающей имя первой нарушенной категории или `None`: сначала `json.loads`
              в `try/except`, затем проверки по порядку. Для `age` используйте `isinstance(v, int) and not isinstance(v, bool)`.
            - Проверьте, что сумма пяти счётчиков ошибок равна числу невалидных ответов (`40 · (1 − schema_valid_share)`).
            - Во второй части сгруппируйте по `(gen_id, step)`; для маски `p_masked = prob * allowed`, затем `p_masked / p_masked.sum()`.
              У `constrained_valid_share` в этих данных должно получиться 1.0, у `unconstrained_valid_share` — заметно меньше.

            ## Ожидаемый формат выходного файла

            CSV с колонками `item, value` — 10 строк в таком порядке: `schema_valid_share`, `err_not_json`, `err_missing_field`,
            `err_extra_field`, `err_wrong_type`, `err_bad_value`, `unconstrained_valid_share`, `constrained_valid_share`,
            `mean_masked_mass`, `constrained_mean_chosen_prob`. Счётчики — целые, остальные значения округлить до 4 знаков.
        """,
        "solution": """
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
        """,
        "review": """
            **Идея.** Структурированный вывод — это два уровня защиты. Маска допустимых токенов (ограниченное декодирование) делает ответ
            синтаксически и структурно корректным по построению: недопустимый токен получает нулевую вероятность, а остаток нормируется.
            Валидатор по схеме ловит то, что маска не знает, — смысл и согласованность значений. Доля валидных ответов без маски
            показывает, сколько запросов пришлось бы повторять или отбрасывать.

            **Типичные ошибки:**
            - Считают `True` корректным целым в `age`: в Python `isinstance(True, int)` истинно, поэтому булево нужно исключать явно.
            - Путают приоритет категорий: ответ с лишним полем и неверным типом должен попасть в `err_extra_field`, а не в `err_wrong_type`.
            - Принимают `30.0` или `30.5` за целое, хотя в JSON это число с дробной частью (`float` после разбора).
            - Нормируют вероятности по всем пяти токенам вместо допустимых: тогда `argmax` совпадёт с выбором без маски.
            - Усредняют `constrained_mean_chosen_prob` до перенормировки (по исходным `prob`).
            - Считают долю валидных генераций по шагам, а не по генерациям (все три шага должны быть допустимыми).

            **Что вынести:** маска гарантирует форму, но не истинность значений, а перенормировка повышает вероятность выбранных токенов
            (чем больше массы отброшено, тем сильнее модель «вынуждена» выбирать из оставшегося). Поэтому на практике сочетают
            ограниченное декодирование, проверку по схеме с бизнес-правилами и запасной путь при ошибке.
            → шпаргалка «Структурированный вывод LLM».
        """,
    },
]


def main():
    print("Генерация упражнений группы «LLM, часть a»:")
    for seed, exercise in enumerate(EXERCISE_LIST, start=1021):
        build(exercise, seed)


if __name__ == "__main__":
    main()
