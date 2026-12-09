#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Генератор упражнений к лекциям группы «LLM, часть b»: квантизация LLM и инференс с KV-кэшем —
только NumPy, pandas и стандартная библиотека (без сети и моделей, результат детерминирован).

Темы: симметричная int8-квантизация матрицы весов с выбросом по тензору и по каналу (MSE и память);
размер KV-кэша и максимальное число одновременных запросов при заданной памяти GPU для таблицы конфигураций.

Структура упражнения та же, что в tools/generate_basic_exercises.py: input.csv (+ доп. файлы),
task.md (условие, подсказки, проверка, разбор), solution.py и answer.key.

Запуск из корня репозитория:
    python tools/generate_lecture_exercises_llm_b.py
"""

import numpy as np
import pandas as pd

from generate_basic_exercises import build


# ---------------------------------------------------------------- данные

def data_llm_quantization(rng):
    rows, cols = 8, 32
    W = rng.normal(0, 0.05, (rows, cols)) * rng.uniform(0.5, 1.5, (rows, 1))
    r, c = int(rng.integers(0, rows)), int(rng.integers(0, cols))
    W[r, c] = 1.5 * (1 if rng.random() < 0.5 else -1)          # один выброс на всю матрицу
    return pd.DataFrame(W.round(6), columns=[f"w{j}" for j in range(cols)])


def data_llm_inference_kv_cache(rng):
    rows = []
    for i in range(1, 13):
        params_b = int(rng.choice([3, 7, 7, 13, 34]))
        w_bytes = float(rng.choice([2, 1, 0.5]))                # fp16, int8 или int4 для весов
        rows.append({
            "model": f"model_{i:02d}",
            "layers": int(rng.choice([24, 32, 40, 48, 60, 80])),
            "kv_heads": int(rng.choice([4, 8, 16, 32])),
            "d_head": int(rng.choice([64, 128])),
            "bytes_per_value": int(rng.choice([2, 2, 1])),      # fp16 или fp8/int8 для кэша
            "weights_gb": round(params_b * w_bytes, 1),
            "gpu_gb": int(rng.choice([40, 48, 80, 80])),
            "reserve_gb": int(rng.choice([2, 4, 6])),
            "seq_len": int(rng.choice([2048, 4096, 4096, 8192, 16384])),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- упражнения

EXERCISE_LIST = [
    {
        "name": "llm_quantization",
        "title": "Квантизация LLM: int8 по тензору и по каналу",
        "data": data_llm_quantization,
        "task": """
            Квантизуем матрицу весов с выбросом симметричной int8-схемой и сравниваем два уровня гранулярности масштаба.

            `input.csv` — матрица весов `W` размера 8 × 32 (8 строк — выходные каналы, столбцы `w0…w31`, без идентификатора
            строки, порядок строк сохранить). Среди значений есть один выброс, намного больший по модулю остальных.

            Симметричная int8-квантизация блока значений x:
            - масштаб `s = max|x| / 127` (максимум берётся по блоку);
            - `q = clip(round(x / s), −127, 127)`, где `round` — `np.round` (к ближайшему чётному при .5);
            - восстановленное значение `x̂ = s · q`.

            Две схемы:
            - `tensor` — один масштаб на всю матрицу;
            - `channel` — свой масштаб на каждую строку.

            Для каждой схемы посчитайте:
            - `mse_e6` — среднее квадрата ошибки `(W − Ŵ)²` по всем 256 элементам, умноженное на 10⁶;
            - `mse_other_rows_e6` — то же (× 10⁶), но только по строкам, **кроме строки, где лежит выброс**
              (строка с наибольшим `max|w|`);
            - `memory_bytes` — память квантизованной матрицы: 1 байт на каждый int8-вес плюс 2 байта (fp16) на каждый
              хранимый масштаб;
            - `saving_pct` — экономия относительно хранения в fp16 (2 байта на вес): `(1 − memory_bytes / fp16_bytes) · 100`.

            ## Подсказки

            - Масштаб по строке: `np.abs(W).max(axis=1, keepdims=True) / 127`; по тензору — `np.abs(W).max() / 127`.
              Остальные формулы одинаковы, поэтому удобно написать одну функцию с параметром `axis`.
            - Строку с выбросом находите по `np.abs(W).max(axis=1).argmax()`; для «остальных» строк берите срез без неё
              и у восстановленной матрицы, и у исходной.
            - Проверка: ошибка `channel` должна быть меньше, чем у `tensor`, особенно в строках без выброса; а памяти
              у `channel` нужно чуть больше (8 масштабов вместо одного), поэтому экономия чуть меньше.

            ## Ожидаемый формат выходного файла

            CSV с колонками `scheme, mse_e6, mse_other_rows_e6, memory_bytes, saving_pct` — 2 строки в порядке
            `tensor, channel`. `mse_e6` и `mse_other_rows_e6` округлить до 2 знаков, `saving_pct` — до 2 знаков.
        """,
        "solution": """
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
        """,
        "review": """
            **Идея.** Масштаб определяется максимумом блока. При одном масштабе на всю матрицу выброс задаёт шаг для всех
            256 значений, и обычные веса округляются грубо. Масштаб на строку изолирует выброс в одной строке: остальные
            семь строк получают мелкий шаг, и ошибка в них падает примерно на два порядка. Платим 7 дополнительными масштабами (14 байт) —
            на практике это пренебрежимо мало.

            **Типичные ошибки:**
            - Делить на 128 или 255 вместо 127: диапазон симметричной int8-схемы — от −127 до 127.
            - Считать масштаб по строкам, но брать максимум по столбцам (`axis=0` вместо `axis=1`).
            - Забыть про масштабы в памяти или считать их в 1 байт: масштаб хранится в fp16 (2 байта).
            - Усреднять ошибку не по всем элементам, а по строкам, а затем по строкам без учёта размеров.
            - Не умножить MSE на 10⁶ (значения порядка 10⁻⁵ не пройдут сравнение с допуском).

            **Что вынести:** мельче блок с общим масштабом — точнее результат, при этом память на масштабы растёт
            незначительно. Поэтому для весов берут масштаб по каналу, а при 4 битах — по группам из 64–128 весов.
            → шпаргалка «Квантизация LLM».
        """,
    },
    {
        "name": "llm_inference_kv_cache",
        "title": "Инференс LLM: размер KV-кэша и число одновременных запросов",
        "data": data_llm_inference_kv_cache,
        "task": """
            Для таблицы конфигураций моделей считаем размер KV-кэша и сколько запросов одновременно помещается в память GPU.

            `input.csv` — 12 конфигураций (`model, layers, kv_heads, d_head, bytes_per_value, weights_gb, gpu_gb,
            reserve_gb, seq_len`): число слоёв `L`, число голов K/V `n_kv`, размер головы `d_head`, байт на число в кэше `b`,
            память весов, память GPU, служебный запас (активации и буферы) и длина последовательности `T` (промпт плюс
            ответ). Здесь 1 ГБ = 10⁹ байт.

            Для каждой модели посчитайте:
            - `kv_bytes_per_token = 2 · L · n_kv · d_head · b` (2 — ключи и значения);
            - `kv_gb_per_request = kv_bytes_per_token · T / 10⁹`;
            - `max_requests` — наибольшее целое число запросов, чьи кэши помещаются в память, оставшуюся после весов и запаса:
              `⌊(gpu_gb − weights_gb − reserve_gb) · 10⁹ / (kv_bytes_per_token · T)⌋`; если свободной памяти нет
              (разность отрицательна), результат 0;
            - `memory_used_pct = (weights_gb + reserve_gb + max_requests · kv_gb_per_request) / gpu_gb · 100`
              (если веса и запас не помещаются, значение может быть больше 100 — так и оставьте).

            ## Подсказки

            - Целочисленное деление надёжнее считать в байтах: `free = round((gpu − weights − reserve) · 1e9)` и
              `free // kv_per_request`, где `kv_per_request = kv_bytes_per_token · seq_len` — целое число.
            - Для отрицательного остатка `//` даёт отрицательное число, поэтому результат ограничьте снизу нулём
              (`max(0, …)`).
            - Проверка на одной строке вручную: `layers = 32`, `kv_heads = 8`, `d_head = 128`, fp16 даёт
              131072 байт на токен, при `seq_len = 4096` — около 0.537 ГБ на запрос.

            ## Ожидаемый формат выходного файла

            CSV с колонками `model, kv_bytes_per_token, kv_gb_per_request, max_requests, memory_used_pct` — 12 строк
            в порядке `input.csv`. `kv_gb_per_request` округлить до 4 знаков, `memory_used_pct` — до 2 знаков.
        """,
        "solution": """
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
        """,
        "review": """
            **Идея.** Память GPU делится на веса, служебный запас и KV-кэш, а кэш растёт линейно с длиной и с числом
            запросов. Число одновременных запросов — это целая часть от остатка памяти, делённого на кэш одного запроса.
            Поэтому длинный контекст, много голов K/V и широкие числа (fp16 вместо fp8) уменьшают число запросов, а GQA,
            квантизация кэша и квантизация весов (освобождает память под кэш) — увеличивают.

            **Типичные ошибки:**
            - Забыть множитель 2 (ключи и значения) или взять 4 байта вместо `bytes_per_value`.
            - Взять число голов запроса вместо `kv_heads` (в таблице только головы K/V).
            - Округлить результат деления вверх или к ближайшему вместо целой части.
            - Не обработать случай, когда веса и запас не помещаются: отрицательное число запросов вместо 0.
            - Смешать ГБ и ГиБ: в задаче 1 ГБ = 10⁹ байт.

            **Что вынести:** при длинных контекстах кэш важнее весов: у одной и той же модели число запросов меняется в
            разы от длины и от формата кэша. Поэтому ёмкость сервиса считают по остатку памяти после весов и по кэшу
            на запрос, а не по размеру модели. → шпаргалка «Инференс LLM и KV-кэш».
        """,
    },
]


def main():
    print("Генерация упражнений группы «LLM, часть b»:")
    for seed, exercise in enumerate(EXERCISE_LIST, start=1051):
        build(exercise, seed)


if __name__ == "__main__":
    main()
