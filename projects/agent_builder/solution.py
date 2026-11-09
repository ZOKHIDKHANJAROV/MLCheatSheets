#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Эталонное решение мини-проекта: Собери своего агента: ReAct без LLM
Запуск из папки проекта: python solution.py → solution_predictions.csv
"""

import numpy as np
import pandas as pd

import re
import tools_api as T


def run_agent(question, trace):
    # Агент на правилах: «мысль» — выбор шаблона по вопросу, «действие» — вызов инструмента, «наблюдение» — его результат.
    def call(name, *args):
        obs = getattr(T, name)(*args)
        short = lambda v: f'таблица {v.shape}' if hasattr(v, 'shape') else repr(v)
        trace.append(f"{name}({', '.join(short(a) for a in args)}) -> {short(obs)}")
        return obs

    def paid_orders():
        return call('filter_rows', call('get_table', 'orders'), 'status', '==', 'paid')

    def revenue_table(orders):
        return call('add_column', call('join', orders, call('get_table', 'products'), 'product_id'), 'revenue', 'qty * price')

    def customer_id(name):
        return call('lookup', 'customers', 'name', name, 'customer_id')

    def city_of_customer(name):
        return call('lookup', 'customers', 'name', name, 'city')

    def price_of(name):
        return call('lookup', 'products', 'name', name, 'price')

    def units(name):
        pid = call('lookup', 'products', 'name', name, 'product_id')
        return call('aggregate', call('filter_rows', paid_orders(), 'product_id', '==', pid), 'qty', 'sum')

    def revenue(category):
        prods = call('filter_rows', call('get_table', 'products'), 'category', '==', category)
        return call('aggregate', revenue_table(call('join', paid_orders(), prods[['product_id']], 'product_id')), 'revenue', 'sum')

    def average_price(category):
        return call('aggregate', call('filter_rows', call('get_table', 'products'), 'category', '==', category), 'price', 'mean')

    def priciest(category):
        return call('top_by', call('filter_rows', call('get_table', 'products'), 'category', '==', category), 'price', 'name')

    def top_customer(city, category=None):
        cust = call('filter_rows', call('get_table', 'customers'), 'city', '==', city)
        # у клиентов и товаров есть колонка name: переименовываем, чтобы после join не путаться
        orders = call('join', paid_orders(), cust[['customer_id', 'name']].rename(columns={'name': 'customer'}), 'customer_id')
        table = revenue_table(orders)
        if category:
            table = call('filter_rows', table, 'category', '==', category)
        by_customer = call('group_aggregate', table, 'customer', 'revenue', 'sum')
        return call('top_by', by_customer, 'revenue', 'customer')

    def spent(name):
        mine = call('filter_rows', paid_orders(), 'customer_id', '==', customer_id(name))
        return call('aggregate', revenue_table(mine), 'revenue', 'sum')

    def order_city(order_id):
        cid = call('lookup', 'orders', 'order_id', int(order_id), 'customer_id')
        return call('lookup', 'customers', 'customer_id', cid, 'city')

    def returned(name):
        orders = call('filter_rows', call('get_table', 'orders'), 'customer_id', '==', customer_id(name))
        return call('aggregate', call('filter_rows', orders, 'status', '==', 'returned'), 'order_id', 'count')

    def price_gap(category):
        prods = call('filter_rows', call('get_table', 'products'), 'category', '==', category)
        hi, lo = call('aggregate', prods, 'price', 'max'), call('aggregate', prods, 'price', 'min')
        return call('calc', f'{hi} - {lo}')

    routes = [
        (r'В каком городе живёт клиент (.+)\?|Укажите город клиента (.+)\.', city_of_customer),
        (r'Сколько стоит товар «(.+)»\?|Какая цена у товара «(.+)»\?', price_of),
        (r'Сколько единиц товара «(.+)» куплено в оплаченных заказах\?', units),
        (r'Какова выручка по категории «(.+)» \(только оплаченные заказы\)\?', revenue),
        (r'Какова средняя цена товаров категории «(.+)»\?', average_price),
        (r'Какой товар самый дорогой в категории «(.+)»\?|Назовите самый дорогой товар категории «(.+)»\.', priciest),
        (r'Какой клиент из города (.+) потратил больше всех на оплаченные заказы\?', top_customer),
        (r'Какой клиент из города (.+) потратил больше всех на оплаченные заказы категории «(.+)»\?', top_customer),
        (r'Сколько всего потратил клиент (.+) на оплаченные заказы\?', spent),
        (r'В каком городе живёт покупатель, оформивший заказ №(\d+)\?|Из какого города клиент, сделавший заказ №(\d+)\?', order_city),
        (r'Сколько возвращённых заказов у клиента (.+)\?', returned),
        (r'На сколько самый дорогой товар категории «(.+)» дороже самого дешёвого\?', price_gap),
    ]
    for pattern, handler in routes:
        m = re.fullmatch(pattern, question.strip())
        if m:
            args = [g for g in m.groups() if g is not None]
            try:
                return T.format_answer(handler(*args))
            except (KeyError, ValueError) as e:        # инструмент не нашёл данных — честно сдаёмся
                trace.append(f'ошибка инструмента: {e}')
                return ''
    trace.append('вопрос не распознан')
    return ''


def same(a, b):
    # числа сравниваем как числа ('312.5' == '312.50'), остальное — как текст
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def main():
    train, test = pd.read_csv('train.csv', dtype=str), pd.read_csv('test.csv')

    # Оценка на train: accuracy и список ошибок (так проверяют и настоящих агентов)
    wrong = [r['question'] for _, r in train.iterrows() if not same(run_agent(r['question'], []), r['answer'])]
    print(f"Accuracy на train: {1 - len(wrong) / len(train):.3f}, ошибок: {len(wrong)}")

    trace = []
    run_agent(test['question'].iloc[0], trace)
    print("Трасса для вопроса:", test['question'].iloc[0])
    for step in trace:
        print("   ", step)

    return pd.DataFrame({'id': test['id'], 'answer': [run_agent(q, []) for q in test['question']]})


if __name__ == "__main__":
    result = main()
    result.to_csv('solution_predictions.csv', index=False)
    print("✅ Прогнозы сохранены в solution_predictions.csv")
