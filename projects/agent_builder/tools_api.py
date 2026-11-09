# -*- coding: utf-8 -*-
"""
Готовые инструменты агента (tools_api.py) — этот файл менять не нужно.

«База» — три таблицы рядом с файлом:
    customers(customer_id, name, city, segment)
    products(product_id, name, category, price)
    orders(order_id, customer_id, product_id, qty, status)      # status: paid / returned

Каждый инструмент — обычная функция: принимает аргументы, возвращает «наблюдение» (число, строку или таблицу).
Ваш агент решает, какой инструмент вызвать и с какими аргументами.
"""

import ast
import operator
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_TABLES = {n: pd.read_csv(_HERE / f"{n}.csv") for n in ("customers", "products", "orders")}


def get_table(name):
    """Таблица целиком (копия): 'customers', 'products' или 'orders'."""
    return _TABLES[name].copy()


def lookup(table, key_col, key_value, column):
    """Значение колонки column в первой строке, где key_col == key_value.
    lookup('customers', 'name', 'Иван Петров', 'city') -> 'Казань'. Нет такой строки -> KeyError."""
    df = _TABLES[table]
    rows = df[df[key_col] == key_value]
    if rows.empty:
        raise KeyError(f"{table}: нет строки {key_col}={key_value!r}")
    value = rows.iloc[0][column]
    return value.item() if hasattr(value, "item") else value


def filter_rows(df, column, op, value):
    """Строки таблицы df, где column <op> value. op: '==', '!=', '>', '<', '>=', '<='."""
    ops = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
    return df[ops[op](df[column], value)]


def join(left, right, on):
    """Соединение таблиц по общей колонке on (inner join), например join(orders, products, 'product_id')."""
    return left.merge(right, on=on, how="inner")


def add_column(df, new_column, expr):
    """Новая колонка по выражению над колонками: add_column(df, 'revenue', 'qty * price')."""
    out = df.copy()
    out[new_column] = out.eval(expr)
    return out


def aggregate(df, column, how):
    """Свёртка колонки: how = 'sum' | 'mean' | 'max' | 'min' | 'count'. Пустая таблица: sum и count дают 0."""
    if how == "count":
        return int(len(df))
    if how == "sum":
        return df[column].sum().item() if len(df) else 0
    if len(df) == 0:
        raise ValueError("aggregate: таблица пуста")
    return getattr(df[column], how)().item()


def group_aggregate(df, by, column, how):
    """Свёртка по группам: таблица с колонками by и column (например, сумма выручки по клиентам)."""
    return df.groupby(by, as_index=False)[column].agg(how)


def top_by(df, column, label_column, largest=True):
    """Значение label_column в строке с наибольшим (largest=True) или наименьшим значением column."""
    idx = df[column].idxmax() if largest else df[column].idxmin()
    value = df.loc[idx, label_column]
    return value.item() if hasattr(value, "item") else value


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calc(expression):
    """Безопасный калькулятор: числа, + - * / и скобки. calc('350 - 120') -> 230."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError(f"calc: недопустимое выражение {expression!r}")
    return ev(ast.parse(str(expression), mode="eval"))


def format_answer(value):
    """Приводит ответ к требуемому формату: целые числа без точки, дробные — с двумя знаками, текст как есть."""
    if isinstance(value, (int, float)) or hasattr(value, "item"):
        x = round(float(value), 2)
        return str(int(x)) if x == int(x) else f"{x:.2f}"
    return str(value).strip()
