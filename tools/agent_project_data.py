# -*- coding: utf-8 -*-
"""
Данные и тексты мини-проекта «Собери своего агента» (путь 5, ИИ-агенты).
Подключается из generate_projects.py: данные, tools_api.py, README и эталонный solution.py.

Мини-«база»: customers.csv, products.csv, orders.csv. Вопросы создаются шаблонами 11 типов
с фиксированным seed; эталонный ответ считается здесь напрямую в pandas (независимо от tools_api.py).
"""

import numpy as np
import pandas as pd

CITIES = ["Москва", "Казань", "Самара", "Омск", "Тверь", "Уфа"]
FIRST_M = ["Иван", "Пётр", "Алексей", "Дмитрий", "Сергей", "Олег", "Максим", "Артём", "Никита", "Роман"]
FIRST_F = ["Анна", "Мария", "Елена", "Ольга", "Наталья", "Ирина", "Татьяна", "Юлия", "Светлана", "Виктория"]
LAST = [("Иванов", "Иванова"), ("Петров", "Петрова"), ("Сидоров", "Сидорова"), ("Смирнов", "Смирнова"),
        ("Кузнецов", "Кузнецова"), ("Попов", "Попова"), ("Волков", "Волкова"), ("Соколов", "Соколова"),
        ("Лебедев", "Лебедева"), ("Новиков", "Новикова"), ("Морозов", "Морозова"), ("Фёдоров", "Фёдорова")]
CATALOG = {
    "Электроника": ["Наушники", "Клавиатура", "Мышь", "Монитор", "Веб-камера"],
    "Книги": ["Роман", "Справочник", "Учебник", "Комикс", "Атлас"],
    "Дом": ["Лампа", "Плед", "Чайник", "Кружка", "Часы"],
    "Спорт": ["Мяч", "Гантели", "Скакалка", "Коврик", "Рюкзак"],
}


def make_db(rng):
    names = set()
    while len(names) < 40:
        if rng.random() < 0.5:
            names.add(f"{rng.choice(FIRST_M)} {LAST[rng.integers(len(LAST))][0]}")
        else:
            names.add(f"{rng.choice(FIRST_F)} {LAST[rng.integers(len(LAST))][1]}")
    names = sorted(names)
    rng.shuffle(names)
    customers = pd.DataFrame({"customer_id": np.arange(1, 41), "name": names,
                              "city": rng.choice(CITIES, 40), "segment": rng.choice(["retail", "business"], 40, p=[0.7, 0.3])})
    rows = [(c, p) for c, ps in CATALOG.items() for p in ps]
    prices = rng.choice(np.arange(5, 60), len(rows), replace=False) * 10        # цены различны: максимумы однозначны
    products = pd.DataFrame({"product_id": np.arange(1, len(rows) + 1), "name": [p for _, p in rows],
                             "category": [c for c, _ in rows], "price": prices})
    n = 320
    orders = pd.DataFrame({"order_id": np.arange(1001, 1001 + n), "customer_id": rng.integers(1, 41, n),
                           "product_id": rng.integers(1, len(rows) + 1, n), "qty": rng.integers(1, 6, n),
                           "status": rng.choice(["paid", "returned"], n, p=[0.85, 0.15])})
    return customers, products, orders


def fmt_num(x):
    x = round(float(x), 2)
    return str(int(x)) if x == int(x) else f"{x:.2f}"


def agent_data(rng):
    customers, products, orders = make_db(rng)
    paid = orders[orders.status == "paid"].merge(products, on="product_id")
    paid["revenue"] = paid.qty * paid.price
    paid = paid.merge(customers, on="customer_id", suffixes=("", "_c"))

    def pick(seq):
        return seq[rng.integers(len(seq))]

    def q_city():
        c = customers.iloc[rng.integers(40)]
        q = pick([f"В каком городе живёт клиент {c['name']}?", f"Укажите город клиента {c['name']}."])
        return q, c["city"], f"lookup(customers, name='{c['name']}') → city"

    def q_price():
        p = products.iloc[rng.integers(len(products))]
        q = pick([f"Сколько стоит товар «{p['name']}»?", f"Какая цена у товара «{p['name']}»?"])
        return q, fmt_num(p["price"]), f"lookup(products, name='{p['name']}') → price"

    def q_units():
        p = products.iloc[rng.integers(len(products))]
        a = paid.loc[paid.product_id == p["product_id"], "qty"].sum()
        return (f"Сколько единиц товара «{p['name']}» куплено в оплаченных заказах?", fmt_num(a),
                f"lookup(products, name='{p['name']}') → product_id; filter(orders, product_id, status=paid); sum(qty)")

    def q_revenue():
        c = pick(list(CATALOG))
        a = paid.loc[paid.category == c, "revenue"].sum()
        return (f"Какова выручка по категории «{c}» (только оплаченные заказы)?", fmt_num(a),
                f"filter(products, category='{c}'); join(orders paid); revenue=qty*price; sum")

    def q_avg():
        c = pick(list(CATALOG))
        return (f"Какова средняя цена товаров категории «{c}»?", fmt_num(products.loc[products.category == c, "price"].mean()),
                f"filter(products, category='{c}'); mean(price)")

    def q_max():
        c = pick(list(CATALOG))
        sub = products[products.category == c]
        q = pick([f"Какой товар самый дорогой в категории «{c}»?", f"Назовите самый дорогой товар категории «{c}»."])
        return q, sub.loc[sub.price.idxmax(), "name"], f"filter(products, category='{c}'); top_by(price)"

    def q_top_in_city():
        city = pick(CITIES)
        cat = pick(list(CATALOG)) if rng.random() < 0.5 else None
        sub = paid[(paid.city == city) & ((paid.category == cat) if cat else True)]
        sums = sub.groupby("name_c").revenue.sum().sort_values(ascending=False)
        if len(sums) < 2 or sums.iloc[0] == sums.iloc[1]:
            return None
        if cat is None:
            return (f"Какой клиент из города {city} потратил больше всех на оплаченные заказы?", sums.index[0],
                    f"filter(customers, city='{city}'); join orders+products; group sum(revenue) by name; top_by")
        return (f"Какой клиент из города {city} потратил больше всех на оплаченные заказы категории «{cat}»?", sums.index[0],
                f"filter(customers, city='{city}'); join orders+products; filter(category='{cat}'); group sum(revenue) by name; top_by")

    def q_spend():
        c = customers.iloc[rng.integers(40)]
        a = paid.loc[paid.customer_id == c["customer_id"], "revenue"].sum()
        return (f"Сколько всего потратил клиент {c['name']} на оплаченные заказы?", fmt_num(a),
                f"lookup(customers, name='{c['name']}') → customer_id; filter(orders paid); join products; sum(qty*price)")

    def q_order_city():
        o = orders.iloc[rng.integers(len(orders))]
        city = customers.loc[customers.customer_id == o["customer_id"], "city"].iloc[0]
        q = pick([f"В каком городе живёт покупатель, оформивший заказ №{o['order_id']}?",
                  f"Из какого города клиент, сделавший заказ №{o['order_id']}?"])
        return q, city, f"lookup(orders, order_id={o['order_id']}) → customer_id; lookup(customers) → city"

    def q_returned():
        c = customers.iloc[rng.integers(40)]
        a = ((orders.customer_id == c["customer_id"]) & (orders.status == "returned")).sum()
        return (f"Сколько возвращённых заказов у клиента {c['name']}?", fmt_num(a),
                f"lookup(customers, name='{c['name']}') → customer_id; filter(orders, status=returned); count")

    def q_diff():
        c = pick(list(CATALOG))
        s = products.loc[products.category == c, "price"]
        return (f"На сколько самый дорогой товар категории «{c}» дороже самого дешёвого?", fmt_num(s.max() - s.min()),
                f"filter(products, category='{c}'); max(price); min(price); calc(max - min)")

    makers = [q_city, q_price, q_units, q_revenue, q_avg, q_max, q_top_in_city, q_spend, q_order_city, q_returned, q_diff]
    weights = np.array([1, 1, 1.3, 1.2, 0.7, 0.8, 1.2, 1.5, 1.2, 1.1, 0.6])
    # Дедупликация по цепочке steps: она однозначно задаёт пару «тип вопроса + сущность», поэтому две формулировки
    # одного и того же вопроса (перефразировка) не могут оказаться одна в train, а другая в test.
    items, seen = [], set()
    for _ in range(100000):
        if len(items) == 180:
            break
        k = rng.choice(len(makers), p=weights / weights.sum())
        r = makers[k]()
        if r is None or r[2] in seen:
            continue
        seen.add(r[2])
        items.append((*r, k))
    df = pd.DataFrame(items, columns=["question", "answer", "steps", "kind"])
    # Разбиение 120/60 по типам вопросов (треть каждого типа — в test, остатки — по наибольшей дробной части),
    # чтобы типы с малым числом сущностей (4 категории) были и в train, и в test.
    counts = df.kind.value_counts().sort_index()
    quota = (counts // 3).astype(int)
    for k in (counts % 3).sort_values(ascending=False, kind="stable").index[:60 - int(quota.sum())]:
        quota[k] += 1
    in_test = np.zeros(len(df), dtype=bool)
    for k, n in quota.items():
        in_test[rng.permutation(np.flatnonzero(df.kind.to_numpy() == k))[:n]] = True
    df = pd.concat([df[~in_test], df[in_test]], ignore_index=True).drop(columns="kind")
    df.insert(0, "id", np.arange(1, len(df) + 1))
    # steps — эталонная цепочка инструментов: это подсказка, она остаётся только в train
    train, test = df.iloc[:120].copy(), df.iloc[120:].drop(columns="steps")
    extra = {"customers.csv": customers, "products.csv": products, "orders.csv": orders, "tools_api.py": TOOLS_API}
    return train, test, extra


def baseline_agent(train, test):
    return np.array([train["answer"].mode().iloc[0]] * len(test))      # «отвечаем самым частым ответом»


TOOLS_API = '''# -*- coding: utf-8 -*-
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
'''

BRIEF = """
    Соберите **агента** — программу, которая отвечает на вопросы по небольшой базе (клиенты, товары, заказы), не зная ответа заранее:
    она разбирает вопрос, выбирает инструмент, вызывает его, смотрит на результат («наблюдение») и либо вызывает следующий
    инструмент, либо отвечает. Это тот же цикл **ReAct**, что у LLM-агентов, но в учебной версии **без языковой модели**:
    «мозг» агента — ваши детерминированные правила, а «руки» — готовые инструменты из `tools_api.py`.
    Так видно всю механику агента: цикл, инструменты, цепочки шагов, формат ответа и метрику качества.

    ## Данные

    - `customers.csv` — клиенты: `customer_id, name, city, segment` (40 строк, имена уникальны).
    - `products.csv` — товары: `product_id, name, category, price` (20 товаров в 4 категориях, цены различны).
    - `orders.csv` — заказы: `order_id, customer_id, product_id, qty, status` (320 строк; `status` — `paid` или `returned`).
    - `train.csv` — 120 вопросов: `id, question, answer, steps`. В `steps` — эталонная цепочка вызовов инструментов:
      это **примеры для вас**, смотрите, как вопрос разбирается на шаги.
    - `test.csv` — 60 вопросов без ответов: `id, question`. Вопросы тех же типов, но пара «тип вопроса + сущность»
      в `test` всегда новая: ни один тестовый вопрос не повторяет и не перефразирует вопрос из `train`.
    - `tools_api.py` — инструменты агента (менять не нужно).

    ## Инструменты (`tools_api.py`)

    | Функция | Что делает |
    |---|---|
    | `get_table(name)` | таблица `customers` / `products` / `orders` целиком |
    | `lookup(table, key_col, key_value, column)` | значение колонки в строке, где `key_col == key_value`; `table` — имя таблицы (строка), нет строки — `KeyError` |
    | `filter_rows(df, column, op, value)` | строки, где `column op value`; `op` — `==`, `!=`, `>`, `<`, `>=`, `<=` |
    | `join(left, right, on)` | соединение двух таблиц по колонке |
    | `add_column(df, new, expr)` | новая колонка по выражению, например `'qty * price'` |
    | `aggregate(df, column, how)` | `sum`, `mean`, `max`, `min`, `count` по колонке (пустая таблица: `sum` и `count` дают 0, остальные — `ValueError`) |
    | `group_aggregate(df, by, column, how)` | то же по группам (сумма выручки по клиентам) |
    | `top_by(df, column, label_column, largest=True)` | значение `label_column` в строке с максимумом (минимумом) `column` |
    | `calc(expression)` | безопасный калькулятор: `+ - * /` и скобки |
    | `format_answer(value)` | приводит ответ к нужному формату |

    Соглашения: **выручка** и «сколько потратил» считаются только по заказам со `status == "paid"` как `qty * price`;
    «возвращённые заказы» — `status == "returned"`.

    ## Шаги (Путь 5 целиком)

    1. **Изучите вопросы**: сгруппируйте `train.csv` по типам (поиск значения, сумма по фильтру, максимум, двухшаговые
       «найди клиента → посчитай его заказы» и т. д.). Типов около одиннадцати; прочитайте колонку `steps`.
    2. **Каркас агента**: функция `run_agent(question)`, внутри — цикл «мысль → действие (вызов инструмента) → наблюдение → ответ».
       Ведите **трассу** (список шагов): она нужна для отладки и для оценки агентов.
    3. **Разбор вопроса**: для каждого типа — шаблон (регулярное выражение), который достаёт имя, товар, категорию, город или номер заказа.
       Часть вопросов сформулирована двумя способами — учтите оба.
    4. **Цепочки инструментов**: реализуйте обработчик каждого типа. В двухшаговых вопросах результат первого вызова
       (например, `customer_id`) становится аргументом второго.
    5. **Обработка ошибок и безопасность**: что делает агент, если инструмент выбросил `KeyError` или вопрос не подошёл ни под один шаблон?
       Не падайте на всём файле — верните пустой ответ и посмотрите, на скольких вопросах агент «сдался».
    6. **Оценка**: прогоните агента по `train.csv`, посчитайте accuracy и разберите ошибки по типам (так оценивают реальных агентов).
       Только затем прогоните `test.csv` и сдайте.

    ## Формат ответа

    `my_predictions.csv` с колонками `id, answer` — ответ агента на каждый вопрос из `test.csv`.
    Метрика — **accuracy по точному совпадению**. Формат ответа строгий:

    - текст (город, имя клиента, товар) — как в таблицах, без кавычек и лишних пробелов;
    - целые числа — без точки (`1250`), дробные — округлённые до двух знаков (`312.50`); `format_answer` делает это за вас
      (при проверке числа сравниваются как числа: `312.5` и `312.50` равны);
    - без единиц измерения и пояснений: только значение.

    ## Подсказки

    - Начните с самых простых типов (город клиента, цена товара) и добавляйте по одному типу, проверяя accuracy на train.
    - Удобная структура: список пар «шаблон → обработчик» и `re.fullmatch`; обработчики вызывают инструменты через функцию, которая пишет трассу.
    - Самый частый ответ в train даёт accuracy около 0.10 — это и есть бейзлайн. Агент, разобравший все типы, ошибается редко.
    - Двухшаговые вопросы: `lookup` → `filter_rows` → `join` → `add_column('revenue', 'qty * price')` → `aggregate`.
    - Не нашлось — не угадывайте: честный пропуск лучше выдуманного ответа (так себя ведут надёжные агенты).
"""

SOLUTION = r"""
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
"""
