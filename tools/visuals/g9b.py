# -*- coding: utf-8 -*-
"""Рисунки группы 9b (LLM): квантизация и инференс с KV-кэшем (SVG-схемы)."""

from xml.sax.saxutils import escape as _esc


# ---------------------------------------------------------------- SVG-помощники
def svg(pre, w, h, label, *parts):
    defs = (f'<defs><marker id="{pre}-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0 L10,5 L0,10 z"/>'
            f'</marker></defs>')
    body = "".join(parts).replace("#@a", f"#{pre}-a")
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="{_esc(label)}">{defs}{body}</svg>')


def T(x, y, s, cls="", a="middle", fs=None):
    at = f' class="{cls}"' if cls else ""
    if a:
        at += f' text-anchor="{a}"'
    if fs:
        at += f' style="font-size:{fs}px"'
    return f'<text x="{x}" y="{y}"{at}>{_esc(s)}</text>'


def B(x, y, w, h, c, lines, fs=None, rx=6, cls=""):
    if isinstance(lines, str):
        lines = [lines]
    out = f'<rect class="{c}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/>'
    n = len(lines)
    y0 = y + h / 2 - (n - 1) * 7.5 + 4
    for i, s in enumerate(lines):
        out += T(x + w / 2, round(y0 + 15 * i, 1), s, cls, fs=fs)
    return out


def A(x1, y1, x2, y2, cls="ln", dash=False, both=False):
    d = ' stroke-dasharray="4 3"' if dash else ""
    st = ' marker-start="url(#@a)"' if both else ""
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"{d}{st} marker-end="url(#@a)"/>'


def L(x1, y1, x2, y2, cls="ln", dash=False):
    d = ' stroke-dasharray="4 3"' if dash else ""
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"{d}/>'


def PA(d, cls="ln", arrow=True, dash=False):
    m = ' marker-end="url(#@a)"' if arrow else ""
    ds = ' stroke-dasharray="4 3"' if dash else ""
    return f'<path class="{cls}" d="{d}" fill="none"{ds}{m}/>'


def C(cx, cy, r, cls, s=None, tcls=""):
    out = f'<circle class="{cls}" cx="{cx}" cy="{cy}" r="{r}"/>'
    if s:
        out += T(cx, cy + 4, s, tcls)
    return out


def R(x, y, w, h, cls, rx=0):
    return f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/>'


def poly(pts, cls="ln"):
    return f'<polyline class="{cls}" fill="none" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'


# ---------------------------------------------------------------- llm_quantization
def _sym_map():
    parts = [T(10, 14, "float (fp16)", "mut", a="start", fs=10), L(30, 50, 310, 50)]
    for x, s in [(30, "−m"), (170, "0"), (310, "+m")]:
        parts += [L(x, 44, x, 56), T(x, 72, s, fs=11)]
        parts.append(A(x, 78, x, 118, "s1", dash=True))
    parts += [T(178, 102, "q = round(x / s)", "t1", a="start", fs=10),
              L(30, 130, 310, 130)]
    for x in range(30, 311, 10):
        parts.append(L(x, 126, x, 134, "s6"))
    for x, s in [(30, "−127"), (170, "0"), (310, "127")]:
        parts += [L(x, 124, x, 136), T(x, 152, s, fs=11)]
    parts += [T(10, 168, "сетка int8: 255 уровней, −127…127", "mut", a="start", fs=10),
              T(10, 186, "s = m / 127,   x̂ = s · q", fs=12, a="start"),
              T(10, 200, "ошибка округления не больше s / 2", "mut", a="start", fs=10),
              T(10, 215, "m = max |x| по тензору, каналу или группе", "mut", a="start", fs=10)]
    return svg("lq-s", 340, 226, "Симметричная квантизация int8", *parts)


LQ_SYM = _sym_map()


def _outlier():
    parts = []
    for y, title, lo, hi, dots, out in [
        (56, "без выброса: max |x| = 1.5", "−1.5", "1.5", [150, 160, 166, 170, 174, 180, 190], False),
        (152, "с выбросом: max |x| = 60", "−60", "60", [166, 170, 174], True),
    ]:
        parts += [T(10, y - 30, title, "mut", a="start", fs=10), L(30, y, 310, y)]
        for x in range(30, 311, 20):
            parts.append(L(x, y - 5, x, y + 5, "s6"))
        parts += [T(30, y + 20, lo, fs=10), T(170, y + 20, "0", fs=10), T(310, y + 20, hi, fs=10)]
        for x in dots:
            parts.append(C(x, y - 10, 3, "t1"))
        if out:
            parts.append(C(310, y - 10, 4, "t4"))
    parts += [T(10, 106, "значения различимы: шаг мал", "t2", a="start", fs=10),
              T(10, 202, "почти всё попало в один уровень: ● выброс", "t4", a="start", fs=10),
              T(10, 218, "задал масштаб, остальным не осталось уровней", "mut", a="start", fs=10)]
    return svg("lq-o", 340, 230, "Один выброс растягивает шаг квантизации", *parts)


LQ_OUTLIER = _outlier()


def _granularity():
    row_cls = ["c1", "c2", "c3", "c5"]
    grp_cls = ["c1", "c2", "c3", "c5", "c6", "c1", "c2", "c3"]
    titles = ["по тензору", "по каналу", "по группам"]
    counts = ["1 scale", "4 scale", "8 scale"]
    parts = []
    for p, x0 in enumerate([10, 125, 240]):
        parts.append(T(x0 + 40, 30, titles[p], fs=11))
        for r in range(4):
            for c in range(4):
                cls = "c1" if p == 0 else (row_cls[r] if p == 1 else grp_cls[r * 2 + c // 2])
                parts.append(R(x0 + 20 * c, 40 + 20 * r, 20, 20, cls))
        parts += [C(x0 + 30, 50, 4, "t4"), T(x0 + 40, 140, counts[p], "mut", fs=10)]
    parts += [T(10, 170, "● выброс: портит scale только своего блока", "t4", a="start", fs=10),
              T(10, 186, "мельче блок: точнее, но больше scale в памяти", "mut", a="start", fs=10)]
    return svg("lq-g", 340, 196, "Гранулярность масштаба", *parts)


LQ_GRAN = _granularity()


# ---------------------------------------------------------------- llm_inference_kv_cache
LK_PHASES = svg(
    "lk-p", 340, 244, "Prefill и decode",
    T(10, 14, "PREFILL: весь промпт сразу (вычисления)", "mut", a="start", fs=10),
    B(10, 22, 80, 40, "c6", ["Промпт", "n токенов"], fs=10),
    B(110, 22, 100, 40, "c1", ["Один проход", "параллельно"], fs=10),
    B(230, 22, 100, 40, "c3", ["KV-кэш", "n записей"], fs=10),
    A(90, 42, 110, 42), A(210, 42, 230, 42),
    T(10, 92, "DECODE: по токену за шаг (память)", "mut", a="start", fs=10),
    B(10, 100, 80, 40, "c6", ["Последний", "токен"], fs=10),
    B(110, 100, 100, 40, "c1", ["Слои:", "внимание к кэшу"], fs=10),
    B(230, 100, 100, 40, "c3", ["KV-кэш", "+1 запись"], fs=10),
    A(90, 120, 110, 120), A(210, 120, 230, 120, both=True),
    B(110, 168, 100, 36, "c2", ["Новый токен"], fs=10),
    A(160, 140, 160, 168),
    PA("M110,186 H50 V142"),
    T(58, 182, "повтор", "mut", a="start", fs=9),
    T(10, 226, "каждый шаг читает все веса и весь KV-кэш", "mut", a="start", fs=10),
)


def _kv_chart():
    x0, y0, w, h, gmax, tmax = 50, 170, 270, 150, 5.0, 8192
    px = lambda t: round(x0 + t / tmax * w, 1)
    py = lambda g: round(y0 - g / gmax * h, 1)
    per_head = 2 * 32 * 128 * 2                     # байт на токен на одну голову K/V (все слои, fp16)
    mha = lambda t: per_head * 32 * t / 1e9
    gqa = lambda t: per_head * 8 * t / 1e9
    parts = [L(x0, 20, x0, y0), L(x0, y0, x0 + w, y0), T(x0, 12, "ГБ на запрос", "mut", a="start", fs=10)]
    for g in range(0, 6):
        parts += [L(x0 - 3, py(g), x0, py(g)), T(x0 - 6, py(g) + 3, str(g), "mut", a="end", fs=9)]
    for t, s in [(0, "0"), (2048, "2k"), (4096, "4k"), (6144, "6k"), (8192, "8k")]:
        parts += [L(px(t), y0, px(t), y0 + 3), T(px(t), y0 + 15, s, "mut", fs=9)]
    parts += [poly([(px(0), py(0)), (px(8192), py(mha(8192)))], "ln s1"),
              poly([(px(0), py(0)), (px(8192), py(gqa(8192)))], "ln s3"),
              C(px(4096), py(mha(4096)), 4, "t1"), C(px(4096), py(gqa(4096)), 4, "t3"),
              T(px(4096) - 8, py(mha(4096)) - 8, "32 головы: 2.15 ГБ", "t1", a="end", fs=10),
              T(px(4096) + 6, py(gqa(4096)) + 11, "GQA, 8 голов: 0.54 ГБ", "t3", a="start", fs=10),
              T(x0 + w / 2, y0 + 32, "длина последовательности T, токенов", "mut", fs=10),
              T(10, 222, "линейный рост: 32 слоя, d_head = 128, fp16", "mut", a="start", fs=10)]
    return svg("lk-c", 340, 232, "Размер KV-кэша одного запроса", *parts)


LK_SIZE = _kv_chart()


def _batching():
    x0, step, rh = 60, 12, 18
    col = {"A": "c1", "B": "c2", "C": "c3", "D": "c5", "E": "c6", "F": "c4"}
    stat = [("A", 0, 3, 0), ("B", 0, 9, 1), ("C", 0, 4, 2), ("D", 9, 12, 0), ("E", 9, 2, 1), ("F", 9, 6, 2)]
    cont = [("A", 0, 3, 0), ("D", 3, 12, 0), ("B", 0, 9, 1), ("C", 0, 4, 2), ("E", 4, 2, 2), ("F", 6, 6, 2)]
    parts = []
    for ytop, title, bars in [(22, "СТАТИЧЕСКИЙ БАТЧИНГ: ждём самый длинный", stat),
                              (112, "CONTINUOUS: слот освободился, сразу новый", cont)]:
        parts.append(T(10, ytop - 8, title, "mut", a="start", fs=10))
        for r in range(3):
            parts.append(T(x0 - 6, ytop + r * (rh + 4) + 13, f"слот {r + 1}", "mut", a="end", fs=9))
        for name, s, n, r in bars:
            y = ytop + r * (rh + 4)
            parts.append(R(x0 + step * s, y, step * n, rh, col[name], 3))
            parts.append(T(x0 + step * (s + n / 2), y + 13, name, fs=10))
    parts += [L(x0 + step * 21, 108, x0 + step * 21, 178, "s6", dash=True),
              L(x0 + step * 15, 108, x0 + step * 15, 178, "s4", dash=True),
              T(x0 + step * 21, 190, "21 шаг", "mut", a="end", fs=10),
              T(x0 + step * 15, 190, "15 шагов", "t4", a="end", fs=10),
              T(x0, 208, "шаги decode →", "mut", a="start", fs=10),
              T(10, 226, "шесть запросов длиной 3, 9, 4, 12, 2, 6; три слота", "mut", a="start", fs=10)]
    return svg("lk-b", 340, 236, "Статический и continuous batching", *parts)


LK_BATCH = _batching()


VISUALS = {
    "llm_quantization": [
        {"title": "Симметричная квантизация int8", "svg": LQ_SYM,
         "caption": "Диапазон [−m, m] линейно отображается на целые −127…127; нуль остаётся нулём. Восстановленное значение "
                    "x̂ = s · q отличается от исходного не более чем на s / 2."},
        {"title": "Выброс растягивает шаг", "svg": LQ_OUTLIER,
         "caption": "Число уровней фиксировано. Если max |x| задаёт один выброс, шаг становится крупным, и обычные значения "
                    "сливаются в один-два уровня. Поэтому масштаб считают по каналам и группам, а выбросы обрабатывают отдельно."},
        {"title": "Тензор, канал, группа", "svg": LQ_GRAN,
         "caption": "Цвет — общий масштаб. Один scale на матрицу проще, но выброс портит всю матрицу; на строку или на группу "
                    "из 64–128 весов точнее, ценой хранения дополнительных масштабов."},
    ],
    "llm_inference_kv_cache": [
        {"title": "Prefill и decode", "svg": LK_PHASES,
         "caption": "Prefill обрабатывает промпт параллельно и заполняет KV-кэш. Decode добавляет по одному токену, на каждом шаге "
                    "читая все веса и накопленный кэш, поэтому упирается в пропускную способность памяти."},
        {"title": "Размер KV-кэша", "svg": LK_SIZE,
         "caption": "Размер = 2 · слои · головы K/V · d_head · длина · байты. Кэш растёт линейно по длине; у GQA голов K/V меньше, "
                    "и кэш меньше во столько же раз (здесь в 4)."},
        {"title": "Continuous batching", "svg": LK_BATCH,
         "caption": "Те же шесть запросов: при статическом батчинге короткие ждут самого длинного, при continuous освободившийся "
                    "слот сразу занимает следующий запрос, и всё заканчивается за 15 шагов вместо 21."},
    ],
}
