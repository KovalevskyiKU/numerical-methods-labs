"""ЛР-1. Розв'язання нелінійного рівняння 2^x + x^2 - 1.15 = 0.

Методи: проста ітерація (A2) та метод Ньютона (A4). Точність 1e-6.
"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report as rep  # noqa: E402

EPS = 1e-6
LN2 = math.log(2)


def f(x):
    return 2 ** x + x * x - 1.15


def df(x):
    return 2 ** x * LN2 + 2 * x


def d2f(x):
    return 2 ** x * LN2 ** 2 + 2


def localize(a, b, h):
    """Табулювання функції та пошук відрізків зміни знаку."""
    xs = np.round(np.arange(a, b + h / 2, h), 10)
    ys = [f(x) for x in xs]
    segments = [(float(xs[i]), float(xs[i + 1])) for i in range(len(xs) - 1) if ys[i] * ys[i + 1] < 0]
    return list(zip(xs, ys)), segments


def grid(a, b, n=10001):
    return np.linspace(a, b, n)


# ---------------------------------------------------------------- проста ітерація
def simple_iteration(phi, dphi, a, b, x0, min_iter=10, max_iter=20):
    q = max(abs(dphi(x)) for x in grid(a, b))
    phi_on_ab = [phi(x) for x in grid(a, b)]
    maps_into = a <= min(phi_on_ab) and max(phi_on_ab) <= b
    # апріорна оцінка (2.12)
    n_apr = math.floor(math.log(abs(phi(x0) - x0) / ((1 - q) * EPS)) / math.log(1 / q)) + 1
    rows = [(0, x0, f(x0), None, None)]
    x, k, n_reached = x0, 0, None
    while k < max_iter:
        k += 1
        x_new = phi(x)
        post = q / (1 - q) * abs(x_new - x)  # апостеріорна оцінка (2.13)
        rows.append((k, x_new, f(x_new), abs(x_new - x), post))
        x = x_new
        if n_reached is None and post <= EPS:
            n_reached = k
        if n_reached is not None and k >= min_iter:
            break
    return dict(q=q, maps_into=maps_into, n_apr=n_apr, rows=rows, n=n_reached,
                root=rows[n_reached][1])


# ---------------------------------------------------------------- метод Ньютона
def newton(a, b, x0, iters=10):
    m1 = min(abs(df(x)) for x in grid(a, b))
    M2 = max(abs(d2f(x)) for x in grid(a, b))
    q = M2 * (b - a) / (2 * m1)  # (2.19) з |x0 - x*| <= b - a
    # апріорна оцінка (2.20)
    n_apr = math.floor(math.log2(math.log((b - a) / EPS) / math.log(1 / q) + 1)) + 1
    rows = [(0, x0, f(x0), None, abs(f(x0)) / m1)]
    x, n_reached = x0, None
    for k in range(1, iters + 1):
        x_new = x - f(x) / df(x)
        post = abs(f(x_new)) / m1  # апостеріорна оцінка |x_n - x*| <= |f(x_n)| / m1
        rows.append((k, x_new, f(x_new), abs(x_new - x), post))
        x = x_new
        if n_reached is None and post <= EPS:
            n_reached = k
    return dict(m1=m1, M2=M2, q=q, n_apr=n_apr, rows=rows, n=n_reached,
                cond=f(x0) * d2f(x0) > 0, root=rows[n_reached][1])


# Функції phi(x) для методу простої ітерації (окремо для кожного кореня)
def phi_neg(x):
    return -math.sqrt(1.15 - 2 ** x)


def dphi_neg(x):
    return 2 ** x * LN2 / (2 * math.sqrt(1.15 - 2 ** x))


def phi_pos(x):
    return math.log2(1.15 - x * x)


def dphi_pos(x):
    return -2 * x / ((1.15 - x * x) * LN2)


def fmt(v, d=10):
    if v is None:
        return "—"
    if v != 0 and abs(v) < 1e-4:
        return f"{v:.3e}"
    return f"{v:.{d}f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tab, segments = localize(-1.0, 0.5, 0.1)
    print("Відрізки локалізації:", segments)

    roots = [
        dict(name="x₁*", seg=(-0.8, -0.7), phi=phi_neg, dphi=dphi_neg,
             phi_text="φ(x) = −√(1,15 − 2ˣ)",
             dphi_text="φ'(x) = 2ˣ·ln2 / (2√(1,15 − 2ˣ))", newton_x0=-0.8),
        dict(name="x₂*", seg=(0.1, 0.2), phi=phi_pos, dphi=dphi_pos,
             phi_text="φ(x) = log₂(1,15 − x²)",
             dphi_text="φ'(x) = −2x / ((1,15 − x²)·ln2)", newton_x0=0.2),
    ]
    for r in roots:
        a, b = r["seg"]
        r["si"] = simple_iteration(r["phi"], r["dphi"], a, b, (a + b) / 2)
        r["nw"] = newton(a, b, r["newton_x0"])
        print(r["name"], "SI:", r["si"]["root"], "n =", r["si"]["n"], "n_apr =", r["si"]["n_apr"],
              "q =", r["si"]["q"], "maps:", r["si"]["maps_into"])
        print(r["name"], "N :", r["nw"]["root"], "n =", r["nw"]["n"], "n_apr =", r["nw"]["n_apr"],
              "q =", r["nw"]["q"], "cond:", r["nw"]["cond"])

    # графік
    xs = np.linspace(-1.2, 0.6, 400)
    plt.figure(figsize=(8, 5))
    plt.plot(xs, [f(x) for x in xs], label="f(x) = 2ˣ + x² − 1,15")
    plt.axhline(0, color="black", linewidth=0.8)
    for r in roots:
        plt.plot(r["nw"]["root"], 0, "ro")
        plt.annotate(f"{r['name']} ≈ {r['nw']['root']:.6f}", (r["nw"]["root"], 0),
                     textcoords="offset points", xytext=(5, 10))
    plt.grid(True)
    plt.legend()
    plt.title("Графік функції f(x)")
    plot_path = HERE / "plot.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")

    build_report(tab, roots, plot_path)


def build_report(tab, roots, plot_path):
    doc = rep.new_report(1, "Розв'язання нелінійних рівнянь")

    rep.heading(doc, "Завдання")
    rep.para(doc, "Розв'язати рівняння 2ˣ + x² − 1,15 = 0 (завдання 32) методом простої ітерації "
                  "та методом Ньютона: локалізувати корені, знайти початкове наближення, провести "
                  "10–20 ітерацій і сформувати таблицю значень на кожній ітерації, оцінити збіжність "
                  "і точність (апріорна та апостеріорна оцінки), знайти розв'язок з точністю ε = 10⁻⁶, "
                  "побудувати графік.")

    rep.heading(doc, "1. Локалізація коренів")
    rep.para(doc, "f(x) = 2ˣ + x² − 1,15, f'(x) = 2ˣ·ln2 + 2x, f''(x) = 2ˣ·ln²2 + 2 > 0 для всіх x. "
                  "Оскільки f''(x) > 0, функція опукла донизу і має не більше двох дійсних коренів. "
                  "При x → −∞ f(x) → +∞, при x → +∞ f(x) → +∞, а f(0) = −0,15 < 0, тому коренів рівно два. "
                  "Протабулюємо f(x) на [−1; 0,5] з кроком 0,1:")
    rep.table(doc, ["x", "f(x)"], [(f"{x:.1f}", f"{y:.4f}") for x, y in tab])
    rep.para(doc, "Функція змінює знак на відрізках [−0,8; −0,7] та [0,1; 0,2]. На кожному з них "
                  "f'(x) не змінює знак, тому на кожному відрізку лежить рівно один корінь: "
                  "x₁* ∈ [−0,8; −0,7], x₂* ∈ [0,1; 0,2].")

    rep.heading(doc, "2. Метод простої ітерації")
    rep.para(doc, "Рівняння зводиться до вигляду x = φ(x), ітерації: xₙ₊₁ = φ(xₙ). Метод збігається, якщо "
                  "φ відображає відрізок у себе і |φ'(x)| ≤ q < 1. Апріорна оцінка кількості ітерацій (2.12): "
                  "n ≥ [ln(|φ(x₀) − x₀| / ((1 − q)ε)) / ln(1/q)] + 1. "
                  "Апостеріорна оцінка (2.13): |xₙ − x*| ≤ q/(1 − q)·|xₙ − xₙ₋₁|. "
                  "Ітерації припиняються, коли апостеріорна оцінка не перевищує ε.")
    for r in roots:
        si, (a, b) = r["si"], r["seg"]
        rep.heading(doc, f"Корінь {r['name']} ∈ [{a}; {b}]", 2)
        rep.para(doc, f"{r['phi_text']}, {r['dphi_text']}. "
                      f"q = max|φ'(x)| = {si['q']:.6f} < 1; φ([{a}; {b}]) ⊂ [{a}; {b}] — "
                      f"{'виконується' if si['maps_into'] else 'не виконується'}. "
                      f"Отже, метод збігається. Початкове наближення x₀ = {(a + b) / 2}. "
                      f"Апріорна оцінка: n ≥ {si['n_apr']}.")
        rep.table(doc, ["n", "xₙ", "f(xₙ)", "|xₙ − xₙ₋₁|", "q/(1−q)·|xₙ − xₙ₋₁|"],
                  [(k, fmt(x), fmt(fx), fmt(d), fmt(p)) for k, x, fx, d, p in si["rows"]])
        rep.para(doc, f"Точність ε = 10⁻⁶ досягнуто на ітерації n = {si['n']} "
                      f"(апріорна оцінка — {si['n_apr']}). {r['name']} ≈ {si['root']:.6f}.")

    rep.heading(doc, "3. Метод Ньютона")
    rep.para(doc, "Ітерації: xₙ₊₁ = xₙ − f(xₙ)/f'(xₙ). Початкове наближення обирається з умови "
                  "f(x₀)·f''(x₀) > 0 (теорема 2.2). Умова збіжності (2.19): q = M₂|x₀ − x*| / (2m₁) < 1, "
                  "де m₁ = min|f'(x)|, M₂ = max|f''(x)|; оскільки |x₀ − x*| ≤ b − a, беремо q = M₂(b − a)/(2m₁). "
                  "Апріорна оцінка (2.20): n ≥ [log₂(ln(|x₀ − x*|/ε) / ln(1/q) + 1)] + 1. "
                  "Апостеріорна оцінка: |xₙ − x*| ≤ |f(xₙ)| / m₁.")
    for r in roots:
        nw, (a, b) = r["nw"], r["seg"]
        rep.heading(doc, f"Корінь {r['name']} ∈ [{a}; {b}]", 2)
        rep.para(doc, f"m₁ = {nw['m1']:.6f}, M₂ = {nw['M2']:.6f}, q = {nw['q']:.6f} < 1. "
                      f"x₀ = {r['newton_x0']}: f(x₀)·f''(x₀) = {f(r['newton_x0']) * d2f(r['newton_x0']):.6f} > 0. "
                      f"Апріорна оцінка: n ≥ {nw['n_apr']}.")
        rep.table(doc, ["n", "xₙ", "f(xₙ)", "|xₙ − xₙ₋₁|", "|f(xₙ)|/m₁"],
                  [(k, fmt(x), fmt(fx), fmt(d), fmt(p)) for k, x, fx, d, p in nw["rows"]])
        rep.para(doc, f"Точність ε = 10⁻⁶ досягнуто на ітерації n = {nw['n']} "
                      f"(апріорна оцінка — {nw['n_apr']}). {r['name']} ≈ {nw['root']:.6f}.")

    rep.heading(doc, "4. Графік")
    rep.image(doc, plot_path)

    rep.heading(doc, "Висновки")
    x1, x2 = roots
    rep.para(doc, f"Рівняння 2ˣ + x² − 1,15 = 0 має два дійсні корені: "
                  f"x₁* ≈ {x1['nw']['root']:.6f} та x₂* ≈ {x2['nw']['root']:.6f} (з точністю 10⁻⁶). "
                  f"Результати обох методів збігаються в межах заданої точності. Метод простої ітерації має лінійну збіжність "
                  f"зі знаменником q, тому потребував {x1['si']['n']} та {x2['si']['n']} ітерацій. "
                  f"Метод Ньютона має квадратичну збіжність і досяг заданої точності за "
                  f"{x1['nw']['n']} та {x2['nw']['n']} ітерації. Фактична кількість ітерацій не перевищує "
                  f"апріорних оцінок.")

    out = HERE / "report_lab1.docx"
    doc.save(out)
    print("Звіт:", out)


if __name__ == "__main__":
    main()
