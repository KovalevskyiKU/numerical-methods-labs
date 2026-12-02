"""ЛР-3. Інтерполювання функції f(x) = 2^x + x^2 - 1.15 (з ЛР-1) на [-1; 1].

Інтерполяційні многочлени Лагранжа та Ньютона, природний кубічний сплайн дефекту 1,
для n = 8 та n = 16.
"""
import sys
from pathlib import Path

import numpy as np
import numpy.polynomial.polynomial as P
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report as rep  # noqa: E402

A, B = -1.0, 1.0


def f(x):
    return 2 ** x + x * x - 1.15


def nodes(n):
    h = (B - A) / n
    xs = np.array([A + i * h for i in range(n + 1)])
    return xs, f(xs), h


# ---------------------------------------------------------------- Лагранж
def lagrange(xs, ys, x):
    total = 0.0
    for i in range(len(xs)):
        li = 1.0
        for j in range(len(xs)):
            if j != i:
                li *= (x - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * li
    return total


def lagrange_coeffs(xs, ys):
    """Коефіцієнти L_n(x) у вигляді Σ a_k x^k."""
    coeffs = np.zeros(1)
    for i in range(len(xs)):
        li = np.array([1.0])
        for j in range(len(xs)):
            if j != i:
                li = P.polymul(li, np.array([-xs[j], 1.0]) / (xs[i] - xs[j]))
        coeffs = P.polyadd(coeffs, ys[i] * li)
    return coeffs


# ---------------------------------------------------------------- Ньютон
def divided_differences(xs, ys):
    """Повертає f(x0), f(x0;x1), ..., f(x0;...;xn)."""
    n = len(xs)
    table = list(ys)
    coef = [table[0]]
    for k in range(1, n):
        table = [(table[i + 1] - table[i]) / (xs[i + k] - xs[i]) for i in range(n - k)]
        coef.append(table[0])
    return np.array(coef)


def newton(xs, coef, x):
    result = coef[-1]
    for k in range(len(coef) - 2, -1, -1):
        result = result * (x - xs[k]) + coef[k]
    return result


def newton_coeffs(xs, coef):
    poly = np.array([coef[-1]])
    for k in range(len(coef) - 2, -1, -1):
        poly = P.polyadd(P.polymul(poly, np.array([-xs[k], 1.0])), np.array([coef[k]]))
    return poly


# ---------------------------------------------------------------- природний кубічний сплайн
def tridiagonal(a, c, b, rhs):
    """Метод прогонки для a_i y_{i-1} + c_i y_i + b_i y_{i+1} = rhs_i."""
    n = len(rhs)
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[0], beta[0] = -b[0] / c[0], rhs[0] / c[0]
    for i in range(1, n):
        z = c[i] + a[i] * alpha[i - 1]
        alpha[i] = -b[i] / z
        beta[i] = (rhs[i] - a[i] * beta[i - 1]) / z
    y = np.zeros(n)
    y[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        y[i] = alpha[i] * y[i + 1] + beta[i]
    return y


def natural_spline(xs, ys, h):
    """S(x) = a_i + b_i(x - x_i) + c_i/2 (x - x_i)^2 + d_i/6 (x - x_i)^3 на [x_{i-1}; x_i].

    c_i = S''(x_i); природні умови c_0 = c_n = 0.
    """
    n = len(xs) - 1
    m = n - 1
    rhs = np.array([6 * (ys[i + 1] - 2 * ys[i] + ys[i - 1]) / h ** 2 for i in range(1, n)])
    c_inner = tridiagonal(np.full(m, 1.0), np.full(m, 4.0), np.full(m, 1.0), rhs)
    c = np.concatenate(([0.0], c_inner, [0.0]))
    a = ys.copy()
    d = np.array([0.0] + [(c[i] - c[i - 1]) / h for i in range(1, n + 1)])
    bcoef = np.array([0.0] + [(ys[i] - ys[i - 1]) / h + h * (2 * c[i] + c[i - 1]) / 6
                              for i in range(1, n + 1)])
    return a, bcoef, c, d


def spline_eval(xs, coeffs, x):
    a, b, c, d = coeffs
    i = int(np.clip(np.searchsorted(xs, x), 1, len(xs) - 1))
    t = x - xs[i]
    return a[i] + b[i] * t + c[i] / 2 * t ** 2 + d[i] / 6 * t ** 3


def poly_str(coeffs, digits=6):
    parts = []
    for k, v in enumerate(coeffs):
        if v == 0:
            continue
        sign = "−" if v < 0 else "+"
        term = f"{abs(v):.{digits}e}" + ("" if k == 0 else "x" if k == 1 else f"x^{k}")
        parts.append(f"{sign} {term}")
    s = " ".join(parts)
    return s[2:] if s.startswith("+ ") else "−" + s[2:]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    doc = rep.new_report(3, "Інтерполювання")
    rep.heading(doc, "Завдання")
    rep.para(doc, "Для функції f(x) = 2ˣ + x² − 1,15 (варіант з ЛР-1) на відрізку [−1; 1] згенерувати "
                  "систему точок xᵢ = x₀ + ih, yᵢ = f(xᵢ), i = 0..n, і на її основі побудувати "
                  "інтерполяційний многочлен Лагранжа, інтерполяційний многочлен Ньютона та природний "
                  "кубічний сплайн дефекту 1 для n = 8 та n = 16; побудувати графіки і порівняти результати.")

    rep.heading(doc, "Теоретичні відомості")
    rep.para(doc, "Многочлен Лагранжа: Lₙ(x) = Σᵢ yᵢ · Πⱼ≠ᵢ (x − xⱼ)/(xᵢ − xⱼ).")
    rep.para(doc, "Многочлен Ньютона: Nₙ(x) = f(x₀) + f(x₀;x₁)(x − x₀) + … + f(x₀;…;xₙ)(x − x₀)…(x − xₙ₋₁), "
                  "де f(xᵢ;…;xᵢ₊ₖ) — розділені різниці k-го порядку.")
    rep.para(doc, "Природний кубічний сплайн дефекту 1: на кожному відрізку [xᵢ₋₁; xᵢ] "
                  "S(x) = aᵢ + bᵢ(x − xᵢ) + cᵢ/2·(x − xᵢ)² + dᵢ/6·(x − xᵢ)³, S ∈ C²[a; b]. "
                  "Коефіцієнти cᵢ = S''(xᵢ) знаходяться з тридіагональної системи "
                  "cᵢ₋₁ + 4cᵢ + cᵢ₊₁ = 6(yᵢ₊₁ − 2yᵢ + yᵢ₋₁)/h², i = 1..n−1, c₀ = cₙ = 0 (методом прогонки); "
                  "aᵢ = yᵢ, dᵢ = (cᵢ − cᵢ₋₁)/h, bᵢ = (yᵢ − yᵢ₋₁)/h + h(2cᵢ + cᵢ₋₁)/6.")

    fine = np.linspace(A, B, 2001)
    f_fine = f(fine)
    summary = []
    for n in (8, 16):
        xs, ys, h = nodes(n)
        L_vals = np.array([lagrange(xs, ys, x) for x in fine])
        dd = divided_differences(xs, ys)
        N_vals = np.array([newton(xs, dd, x) for x in fine])
        sp = natural_spline(xs, ys, h)
        S_vals = np.array([spline_eval(xs, sp, x) for x in fine])
        errs = [np.max(np.abs(v - f_fine)) for v in (L_vals, N_vals, S_vals)]
        summary.append((n, *errs))
        print(f"n={n}: max|f-L|={errs[0]:.3e} max|f-N|={errs[1]:.3e} max|f-S|={errs[2]:.3e}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.plot(fine, f_fine, "k", linewidth=3, alpha=0.3, label="f(x)")
        ax1.plot(fine, L_vals, "b-", label="Лагранж")
        ax1.plot(fine, N_vals, "g--", label="Ньютон")
        ax1.plot(fine, S_vals, "r:", label="Сплайн")
        ax1.plot(xs, ys, "ko", markersize=4, label="вузли")
        ax1.set_title(f"Інтерполяція, n = {n}")
        ax1.grid(True)
        ax1.legend()
        ax2.semilogy(fine, np.abs(L_vals - f_fine) + 1e-18, "b-", label="|f − Lₙ|")
        ax2.semilogy(fine, np.abs(N_vals - f_fine) + 1e-18, "g--", label="|f − Nₙ|")
        ax2.semilogy(fine, np.abs(S_vals - f_fine) + 1e-18, "r:", label="|f − S|")
        ax2.set_ylim(1e-17, 1e-1)
        ax2.set_title(f"Похибка, n = {n}")
        ax2.grid(True)
        ax2.legend()
        plot_path = HERE / f"plot_n{n}.png"
        fig.savefig(plot_path, dpi=130, bbox_inches="tight")
        plt.close(fig)

        rep.heading(doc, f"Випадок n = {n}")
        rep.para(doc, f"h = (1 − (−1))/{n} = {h:g}. Вузли інтерполяції:")
        rep.table(doc, ["i", "xᵢ", "yᵢ = f(xᵢ)", f"f(x₀;…;xᵢ)"],
                  [(i, f"{xs[i]:.4f}", f"{ys[i]:.10f}", f"{dd[i]:.10e}") for i in range(n + 1)])
        lc, nc = lagrange_coeffs(xs, ys), newton_coeffs(xs, dd)
        rep.para(doc, f"Многочлен Лагранжа L{n}(x) після зведення подібних:")
        rep.para(doc, poly_str(lc))
        rep.para(doc, f"Многочлен Ньютона N{n}(x) = " + " + ".join(
            [f"({dd[0]:.6e})"] +
            [f"({dd[k]:.6e})" + "".join(f"(x − {xs[j]:g})" for j in range(k)) for k in range(1, n + 1)]
        ).replace("− -", "+ ").replace("(x − 0)", "x"))
        rep.para(doc, "Після розкриття дужок N(x) = " + poly_str(nc) +
                 f"; max|Lₖ − Nₖ| коефіцієнтів = {np.max(np.abs(lc - nc)):.2e} — це той самий многочлен.")
        rep.para(doc, "Коефіцієнти природного кубічного сплайна на відрізках [xᵢ₋₁; xᵢ]:")
        a, bc, c, d = sp
        rep.table(doc, ["i", "[xᵢ₋₁; xᵢ]", "aᵢ", "bᵢ", "cᵢ", "dᵢ"],
                  [(i, f"[{xs[i - 1]:g}; {xs[i]:g}]", f"{a[i]:.8f}", f"{bc[i]:.8f}",
                    f"{c[i]:.8f}", f"{d[i]:.8f}") for i in range(1, n + 1)])
        rep.para(doc, "Графіки та похибки:")
        rep.image(doc, plot_path)

    rep.heading(doc, "Порівняння результатів")
    rep.para(doc, "Максимальні похибки на сітці з 2001 точки відрізка [−1; 1]:")
    rep.table(doc, ["n", "max|f − Lₙ|", "max|f − Nₙ|", "max|f − S|"],
              [(n, f"{e1:.3e}", f"{e2:.3e}", f"{e3:.3e}") for n, e1, e2, e3 in summary])
    (n8, l8, _, s8), (n16, l16, _, s16) = summary
    rep.heading(doc, "Висновки")
    rep.para(doc, f"Многочлени Лагранжа та Ньютона на тих самих вузлах — це один і той самий "
                  f"інтерполяційний многочлен, записаний у різних формах, тому їхні похибки збігаються (з точністю до похибок округлення). "
                  f"Функція f(x) гладка (її похідні обмежені на [−1; 1]), тому зі збільшенням n похибка "
                  f"многочлена швидко зменшується: з {l8:.1e} при n = 8 до {l16:.1e} при n = 16, "
                  f"тобто до рівня похибок округлення. "
                  f"Похибка природного сплайна зменшується повільніше (порядку h⁴ всередині відрізка, "
                  f"а біля кінців — h², бо умова S''(a) = S''(b) = 0 не відповідає f''(±1) ≠ 0): "
                  f"з {s8:.1e} до {s16:.1e}. Для цієї функції на рівномірній сітці многочлен дає вищу "
                  f"точність, ніж сплайн; перевага сплайна — відсутність осциляцій і стійкість при великих n.")
    out = HERE / "report_lab3.docx"
    doc.save(out)
    print("Звіт:", out)


if __name__ == "__main__":
    main()
