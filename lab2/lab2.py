"""ЛР-2. Розв'язання СЛАР Ax = b (завдання 5.г).

Методи: квадратного кореня (B2) та Зейделя (B5).
Також: визначник, обернена матриця, число обумовленості.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report as rep  # noqa: E402

EPS = 1e-6

A = np.array([[4, 2, 2, 2],
              [2, -3, -1, -1],
              [2, -1, -4, -2],
              [2, -1, -2, 3]], dtype=float)
b = np.array([8, -6, -9, 3], dtype=float)


# ---------------------------------------------------------------- метод квадратного кореня
def sqrt_decompose(A):
    """A = S^T D S, S — верхня трикутна, D — діагональна з ±1 (формули 3.6)."""
    n = len(A)
    S = np.zeros((n, n))
    d = np.zeros(n)
    for i in range(n):
        t = A[i, i] - sum(S[p, i] ** 2 * d[p] for p in range(i))
        d[i] = math.copysign(1, t)
        S[i, i] = math.sqrt(abs(t))
        for j in range(i + 1, n):
            S[i, j] = (A[i, j] - sum(S[p, i] * d[p] * S[p, j] for p in range(i))) / (d[i] * S[i, i])
    return S, d


def sqrt_solve(S, d, rhs):
    n = len(rhs)
    # S^T D y = b — прямий хід (матриця S^T D нижня трикутна)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (rhs[i] - sum(S[p, i] * d[p] * y[p] for p in range(i))) / (S[i, i] * d[i])
    # S x = y — зворотний хід
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(S[i, j] * x[j] for j in range(i + 1, n))) / S[i, i]
    return y, x


def inverse(S, d):
    n = len(d)
    E = np.eye(n)
    return np.column_stack([sqrt_solve(S, d, E[:, j])[1] for j in range(n)])


def norm_inf(M):
    return max(sum(abs(v) for v in row) for row in np.atleast_2d(M))


# ---------------------------------------------------------------- метод Зейделя
def seidel(A, b, eps=EPS, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    rows = [(0, x.copy(), None)]
    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i, j] * x[j] for j in range(i))
            s2 = sum(A[i, j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i, i]
        diff = norm_inf(x - x_old)
        rows.append((k, x.copy(), diff))
        if diff <= eps:
            break
    return x, rows


def fmt(v, d=8):
    v = 0.0 if abs(v) < 0.5 * 10 ** -d else v
    return f"{v:.{d}f}"


def vec(v, d=8):
    return "(" + "; ".join(fmt(t, d) for t in v) + ")"


def matrix_rows(M, d=6):
    return [[fmt(v, d) for v in row] for row in M]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    n = len(b)
    assert np.array_equal(A, A.T)

    S, d = sqrt_decompose(A)
    y, x_sqrt = sqrt_solve(S, d, b)
    det = np.prod(d) * np.prod(np.diag(S) ** 2)
    A_inv = inverse(S, d)
    normA, normAinv = norm_inf(A), norm_inf(A_inv)
    cond = normA * normAinv

    # Умова збіжності Зейделя (теорема 4.3): корені P^Z(λ) — власні числа B = -(A1 + D)^-1 A2
    B = -np.linalg.inv(np.tril(A)) @ np.triu(A, 1)
    lambdas = np.linalg.eigvals(B)
    rho = max(abs(lambdas))
    x_seid, seid_rows = seidel(A, b)

    print("S =\n", S, "\nd =", d, "\ny =", y, "\nx (кв. корінь) =", x_sqrt)
    print("det =", det, "\nA^-1 =\n", A_inv, "\ncond =", cond)
    print("|λ| max =", rho, "\nx (Зейдель) =", x_seid, "ітерацій:", len(seid_rows) - 1)
    print("Нев'язки:", norm_inf(A @ x_sqrt - b), norm_inf(A @ x_seid - b),
          "‖A·A⁻¹ − E‖ =", norm_inf(A @ A_inv - np.eye(n)))

    doc = rep.new_report(2, "Розв'язання систем лінійних алгебраїчних рівнянь")
    rep.heading(doc, "Завдання")
    rep.para(doc, "Для СЛАР Ax = b (завдання 5.г) знайти розв'язок методом квадратного кореня та методом "
                  "Зейделя, визначник матриці A, обернену матрицю A⁻¹ та число обумовленості.")
    rep.para(doc, "Матриця A та вектор b:")
    rep.table(doc, ["", "1", "2", "3", "4", "b"],
              [[i + 1] + [int(v) for v in A[i]] + [int(b[i])] for i in range(n)])

    rep.heading(doc, "1. Метод квадратного кореня")
    rep.para(doc, "Матриця A симетрична (A = Aᵀ), тому її можна подати у вигляді A = SᵀDS, де S — верхня "
                  "трикутна матриця, D — діагональна з елементами dᵢᵢ = ±1. Елементи обчислюються за формулами:")
    rep.para(doc, "dᵢᵢ = sign(aᵢᵢ − Σₚ₌₁ⁱ⁻¹ s²ₚᵢ dₚₚ),  sᵢᵢ = √|aᵢᵢ − Σₚ₌₁ⁱ⁻¹ s²ₚᵢ dₚₚ|,  "
                  "sᵢⱼ = (aᵢⱼ − Σₚ₌₁ⁱ⁻¹ sₚᵢ dₚₚ sₚⱼ) / (dᵢᵢ sᵢᵢ), j = i+1..n.")
    rep.para(doc, "Далі розв'язуються дві трикутні системи: SᵀDy = b (прямий хід) та Sx = y (зворотний хід).")
    rep.para(doc, "Матриця S:")
    rep.table(doc, ["", "1", "2", "3", "4"], [[i + 1] + r for i, r in enumerate(matrix_rows(S))])
    rep.para(doc, f"Діагональ D: ({'; '.join(str(int(v)) for v in d)}). "
                  f"Серед dᵢᵢ є від'ємні, отже матриця A не є додатно визначеною — саме тому використовується "
                  f"варіант методу з матрицею D.")
    rep.para(doc, f"y = {vec(y, 6)}")
    rep.para(doc, f"Розв'язок: x = {vec(x_sqrt)}")
    rep.para(doc, f"Нев'язка ‖Ax − b‖∞ = {norm_inf(A @ x_sqrt - b):.2e}.")

    rep.heading(doc, "2. Визначник")
    rep.para(doc, "det A = Πₖ dₖₖ · Πₖ s²ₖₖ = "
                  f"({' · '.join(str(int(v)) for v in d)}) · ({' · '.join(f'{v:.6f}²' for v in np.diag(S))}) "
                  f"= {det:.6f}.")

    rep.heading(doc, "3. Обернена матриця")
    rep.para(doc, "Обернена матриця знаходиться з матричного рівняння AX = E: для кожного стовпця j "
                  "розв'язується система Ax⁽ʲ⁾ = e⁽ʲ⁾ з уже отриманим розкладом A = SᵀDS.")
    rep.table(doc, ["", "1", "2", "3", "4"], [[i + 1] + r for i, r in enumerate(matrix_rows(A_inv))])
    rep.para(doc, f"Перевірка: ‖A·A⁻¹ − E‖∞ = {norm_inf(A @ A_inv - np.eye(n)):.2e}.")

    rep.heading(doc, "4. Число обумовленості")
    rep.para(doc, f"cond(A) = ‖A‖∞ · ‖A⁻¹‖∞ = {normA:.6f} · {normAinv:.6f} = {cond:.6f}, "
                  f"де ‖A‖∞ = maxᵢ Σⱼ|aᵢⱼ|.")

    rep.heading(doc, "5. Метод Зейделя")
    rep.para(doc, "Ітераційна формула: xᵢᵏ⁺¹ = (bᵢ − Σⱼ<ᵢ aᵢⱼ xⱼᵏ⁺¹ − Σⱼ>ᵢ aᵢⱼ xⱼᵏ) / aᵢᵢ, i = 1..n.")
    rep.para(doc, "Матриця A не має діагональної переваги і не є додатно визначеною, тому достатні умови "
                  "збіжності не виконуються. Перевіримо необхідну й достатню умову (теорема 4.3): метод "
                  "збігається тоді й лише тоді, коли всі корені рівняння P(λ) = 0 (власні числа матриці "
                  "B = −(A₁ + D)⁻¹A₂) за модулем менші за 1.")
    rep.para(doc, "|λ| = " + "; ".join(f"{abs(v):.6f}" for v in lambdas) +
             f". max|λ| = {rho:.6f} < 1, отже метод Зейделя збігається.")
    rep.para(doc, f"Початкове наближення x⁰ = 0, критерій зупинки ‖xᵏ⁺¹ − xᵏ‖∞ ≤ ε = 10⁻⁶.")
    rep.table(doc, ["k", "x₁", "x₂", "x₃", "x₄", "‖xᵏ − xᵏ⁻¹‖∞"],
              [[k] + [fmt(v) for v in x] + ["—" if dlt is None else f"{dlt:.2e}"]
               for k, x, dlt in seid_rows])
    rep.para(doc, f"Розв'язок: x = {vec(x_seid)} (за {len(seid_rows) - 1} ітерацій), "
                  f"нев'язка ‖Ax − b‖∞ = {norm_inf(A @ x_seid - b):.2e}.")

    rep.heading(doc, "Висновки")
    rep.para(doc, f"Розв'язок системи x = (0; 1; 1; 2). Метод квадратного кореня (прямий метод) дав його "
                  f"з точністю до похибок округлення; від'ємні елементи D показують, що A симетрична, але "
                  f"не додатно визначена. Метод Зейделя збігся за {len(seid_rows) - 1} ітерацій, оскільки "
                  f"спектральний радіус його матриці переходу {rho:.4f} < 1. det A = {det:.0f}, "
                  f"cond(A) = {cond:.4f} — матриця добре обумовлена.")
    out = HERE / "report_lab2.docx"
    doc.save(out)
    print("Звіт:", out)


if __name__ == "__main__":
    main()
