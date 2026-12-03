"""Método de Newton para o Problema 8.

Atualização do enunciado (eq. 37):

    x_{k+1} = x_k - [Hf(x_k)]^{-1} ∇f(x_k).

Implementação do item (d): o deslocamento é obtido RESOLVENDO o sistema
linear

    Hf(x_k) d_k = ∇f(x_k)

com numpy.linalg.solve, sem calcular a inversa da Hessiana.

Conexão com a Aula 10: Newton é o gradiente pré-condicionado com
P_k = [∇2f(x_k)]^{-1} (seção 7.10.3, eq. 7.51). A Hessiana corrige as
escalas locais e pode reduzir os efeitos do condicionamento. Isso não torna
as iterações universalmente independentes do condicionamento nem garante
convergência global sem salvaguardas. A teoria garante convergência
quadrática local sob hipóteses usuais.

Mesmos critérios de parada combinados do gradiente (seção 7.7 da Aula 10).
"""
import numpy as np

from src.functions import f as _f, grad as _grad, hess as _hess


def newton(Q, x0, tol=1e-8, max_iter=1000):
    """Newton com passo 1 (sistema linear por iteração).

    Retorna (x, hist), com hist no mesmo formato de src.gradient.gradiente.
    """
    Q = np.asarray(Q, dtype=float)
    x = np.asarray(x0, dtype=float).copy()
    g = _grad(x, Q)
    hist = {"x": [x.copy()], "f": [_f(x, Q)],
            "gnorm": [np.linalg.norm(g)], "alpha": [], "iters": 0,
            "status": "max_iter"}

    for k in range(max_iter):
        gnorm = np.linalg.norm(g)
        if gnorm <= tol:                       # critério principal (7.34)
            hist["status"] = "converged"
            break

        H = _hess(x, Q)                        # sempre PD: Q é PD e diag >= 0
        d = np.linalg.solve(H, g)              # Hf(x_k) d_k = ∇f(x_k)
        x_new = x - d
        with np.errstate(over="ignore", invalid="ignore"):
            f_new = _f(x_new, Q)

        # ---------- parada combinada (Aula 10, 7.7) ----------
        dx = np.linalg.norm(x_new - x)
        df = abs(f_new - hist["f"][-1])
        eps = np.finfo(float).eps
        estagnado = (dx <= 10.0 * eps * (1.0 + np.linalg.norm(x)) and
                     df <= 10.0 * eps * (1.0 + abs(hist["f"][-1])))

        g = _grad(x_new, Q)
        if not np.isfinite(f_new) or not np.all(np.isfinite(x_new)):
            hist["status"] = "diverged"
        x = x_new
        hist["x"].append(x.copy())
        hist["f"].append(f_new)
        hist["gnorm"].append(np.linalg.norm(g))
        hist["alpha"].append(1.0)              # Newton puro: passo unitário
        hist["iters"] = k + 1

        if estagnado:
            hist["status"] = "converged" if np.linalg.norm(g) <= tol else "stagnated"
            break

        if hist["status"] == "diverged":
            break

    else:
        if np.linalg.norm(g) <= tol:
            hist["status"] = "converged"

    return x, hist
