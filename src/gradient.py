"""Método do Gradiente para o Problema 8, com três escolhas de passo.

Variantes descritas na Aula 10 sobre o método do gradiente:

    "const"   alpha_k = alpha fixo (eq. 7.23). Condição de convergência
              0 < alpha < 2/lambda_max(Q) (eq. 7.25) demonstrada para função
    QUADRÁTICA; nesta f vale assintoticamente (perto de x* = 0, Hf -> Q).
    "exact"   busca linear exata: alpha_k = argmin_{a>=0} f(x_k - a g_k)
              (eq. 7.27). Como phi(a) = f(x_k - a g) é quártica, phi'(a) é um
              polinômio CÚBICO em `a`; resolvemos suas raízes em vez de usar
              a fórmula (g^T g)/(g^T Q g) da eq. 7.29, que só é exata para a
              parte quadrática (em x0 = (1,0) ela dá 0.4625 contra o exato
              0.3124, uma diferença de 48% no tamanho do passo).
    "armijo"  retrocesso com condição de Armijo (eq. 7.31): inicia em
              alpha = 1 e multiplica por rho = 0.5 até
              f(x - a g) <= f(x) - c a ||g||^2, com c = 1e-4.

Critérios de parada COMBINADOS (Aula 10, seção 7.7):
    ||∇f|| <= tol;  estagnação (variações relativas de x e de f);  k_max.
"""
import numpy as np

from src.functions import f as _f, grad as _grad


def exact_step(x, g, Q):
    """Passo exato: menor raiz positiva de phi'(a) com phi''(a) > 0.

    phi(a) = f(x - a g)  ==>  phi'(a) = -||g||^2 + A a - 3 B a^2 + C a^3, com

        A = g^T Q g + 3 Σ g_i^2 x_i^2,   B = Σ g_i^3 x_i,   C = Σ g_i^4.

    Como g != 0, C > 0 e phi'(0) = -||g||^2 < 0, logo existe raiz positiva.
    A menor raiz com curvatura positiva é o primeiro mínimo de phi ao longo
    da direção de descida. Salvaguarda numérica: bisseção de phi' se as
    raízes estiverem degeneradas.
    """
    gg = g @ g
    A = g @ Q @ g + 3.0 * np.sum(g ** 2 * x ** 2)
    B = np.sum(g ** 3 * x)
    C = np.sum(g ** 4)

    dphi = lambda a: -gg + A * a - 3.0 * B * a ** 2 + C * a ** 3   # phi'
    d2phi = lambda a: A - 6.0 * B * a + 3.0 * C * a ** 2           # phi''

    cands = sorted(
        r.real
        for r in np.roots([C, -3.0 * B, A, -gg])
        if abs(r.imag) < 1e-8 * max(1.0, abs(r.real)) and r.real > 0.0
    )
    for r in cands:
        if d2phi(r) > 0.0:
            return r

    # Fallback (não esperado): bisseção de phi' entre 0 e hi (dobrando hi).
    hi = max(cands[0] if cands else 0.0, gg / A)
    while dphi(hi) <= 0.0:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dphi(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gradiente(Q, x0, method="armijo", alpha=0.1, tol=1e-8, max_iter=1000,
              c=1e-4, rho=0.5):
    """Descida do gradiente: x_{k+1} = x_k - alpha_k ∇f(x_k).

    Parâmetros
    ----------
    method : "const" | "exact" | "armijo"
    alpha  : passo fixo (usado apenas em "const")
    tol    : tolerância combinada (gradiente e variações relativas)
    c, rho : constantes de Armijo (c = 1e-4, rho = 0.5; ver Aula 10)

    Retorna (x, hist), com hist = {"x", "f", "gnorm", "alpha", "iters"}.
    """
    if method not in ("const", "exact", "armijo"):
        raise ValueError("method deve ser 'const', 'exact' ou 'armijo'; "
                         f"recebi {method!r}")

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

        # ---------- escolha do passo ----------
        if method == "const":
            a = alpha
        elif method == "exact":
            a = exact_step(x, g, Q)
        else:                                  # armijo: retrocesso (7.31)
            a, fx = 1.0, hist["f"][-1]
            with np.errstate(over="ignore", invalid="ignore"):
                while _f(x - a * g, Q) > fx - c * a * gnorm ** 2:
                    a *= rho
                    if a < 1e-20:              # salvaguarda numérica
                        break

        x_new = x - a * g
        with np.errstate(over="ignore", invalid="ignore"):
            f_new = _f(x_new, Q)             # overflow => divergência

        if not np.isfinite(f_new):             # divergência (passo grande)
            hist["x"].append(x_new)
            hist["f"].append(f_new)
            hist["gnorm"].append(np.nan)
            hist["alpha"].append(a)
            hist["iters"] = k + 1
            hist["status"] = "diverged"
            break

        # ---------- parada combinada (Aula 10, 7.7) ----------
        dx = np.linalg.norm(x_new - x)
        df = abs(f_new - hist["f"][-1])
        eps = np.finfo(float).eps
        estagnado = (dx <= 10.0 * eps * (1.0 + np.linalg.norm(x)) and
                     df <= 10.0 * eps * (1.0 + abs(hist["f"][-1])))

        g = _grad(x_new, Q)
        x = x_new
        hist["x"].append(x.copy())
        hist["f"].append(f_new)
        hist["gnorm"].append(np.linalg.norm(g))
        hist["alpha"].append(a)
        hist["iters"] = k + 1

        if estagnado:
            hist["status"] = "converged" if np.linalg.norm(g) <= tol else "stagnated"
            break

    else:
        if np.linalg.norm(g) <= tol:
            hist["status"] = "converged"

    return x, hist
