"""Funções do Problema 8 de Otimização Matemática (DC/CCET/UFSCar).

Implementa, para

    f(x) = (1/2) x^T Q x + (1/4) sum_{i=1..N} x_i^4,        (eq. 36)

com Q simétrica positiva definida:

    f(x, Q)             valor da função objetivo;
    grad(x, Q)          gradiente  ∇f(x) = Qx + x⊙³;
    hess(x, Q)          Hessiana   Hf(x) = Q + diag(3 x_i²);
    tridiagonal_Q(N)    matriz do item (e): 2 na diagonal, 0.5 fora.

Contrato de interface: docs/plano.md, seção 3.
"""
import numpy as np


def f(x, Q):
    """f(x) = (1/2) x^T Q x + (1/4) Σ x_i^4."""
    x = np.asarray(x, dtype=float)
    return 0.5 * x @ Q @ x + 0.25 * np.sum(x ** 4)


def grad(x, Q):
    """∇f(x) = Qx + x⊙³, com x⊙³ = cubo elemento a elemento."""
    x = np.asarray(x, dtype=float)
    return Q @ x + x ** 3


def hess(x, Q):
    """Hf(x) = Q + diag(3x_1², 3x_2², ..., 3x_N²)."""
    x = np.asarray(x, dtype=float)
    return np.asarray(Q, dtype=float) + np.diag(3.0 * x ** 2)


def tridiagonal_Q(N, beta=0.5):
    """Matriz tridiagonal N×N: 2 na diagonal e `beta` nas sub/superdiagonais.

    `beta = 0.5` reproduz a matriz (39) do enunciado (item e). Valores
    |beta| < 1 são usados apenas na EXTENSÃO de condicionamento dos
    experimentos (kappa ≈ (1+beta)/(1-beta)).
    """
    return (np.diag(np.full(N, 2.0))
            + np.diag(np.full(N - 1, beta), 1)
            + np.diag(np.full(N - 1, beta), -1))
