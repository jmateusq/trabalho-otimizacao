"""Stub do contrato de interface, mantido para referência histórica.

Durante o desenvolvimento paralelo, o eixo C programava contra estas
assinaturas usando fórmulas mock. Após a integração, este módulo apenas
delega às implementações reais, mantendo o contrato documentado em
docs/plano.md (seção 3) para consulta:

    f(x, Q) -> float
    grad(x, Q) -> vetor
    hess(x, Q) -> matriz
    gradiente(Q, x0, method, alpha, tol, max_iter) -> (x, hist)
    newton(Q, x0, tol, max_iter) -> (x, hist)
    tridiagonal_Q(N) -> matriz
"""
from src.functions import f, grad, hess, tridiagonal_Q   # noqa: F401
from src.gradient import gradiente                       # noqa: F401
from src.newton import newton                            # noqa: F401

__all__ = ["f", "grad", "hess", "tridiagonal_Q", "gradiente", "newton"]
