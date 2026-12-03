"""Caso inicial e demonstração ao vivo do Problema 8 (03/12/2026).

Uso rápido (todos os parâmetros têm defaults do enunciado):

    python3 main.py                                # caso inicial: 4 métodos
    python3 main.py --metodo const --alpha 1.2     # passo exagerado: divergência
    python3 main.py --x0 10,10 --metodo const       # longe de x*: diverge
    python3 main.py --x0 10,10 --metodo armijo     # Armijo adapta: converge
    python3 main.py --N 100 --metodo newton        # 4 iterações, qualquer N
    python3 main.py --beta 0.99 --N 50 --metodo armijo   # vale estreito (κ≈167)
    python3 main.py --experimentos                 # todos os gráficos e tabelas

Matriz Q personalizada (hipótese do enunciado: simétrica definida positiva):

    python3 main.py --Q "2,0.5;0.5,2"               # reproduz o caso do enunciado
    python3 main.py --Q "4,1;1,3" --metodo newton   # qualquer Q SPD
    python3 main.py --Q matriz.csv --metodo armijo  # ...ou de um arquivo CSV
    python3 main.py --Q "4,1;1,-3" --forcar         # quebra a hipótese (didático)
"""
import argparse
import os
import time

import numpy as np

from src.functions import f, grad, tridiagonal_Q
from src.gradient import gradiente, exact_step
from src.newton import newton

Q_ENUNCIADO = np.array([[2.0, 0.5], [0.5, 2.0]])


def parse_matriz(texto):
    """Lê Q de uma string 'a,b;c,d' (linhas separadas por ';') ou de um CSV."""
    if os.path.exists(texto):
        try:
            Q = np.loadtxt(texto, delimiter=",")
        except ValueError:
            raise SystemExit(f"ERRO: não consegui ler {texto!r} como CSV "
                             "(vírgula como separador, uma linha por linha da matriz).")
    else:
        try:
            Q = np.array([[float(v) for v in lin.split(",")]
                          for lin in texto.split(";")])
        except ValueError:
            raise SystemExit("ERRO: --Q deve ser 'a,b;c,d'. Use linhas "
                             "separadas por ';' e valores por ','.")
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise SystemExit(f"ERRO: Q deve ser quadrada (recebi {Q.shape}).")
    return Q


def validar_Q(Q, forcar=False):
    """Valida a hipótese do enunciado: Q simétrica definida positiva.

    * assimétrica: x^T Q x só depende da parte simétrica -> usa (Q+Q^T)/2;
    * autovalor <= 0: x* = 0 deixa de ser o mínimo global (o item b falha);
      por padrão rejeita; com --forcar roda mesmo assim (didático).
    """
    if not np.allclose(Q, Q.T):
        print("AVISO: Q não é simétrica. Usando a parte simétrica (Q+Q^T)/2 "
              "(x^T Q x só enxerga a parte simétrica).")
        Q = 0.5 * (Q + Q.T)
    lam = np.linalg.eigvalsh(Q)
    if lam[0] <= 0:
        if not forcar:
            raise SystemExit(
                f"ERRO: Q não é definida positiva (lambda_min = {lam[0]:.4g}). "
                "Nesse caso x* = 0 não é o minimizador global. A hipótese do "
                "enunciado falha. Use --forcar se quiser ver o que acontece.")
        print("AVISO (--forcar): Q não é definida positiva. O problema deixa "
              "de ser convexo: os métodos podem parar em pontos de sela ou mínimos "
              "locais, sem garantia de mínimo global (o item b falha).")
    return Q


def parse_args():
    p = argparse.ArgumentParser(
        description="Problema 8: Métodos do Gradiente e de Newton")
    p.add_argument("--N", type=int, default=2,
                   help="número de variáveis (default: 2, caso do enunciado)")
    p.add_argument("--beta", type=float, default=0.5,
                   help="valor fora da diagonal de Q (default: 0.5, do enunciado)")
    p.add_argument("--Q", type=str, default=None,
                   help="matriz Q personalizada: 'a,b;c,d' ou caminho de CSV "
                        "(precisa ser simétrica definida positiva)")
    p.add_argument("--forcar", action="store_true",
                   help="aceita Q não definida positiva (didático: o mínimo "
                        "deixa de ser x* = 0)")
    p.add_argument("--x0", type=str, default=None,
                   help="ponto inicial, ex.: 1,0 ou 10,10 "
                        "(default: (1,0) se N=2; vetor de uns se N>2)")
    p.add_argument("--metodo", type=str, default="todos",
                   choices=["const", "exact", "armijo", "newton", "todos"],
                   help="método a executar (default: todos)")
    p.add_argument("--alpha", type=float, default=0.1,
                   help="passo do método constante (default: 0.1)")
    p.add_argument("--tol", type=float, default=1e-8,
                   help="tolerância combinada de parada (default: 1e-8)")
    p.add_argument("--max-iter", type=int, default=5000,
                   help="número máximo de iterações (default: 5000)")
    p.add_argument("--experimentos", action="store_true",
                   help="executa todos os experimentos e gera os gráficos")
    a = p.parse_args()

    if a.x0 is None:
        a.x0v = None
    else:
        partes = a.x0.replace(";", ",").replace(" ", "").split(",")
        a.x0v = np.array([float(v) for v in partes])
    return a


def _fmt_vetor(v, m=3):
    """Vetor legível: (1, 1, ..., 1) quando N é grande."""
    v = np.round(v, 4)
    if v.size <= 2 * m + 1:
        return np.array2string(v, separator=", ")
    return (f"{np.array2string(v[:m], separator=', ')[:-1]}, ..., "
            f"{np.array2string(v[-m:], separator=', ')[1:]}")


def _resumo(nome, x, hist, t):
    marca = "" if np.isfinite(hist["f"][-1]) else "   <-- DIVERGIU"
    print(f"{nome:<26s} iters={hist['iters']:>5d}  "
          f"f={hist['f'][-1]:.6e}  ‖∇f‖={hist['gnorm'][-1]:.3e}  "
          f"‖x−x*‖={np.linalg.norm(x):.3e}  t={t * 1e3:8.2f} ms{marca}")


def conferencia_manual(Q, x0, tol, max_iter):
    """Confere a 1ª iteração com o cálculo manual apresentado nos slides."""
    print("\nConferência com o cálculo manual (slides):")
    _, h = gradiente(Q, x0, "const", 0.1, tol, max_iter)
    x1_teo, x1_cod = np.array([0.7, -0.05]), h["x"][1]
    print(f"  gradiente α=0,1 : x1 teórico=(0.7, −0.05)   "
          f"código=({x1_cod[0]:.4f}, {x1_cod[1]:.4f})  "
          f"|diff|={np.linalg.norm(x1_cod - x1_teo):.1e}")
    _, h = newton(Q, x0, tol, max_iter)
    x1_teo, x1_cod = np.array([0.41025641, -0.10256410]), h["x"][1]
    print(f"  Newton          : x1 teórico≈(0.4103, −0.1026) "
          f"código=({x1_cod[0]:.4f}, {x1_cod[1]:.4f})  "
          f"|diff|={np.linalg.norm(x1_cod - x1_teo):.1e}")
    g0 = grad(x0, Q)
    print(f"  passo exato em x0: α* = {exact_step(x0, g0, Q):.4f} "
          f"(a fórmula só-quadrática daria {g0 @ g0 / (g0 @ Q @ g0):.4f})")


def main():
    a = parse_args()

    # ---------- matriz Q: enunciado (tridiagonal) ou personalizada ----------
    if a.Q is not None:
        Q = validar_Q(parse_matriz(a.Q), forcar=a.forcar)
        if a.N != 2 and a.N != Q.shape[0]:
            raise SystemExit(f"ERRO: --Q é {Q.shape[0]}×{Q.shape[1]}, mas "
                             f"--N={a.N}. Com --Q, N vem da matriz.")
        a.N = Q.shape[0]
    else:
        Q = tridiagonal_Q(a.N, a.beta)   # N=2, beta=0.5 -> Q do enunciado

    # ---------- ponto inicial coerente com N ----------
    if a.x0v is None:
        a.x0v = np.array([1.0, 0.0]) if a.N == 2 else np.ones(a.N)
    elif a.x0v.size != a.N:
        raise SystemExit(f"ERRO: --x0 deve ter N={a.N} componentes")

    lam = np.linalg.eigvalsh(Q)
    print(f"N={a.N}  Q={'personalizada' if a.Q else f'tridiag(2, {a.beta:g})'}  "
          f"x0={_fmt_vetor(a.x0v)}  tol={a.tol:g}  α={a.alpha:g}")
    if lam[0] > 0:
        print(f"λ(Q) ∈ [{lam[0]:.4f}, {lam[-1]:.4f}]  κ={lam[-1] / lam[0]:.3f}\n")
    else:
        print(f"λ(Q) ∈ [{lam[0]:.4f}, {lam[-1]:.4f}]  κ indefinido "
              f"(λmin ≤ 0; matriz não definida positiva)\n")

    if a.metodo == "todos":
        from src.experiments import comparar_metodos
        comparar_metodos(Q, a.x0v, tol=a.tol, max_iter=a.max_iter,
                         alpha=a.alpha)
    else:
        t0 = time.perf_counter()
        if a.metodo == "newton":
            x, hist = newton(Q, a.x0v, a.tol, a.max_iter)
        else:
            x, hist = gradiente(Q, a.x0v, a.metodo, a.alpha, a.tol, a.max_iter)
        _resumo(a.metodo, x, hist, time.perf_counter() - t0)
        print("\nprimeiras iterações (k, x_k, f(x_k)):" if a.N <= 6 else
              "\nprimeiras iterações (k, ‖x_k‖, f(x_k)):")
        for k, (xk, fk) in enumerate(zip(hist["x"][:6], hist["f"][:6])):
            if a.N <= 6:
                print(f"  k={k}: x={np.round(xk, 6)}  f={fk:.6e}")
            else:
                print(f"  k={k}: ‖x‖={np.linalg.norm(xk):.6e}  f={fk:.6e}")

    # a conferência manual vale apenas para o caso do enunciado
    if (a.metodo == "todos" and a.N == 2
            and np.allclose(Q, Q_ENUNCIADO)
            and np.allclose(a.x0v, (1.0, 0.0))):
        conferencia_manual(Q, a.x0v, a.tol, a.max_iter)

    if a.experimentos:
        from src.experiments import run_all
        run_all(tol=a.tol, alpha=a.alpha)


if __name__ == "__main__":
    main()
