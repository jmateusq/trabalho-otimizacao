"""Experimentos numéricos dos itens f, g e h do Problema 8.

O módulo varia N e os pontos iniciais (item f), mede iterações, tempo e
precisão, gera gráficos do erro ||x_k - x*|| (item g) e resume os resultados
para a discussão (item h). Os gráficos são salvos em results/ e slides/figs/.

Nota sobre condicionamento: na família tridiagonal do enunciado
(diagonal 2, off-diagonal 0.5) tem-se kappa(Q) -> 3 quando N -> infinito
(medido: kappa(2) = 1.67, kappa(50) = 2.99), ou seja, kappa quase não
varia. Como o item (f) pede variação de N e x0 (kappa é item do
Problema 7), kappa_extension() usa tridiag(2, beta) com beta != 0.5
como EXTENSÃO declarada para exibir o efeito de kappa no gradiente.
"""
import os
import statistics
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.functions import f, tridiagonal_Q
from src.gradient import gradiente
from src.newton import newton

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SLIDES_FIGS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "slides", "figs")


def _erro(hist):
    """Erro ||x_k - x*|| por iteração (x* = 0 no Problema 8)."""
    return [float(np.linalg.norm(x)) for x in hist["x"]]


def _linha(nome, x, hist, t):
    """Linha de tabela comparativa."""
    finito = np.isfinite(hist["f"][-1])
    marca = "" if finito else "   <-- DIVERGIU"
    return (f"{nome:<26s} iters={hist['iters']:>5d}  "
            f"f={hist['f'][-1]:.6e}  ‖∇f‖={hist['gnorm'][-1]:.3e}  "
            f"‖x−x*‖={np.linalg.norm(x):.3e}  t={t * 1e3:8.2f} ms  "
            f"status={hist['status']}{marca}")


def comparar_metodos(Q, x0, tol=1e-8, max_iter=1000, alpha=0.1,
                     verbose=True, timing_repeats=5):
    """Roda os 4 métodos em (Q, x0) e devolve {nome: (x, hist, tempo)}."""
    specs = [
        (f"gradiente const α={alpha:g}", lambda: gradiente(Q, x0, "const", alpha, tol, max_iter)),
        ("gradiente exato",              lambda: gradiente(Q, x0, "exact", alpha, tol, max_iter)),
        ("gradiente Armijo",             lambda: gradiente(Q, x0, "armijo", alpha, tol, max_iter)),
        ("Newton",                       lambda: newton(Q, x0, tol, max_iter)),
    ]
    out = {}
    for nome, fn in specs:
        x, hist = fn()
        tempos = []
        for _ in range(max(1, timing_repeats)):
            t0 = time.perf_counter()
            fn()
            tempos.append(time.perf_counter() - t0)
        out[nome] = (x, hist, statistics.median(tempos))
        if verbose:
            print(_linha(nome, x, hist, out[nome][2]))
    return out


# ---------------------------------------------------------------- item (c/g)
def caso_inicial(tol=1e-8, alpha=0.1):
    """Caso inicial do enunciado: N=2, Q=[[2,.5],[.5,2]], x0=(1,0)."""
    Q = tridiagonal_Q(2, 0.5)
    x0 = np.array([1.0, 0.0])
    print("=" * 78)
    print(f"CASO INICIAL: N=2, Q=[[2,0.5],[0.5,2]], x0=(1,0), tol={tol:g}")
    print("=" * 78)
    res = comparar_metodos(Q, x0, tol=tol, alpha=alpha)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(SLIDES_FIGS_DIR, exist_ok=True)
    cores = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for chave, ylab, arq in [
        ("f", "f(x_k)", "fig1_f_iteracoes.png"),
        ("gnorm", "‖∇f(x_k)‖", "fig2_gnorm_iteracoes.png"),
    ]:
        plt.figure(figsize=(7, 4.2))
        for cor, (nome, (_, hist, _)) in zip(cores, res.items()):
            ys = hist[chave]
            if not all(np.isfinite(ys)):
                ys = [y for y in ys if np.isfinite(y)]
            plt.semilogy(range(len(ys)), np.abs(ys) + 1e-300,
                         marker="o", ms=3, lw=1.2, color=cor, label=nome)
        plt.xlabel("iteração k")
        plt.ylabel(ylab)
        plt.title(f"Caso inicial (N=2): {ylab} por iteração")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, arq), dpi=150)
        slide_name = {"fig1_f_iteracoes.png": "fig-f.png",
                      "fig2_gnorm_iteracoes.png": "fig-gnorm.png"}[arq]
        plt.savefig(os.path.join(SLIDES_FIGS_DIR, slide_name), dpi=150)
        plt.close()

    # Item (g): compara o erro por iteração nos quatro métodos.
    plt.figure(figsize=(6.5, 3.8))
    for nome, cor in [("gradiente const α=0.1", "tab:blue"),
                      ("gradiente exato", "tab:orange"),
                      ("gradiente Armijo", "tab:green"),
                      ("Newton", "tab:red")]:
        _, hist, _ = res[nome]
        plt.semilogy(_erro(hist), marker="o", ms=3.5, lw=1.2,
                     color=cor, label=nome)
    plt.xlabel("iteração k")
    plt.ylabel("‖x_k − x*‖  (escala log)")
    plt.title("Erro por iteração (N=2): linear × Newton (ordem ≈ 3)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig3_erro_convergencia_local.png"),
                dpi=150)
    plt.savefig(os.path.join(SLIDES_FIGS_DIR, "fig-erro.png"), dpi=150)
    plt.close()

    print("\nTaxas locais observadas (últimas iterações):")
    for nome, (_, hist, _) in res.items():
        e = np.array(_erro(hist))
        pos = e[e > 0]
        if nome == "Newton" and len(pos) >= 3:
            p = np.log(pos[-1] / pos[-2]) / np.log(pos[-2] / pos[-3])
            print(f"  {nome:<26s} p≈{p:.2f}")
        elif len(pos) >= 3:
            qs = pos[1:] / pos[:-1]
            q = float(np.exp(np.mean(np.log(qs[-5:]))))
            print(f"  {nome:<26s} q≈{q:.3f}")
    print(f"\nGráficos salvos em {RESULTS_DIR}/fig1..fig3")
    return res


# ------------------------------------------------------------------ item (f)
def vary_x0(x0s=((1, 0), (2, 2), (5, 5), (10, 10)), tol=1e-8, alpha=0.1):
    """Item (f), parte 1: pontos iniciais diferentes (N=2 fixo)."""
    Q = tridiagonal_Q(2, 0.5)
    print("\n" + "=" * 78)
    print(f"ITEM (f): VARIAÇÃO DO PONTO INICIAL (N=2, α={alpha:g})")
    print("=" * 78)
    for x0 in x0s:
        x0 = np.asarray(x0, dtype=float)
        print(f"\nx0 = {tuple(x0.tolist())}:")
        comparar_metodos(Q, x0, tol=tol, alpha=alpha)
    print("\nObservação: longe de x* o termo quártico domina e a curvatura "
          "local (3x_i²) cresce; o passo constante deixa de ser seguro "
          "e pode divergir. Armijo reduz o passo; Newton convergiu em "
          "4 a 9 iterações nos pontos testados.")


def vary_N(ns=(2, 5, 10, 20, 50, 100), tol=1e-8, alpha=0.1):
    """Item (f): compara iterações, tempo e erro para diferentes valores de N."""
    print("\n" + "=" * 78)
    print("ITEM (f): VARIAÇÃO DE N, QUATRO MÉTODOS (x0 = 1s)")
    print("=" * 78)
    metodos = ("const", "exact", "armijo", "newton")
    rotulos = {"const": "const", "exact": "exato",
               "armijo": "Armijo", "newton": "Newton"}
    dados = {m: {"iters": [], "t": [], "erro": []} for m in metodos}

    for N in ns:
        Q = tridiagonal_Q(N, 0.5)
        x0 = np.ones(N)
        partes = [f"N={N:>4d}"]
        for m in metodos:
            def solve():
                if m == "newton":
                    return newton(Q, x0, tol, 1000)
                return gradiente(Q, x0, m, alpha, tol, 5000)

            x, h = solve()
            tempos = []
            for _ in range(5):
                t0 = time.perf_counter()
                solve()
                tempos.append((time.perf_counter() - t0) * 1e3)
            t = statistics.median(tempos)
            dados[m]["iters"].append(h["iters"])
            dados[m]["t"].append(t)
            dados[m]["erro"].append(float(np.linalg.norm(x)))
            partes.append(f"{rotulos[m]}: {h['iters']:>4d}it {t:7.2f}ms "
                          f"erro={dados[m]['erro'][-1]:.1e}")
        print("  |  ".join(partes))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cores = {"const": "tab:blue", "exact": "tab:orange",
             "armijo": "tab:green", "newton": "tab:red"}
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.0))
    for m in metodos:
        ax1.plot(ns, dados[m]["iters"], "o-", color=cores[m], label=rotulos[m])
        ax2.semilogy(ns, dados[m]["t"], "o-", color=cores[m], label=rotulos[m])
        ax3.semilogy(ns, np.maximum(dados[m]["erro"], 1e-17), "o-",
                     color=cores[m], label=rotulos[m])
    ax1.set_xlabel("N")
    ax1.set_ylabel("iterações")
    ax1.set_title("Iterações × N")
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("N")
    ax2.set_ylabel("tempo (ms, log)")
    ax2.set_title("Demora × N")
    ax2.grid(True, alpha=0.3)
    ax3.set_xlabel("N")
    ax3.set_ylabel("‖x−x*‖ final (log)")
    ax3.set_title("Precisão × N")
    ax3.grid(True, alpha=0.3)
    for ax in (ax1, ax2, ax3):
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig4_desempenho_N.png"), dpi=150)
    fig.savefig(os.path.join(SLIDES_FIGS_DIR, "fig-N.png"), dpi=150)
    plt.close(fig)
    print(f"\nGráfico salvo em {RESULTS_DIR}/fig4_desempenho_N.png")


# ------------------------------------------------------- extensão (Problema 7)
def kappa_extension(N=50, betas=(0.5, 0.9, 0.99), tol=1e-8, alpha=0.1):
    """EXTENSÃO declarada: efeito de κ(Q) com tridiag(2, β), |β| < 1.

    No enunciado β é fixo em 0.5 (κ satura em ≈ 3); aqui β varia para
    exibir o condicionamento. A análise também complementa o Problema 7 (item e).
    """
    print("\n" + "=" * 78)
    print("EXTENSÃO: EFEITO DE κ(Q) (tridiag(2, β); no enunciado, β=0.5)")
    print("=" * 78)
    for beta in betas:
        Q = tridiagonal_Q(N, beta)
        lam = np.linalg.eigvalsh(Q)
        kappa = lam[-1] / lam[0]
        x0 = np.ones(N)
        _, h_a = gradiente(Q, x0, "armijo", alpha, tol, 1000 * N)
        _, h_n = newton(Q, x0, tol, 1000)
        print(f"β={beta:<5g} κ={kappa:>7.1f} | Armijo: iters={h_a['iters']:>6d} "
              f"| Newton: iters={h_n['iters']:>4d}")
    print("\nNos casos testados, o gradiente Armijo precisou de mais iterações "
          "quando κ aumentou. Newton manteve quatro iterações nesta série; "
          "isso não garante independência de κ para outros problemas.")


def run_all(tol=1e-8, alpha=0.1):
    """Roda todos os experimentos do eixo C."""
    caso_inicial(tol=tol, alpha=alpha)
    vary_x0(tol=tol, alpha=alpha)
    vary_N(tol=tol, alpha=alpha)
    kappa_extension(tol=tol, alpha=alpha)
    print("\n" + "=" * 78)
    print("ITEM (h): SÍNTESE")
    print("=" * 78)
    print("""  • Gradiente const : ~O(N²) por iteração com Q densa (O(N) se
      tridiagonal); exige α seguro (Aula 10, eq. 7.25, para a quadrática; aqui
      assintótico) e pode divergir com x0 distante; convergência LINEAR.
  • Gradiente exato : menos iterações que const (passo ótimo na direção);
      custo extra do cúbico por iteração; ainda linear.
  • Gradiente Armijo: ajusta o passo e convergiu nos pontos testados.
  • Newton          : resolve Hf(x_k)d = ∇f(x_k) (sem inverter, item d);
      custo O(N³) com Q densa (O(N) com solver tridiagonal); converge com
      ordem observada ≈3 perto de x* (a garantia clássica é quadrática;
      item g). Nos testes, foram 4 iterações ao variar N e κ, mas depende
      de x0 (4 a 9 iterações nos casos testados).
  O gradiente custa menos por iteração, mas precisou de mais iterações
  nestes exemplos. Newton custa mais por iteração e usou menos iterações.""")
