#!/usr/bin/env bash
# ============================================================
#  Roteiro de testes do Problema 8 (Métodos do Gradiente e Newton)
#  Uso:  bash tests.sh (ou ./tests.sh), a partir da raiz
# ============================================================
set -u
cd "$(dirname "$0")"     # garante execução a partir da raiz do repositório

run() {
  echo
  echo "=================================================================="
  echo " $1"
  echo "=================================================================="
  shift
  "$@"
}

run "1) Caso do enunciado: os 4 métodos + conferência manual" \
    python3 main.py

run "2) Passo exagerado (alpha 1.2): espera DIVERGIR" \
    python3 main.py --metodo const --alpha 1.2

run "3) Ponto distante + passo constante: espera DIVERGIR" \
    python3 main.py --x0 10,10 --metodo const

run "4) Mesmo ponto com Armijo: espera CONVERGIR (~15 it.)" \
    python3 main.py --x0 10,10 --metodo armijo

run "5) Newton com N=100: espera 4 ITERAÇÕES" \
    python3 main.py --N 100 --metodo newton

run "6) Vale estreito (kappa ~ 167): Armijo precisa de ~1247 it." \
    python3 main.py --beta 0.99 --N 50 --metodo armijo

run "7) Experimentos completos (graficos em results/)" \
    python3 main.py --experimentos
