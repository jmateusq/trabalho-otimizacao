# Trabalho — Otimização Matemática (DC/CCET/UFSCar)

**Problema 8 — Métodos do Gradiente e de Newton**

Repositório organizado para o trabalho da disciplina de Otimização Matemática.
Apresentação: **03/12/2026**.

## Problema

Minimizar a função não linear

```
f(x) = (1/2) xᵀ Q x + (1/4) Σ xᵢ⁴
```

com `Q` simétrica positiva definida, comparando:

- **Método do Gradiente** (passo constante, busca linear exata, busca de Armijo);
- **Método de Newton** (resolvendo o sistema linear `Hf(xₖ) dₖ = ∇f(xₖ)`, sem inverter a Hessiana).

Caso inicial: `N = 2`, `Q = [[2, 0.5], [0.5, 2]]`, `x0 = (1, 0)`.
Generalização: `Q` tridiagonal (2 na diagonal, 0.5 nas sub/superdiagonais).

## Divisão de trabalho (3 integrantes)

| Eixo | Integrante | Papel | Aulas-âncora |
|------|-----------|-------|--------------|
| **A** | *a definir* | Modelagem & Teoria | 1, 2, 9 |
| **B** | **José** | Algoritmo & Implementação | 10 + Newton |
| **C** | *a definir* | Experimentação & Análise Numérica | 9, 10 |

> A avaliação é **individual**: todos devem compreender matemática, código e resultados.
>
> **Formação em trio autorizada pelo professor** (o post original do Classroom
> previa duplas). Problema 8 reservado pelo grupo no Classroom.

## Como o trabalho é paralelo (ninguém espera por ninguém)

A única dependência comum é o **contrato de interface** (ver `docs/plano.md`, seção 3).
Ele é acordado em ~30 min no início. Depois, cada um trabalha isolado no seu eixo e
há apenas **uma integração de 30 min** no dia 02/12.

- **A** só precisa do enunciado → independente.
- **B** implementa e testa sozinho no caso inicial → independente.
- **C** programa contra o contrato usando um `stub.py` → não espera B.

## Plano de ação

Ver **`docs/plano.md`** (plano completo) e as **Issues** do repositório (uma por tarefa).

## Estrutura do repositório (implementada)

```
.
├── docs/
│   ├── plano.md          # plano completo + cronograma + roteiro
│   └── matematica.md     # derivadas, Hessiana, minimizador, 1ª iteração
├── src/
│   ├── functions.py      # f, grad, hess, tridiagonal_Q       (B)
│   ├── gradient.py       # gradiente: const/exato/armijo      (B)
│   ├── newton.py         # Newton via solve                   (B)
│   ├── stub.py           # delega ao real (pós-integração)    (C)
│   └── experiments.py    # N, x0, κ, gráficos, tabelas        (C)
├── main.py               # caso inicial + demo ao vivo         (B+C)
└── requirements.txt      # numpy, matplotlib
```

## Como rodar

```bash
pip install -r requirements.txt
python3 main.py            # caso do enunciado: os 4 métodos + conferência manual
```

Todos os parâmetros têm linha de comando (defaults do enunciado) — úteis para
a demo ao vivo:

```bash
python3 main.py --metodo const --alpha 1.2      # passo exagerado: divergência
python3 main.py --x0 10,10 --metodo const       # longe de x*: diverge
python3 main.py --x0 10,10 --metodo armijo      # Armijo adapta: converge
python3 main.py --N 100 --metodo newton         # 4 iterações (N=100)
python3 main.py --beta 0.99 --N 50 --metodo armijo   # vale estreito (κ≈167)
python3 main.py --experimentos                  # gráficos + tabelas (eixo C)
```

**Matriz Q personalizada** (hipótese do enunciado: simétrica definida positiva —
é ela que garante x\*=0 único mínimo global; o programa valida e explica):

```bash
python3 main.py --Q "2,0.5;0.5,2"              # reproduz o caso do enunciado
python3 main.py --Q "4,1;1,3" --metodo newton  # qualquer Q SPD (linhas por ';')
python3 main.py --Q matriz.csv                  # ...ou de um arquivo CSV
python3 main.py --Q "4,1;1,-3"                 # rejeita: λmin<0 (x* deixa de ser mínimo)
python3 main.py --Q "4,1;1,-3" --forcar        # didático: converge para sela/mínimo local ≠ 0
```