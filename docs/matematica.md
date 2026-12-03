# Referência Matemática: Problema 8

## Função objetivo

```
f(x) = (1/2) xᵀ Q x + (1/4) Σ_{i=1}^N xᵢ⁴
```

com `Q` simétrica positiva definida.

## Gradiente

```
∇f(x) = Q x + x⊙³
```

onde `x⊙³` é o vetor com componentes `xᵢ³`.

## Hessiana

```
Hf(x) = Q + diag(3 x₁², 3 x₂², …, 3 x_N²)
```

## Minimizador global

Como `xᵀQx ≥ 0` (Q pos. def.) e `Σ xᵢ⁴ ≥ 0`, tem-se `f(x) ≥ 0`, com igualdade
somente em `x = 0`. Logo:

```
x* = 0,   f(x*) = 0
```

## Método do Gradiente

```
x_{k+1} = x_k − α_k ∇f(x_k)
```

- **Passo constante:** `α_k = α` fixo. A condição `0 < α < 2/λmax(Q)` (Aula 10,
  eq. 7.25) é demonstrada para função **quadrática**; nesta `f` ela vale
  **assintoticamente** (perto de `x* = 0`, `Hf → Q`). Longe da solução a
  curvatura inclui `diag(3xᵢ²)`: em `x0 = (1,0)`, `λmax(Hf(x0)) ≈ 5,08`, logo
  o passo local seguro é `α < 0,39` (não 0,8). O `α = 0,1` do enunciado é
  seguro; para pontos iniciais distantes use Armijo.
- **Busca exata:** `α_k = argmin_{α≥0} f(x_k − α g)` (Aula 10, eq. 7.27). Com
  `φ(α) = f(x_k − α g)`, `φ'(α) = −‖g‖² + Aα − 3Bα² + Cα³` é **cúbica**, com
  `A = gᵀQg + 3Σ gᵢ²xᵢ²`, `B = Σ gᵢ³xᵢ`, `C = Σ gᵢ⁴`; o passo é a menor raiz
  positiva com `φ'' > 0` (implementado em `src/gradient.py`).
  ⚠ A fórmula `(gᵀg)/(gᵀQg)` (eq. 7.29 da Aula 10) é exata **apenas para a
  parte quadrática**: em `x0 = (1,0)` dá `α = 0,4625`, contra o exato
  `α ≈ 0,3124` (48% de diferença). Por isso, o código resolve a equação
  cúbica.
- **Armijo (retrocesso):** aceita `α` se `f(x_k − α g) ≤ f(x_k) − c α ‖g‖²`,
  senão `α ← ρ α` iniciando em `α = 1` (eq. 7.31 da Aula 10; ex.: `c=1e-4`,
  `ρ=0.5`).

## Método de Newton

```
Hf(x_k) d_k = ∇f(x_k)      (resolver o sistema, sem inverter H)
x_{k+1} = x_k − d_k
```

## Caso inicial (N = 2)

```
Q = [[2, 0.5], [0.5, 2]],  x0 = (1, 0)
```

- `∇f(x0) = Q x0 + x0⊙³ = (2, 0.5) + (1, 0) = (3, 0.5)`
- `Hf(x0) = Q + diag(3·1², 3·0²) = [[5, 0.5], [0.5, 2]]`

**1ª iteração: gradiente (α = 0.1)**
`x1 = x0 − 0.1·(3, 0.5) = (0.7, −0.05)`

**1ª iteração: Newton**
resolver `[[5,0.5],[0.5,2]] d = (3, 0.5)` → `d ≈ (0.5897, 0.1026)`;
`x1 = x0 − d ≈ (0.4103, −0.1026)`.

**Ordem local observada.** Para esta `f`, o Newton resolve exatamente a
parte quadrática; o primeiro termo não modelado é cúbico. Perto de `x* = 0`,
`Hf → Q` e
`x_{k+1} = 2 Q^{-1} x_k^{⊙3} + O(‖x_k‖^5)`,
logo `‖e_{k+1}‖ ≈ 2‖Q^{-1}‖ ‖e_k‖³`. Isso dá **ordem 3**. A garantia clássica
(quadrática) continua válida; os experimentos confirmam `p ≈ 3` para `N=2`.

## Generalização

`Q` tridiagonal `N×N` com `2` na diagonal e `0.5` nas sub/superdiagonais.
Número de condição: `κ(Q) = λmax/λmin`. Nesta família `κ` **satura em ≈ 3**
(`κ(2) = 1,67 → κ(∞) = 3,0`): para estudar condicionamento de verdade, os
experimentos usam a extensão `tridiag(2, β)` com `β ∈ {0,5; 0,9; 0,99}`
(`κ ≈ 3, 19, 167` para `N=50`; para `β=0,99`, o limite é `κ→199` quando
`N→∞`). Essa variação é uma extensão, pois o item (f) do enunciado
pede variação de `N` e `x0`, não de `κ` (este é item do Problema 7).
