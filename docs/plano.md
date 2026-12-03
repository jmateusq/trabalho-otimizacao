# Plano de Trabalho: Problema 8, Gradiente e Newton

## 1. Escopo

- **Problema:** 8, Métodos do Gradiente e de Newton.
- **Função:** `f(x) = (1/2) xᵀQx + (1/4) Σ xᵢ⁴`, `Q` simétrica positiva definida.
- **Métodos:** gradiente (constante, exato, Armijo) vs. Newton.
- **Apresentação:** 03/12/2026.
- **Grupo:** 3 integrantes.

## 2. Organização do trabalho

O **contrato de interface** (seção 3) foi a principal dependência entre as tarefas.
Com as assinaturas definidas, teoria, implementação e experimentos puderam avançar
em paralelo. A integração foi feita em 02/12.

- Felipe desenvolveu a modelagem e a teoria a partir do enunciado.
- José implementou os métodos de otimização.
- André Fortes desenvolveu os experimentos e a análise numérica.

## 3. Contrato de interface

Assinaturas fixas (exemplo Python/NumPy):

- `f(x, Q) -> float`
- `grad(x, Q) -> vetor`
- `hess(x, Q) -> matriz`
- `gradiente(Q, x0, method, alpha, tol, max_iter) -> (x, hist)`
  - `method ∈ {"const","exact","armijo"}`
  - `hist`: `x` (pontos), `f`, `gnorm`, `alpha`, `iters`
- `newton(Q, x0, tol, max_iter) -> (x, hist)` (mesmo `hist`)
- `tridiagonal_Q(N) -> matriz`

## 4. Divisão em 3 eixos

| Aluno | Papel | Aulas | Itens | Entregável |
|-------|-------|-------|-------|-----------|
| **A** (Felipe) | Modelagem & Teoria | 1,2,9 | a,b,c(manual) | texto + slides |
| **B** (José) | Algoritmo & Implementação | 10+Newton | c,d | functions/gradient/newton |
| **C** (André Fortes) | Experimentação & Análise | 9,10 | e,f,g,h | experiments + gráficos |

### A: Modelagem & Teoria (Felipe)
- Derivar `∇f` e `Hf` passo a passo; justificar convexidade e `x*=0`.
- Calcular manualmente a 1ª iteração de Newton e do gradiente (α=0,1).
- Montar slides iniciais.

### B: Algoritmo & Implementação (José)
- Implementar `f`, `∇f`, `Hf`; gradiente const/exato/Armijo; Newton via `solve`.
- Critérios de parada combinados; generalizar para `N` (Q tridiagonal).
- Testar sozinho no caso inicial.

### C: Experimentação & Análise (André Fortes)
- Variar `N`, `x0` e `κ(Q)`; medir iterações, tempo, erro `‖xₖ−x*‖`.
- Gráficos `f`, `‖∇f‖`, erro (log) gradiente×Newton; discussão (item h).

## 5. Cronograma paralelo

| Quando | A | B (José) | C |
|--------|---|----------|---|
| 01/12 manhã | matemática + slides | functions/gradient/newton | stub.py + experiments.py |
| 01/12 tarde | revisar teoria | testar caso inicial | gráficos com stub |
| 02/12 manhã | **integração 30 min** (trocar stub pelo real, rodar main.py), todos | | |
| 02/12 tarde | ensaio 1 + perguntas | revisão do código | revisar gráficos |
| 03/12 manhã | ajustes + slides PDF + ensaio 2 | | |
| 03/12 | apresentação + demo | | |

## 6. Roteiro da apresentação (10 min)

1. **A (3 min):** problema, `f`, `∇f`, `Hf`, convexidade, `x*=0`; 1ª iteração manual.
2. **B (4 min):** métodos, código, sistema linear.
3. **C (3 min):** experimentos, gráficos, iterações/tempo/erro, conclusão.

## 7. Demonstração (5 a 10 min)

- `main.py` com parâmetros no topo (N, método, α, tol).
- Ensaiar: mudar `N`, trocar método, mudar `x0`, aumentar `κ`, mudar `α`.
- Guardar gráficos de referência para comparar após alteração.

## 8. Riscos

- **R1:** grupo de 3 (enunciado fala em duplas) → confirmar com o professor.
- **R2:** sem slide de Newton → Aula 10 define Newton como `Pk=[Hf]⁻¹`.
- **R3:** prazo curto → priorizar caso inicial + experimentos N e κ.
- **R4:** divergência do passo constante → `α < 2/λmax(Q)`; Armijo como padrão.
- **R5:** dependência entre eixos → resolvida pelo contrato + `stub.py`.
