# PI-6-TIME1 - Mercado, lembra?

Segmentação de usuários e predição de compra sobre o dataset **Instacart Market Basket** (`dados1/`).

**Documentação do Projeto:** [Abrir / Baixar PDF](./documentação%20projeto/Projeto%20Integrador%206%20-%20grupo%201.pdf)

## Fluxo

1. **Agrupamento** — transforma os dados numa tabela por usuário (uma linha por usuário) e agrupa com
   **KMeans** (distância euclidiana), depois de padronizar as características.
2. **Predição** (usando o cluster como característica), testando vários modelos:
   - **A — "vai comprar ou não"**: classifica se o usuário vai (re)comprar um produto em até H dias.
   - **B — "quando vai comprar"**: regressão dos dias até a próxima compra.

## Estrutura

| Arquivo | O que faz |
|---|---|
| `comum.py` | Pipeline compartilhado: limpeza, eventos e a tabela por usuário. |
| `agrupamento.py` | Tabela por usuário → KMeans → perfil dos segmentos. |
| `treinar_modelo.py` | Classificação "vai comprar ou não"; compara modelos. |
| `prever_quando.py` | Regressão "quando vai comprar"; compara modelos. |
| `modelos_comuns.py` | Os modelos testados (boosting, linear, floresta) e utilidades. |
| `notebooks/` | `agrupamento.ipynb` e `predicao.ipynb` — apresentação dos resultados. |

Pastas de dados (`dados1/`, `dados1_limpos/`) e de saída (`modelos1/`) ficam fora do git.

## Como rodar

Pré-requisitos: `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`.

```bash
# 1. agrupamento (gera dados1_limpos/clusters_usuarios.csv e os perfis)
python3 agrupamento.py                    # todos os usuários
python3 agrupamento.py --max-usuarios 20000   # amostra, mais rápido

# 2. predições (reaproveitam a limpeza e usam o cluster como feature)
python3 treinar_modelo.py --pular-limpeza
python3 prever_quando.py  --pular-limpeza
```

Opções úteis: `--pular-limpeza` reaproveita `dados1_limpos/`; `--max-usuarios 0` usa todos os
usuários (precisa de bastante memória); `--k N` fixa o número de clusters; `--sem-cluster` treina a
predição sem a característica de cluster (para comparar o ganho).

Saídas em `modelos1/`: `kmeans.joblib`, `perfil_clusters.csv`, `modelo_recompra.joblib`,
`modelo_quando.joblib` e os `metricas_*.json` com a comparação dos modelos.
