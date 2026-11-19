# PI-6-TIME1 - Mercado, lembra?

Previsão de vendas **por produto e por família** (quanto vende e em que época do ano) sobre a base
**Corporación Favorita** (Kaggle), para o mercado planejar estoque e entender tendências.
A cerveja (família `LIQUOR,WINE,BEER`) é o exemplo em destaque.

O projeto começou com a base Instacart (segmentação de clientes e recompra). Ela não tem datas nem
quantidade, então não permite prever época do ano; por isso a base foi trocada. A história dessa
primeira fase está em [`notebooks/apresentacao.ipynb`](./notebooks/apresentacao.ipynb), e os scripts
antigos continuam no histórico do git.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `main.py` | Roda tudo, por etapas: `preparar`, `escolher`, `checar`, `prever`. |
| `pipeline.py` | Dados: lê o `train.csv` em partes, monta produto × mês e as características. |
| `treinamento.py` | Modelos, métricas, **regras de escolha do modelo**, checagem e previsão. |
| `baixar_favorita.py` | Baixa a base do Kaggle (CLI `kaggle`) e extrai em `dados_favorita/`. |
| `analisar_favorita.py` | Análise exploratória da sazonalidade (gráficos em `modelos_favorita/exploracao/`). |
| `notebooks/verificacao_modelo.ipynb` | **Checagem**: o modelo previu certo? Real × previsto, por mês, família, produto e distância. |
| `notebooks/apresentacao.ipynb` | A história completa: fase Instacart (seções 1–8) e fase Favorita (seção 9). |
| `app.py` | Interface simples (Flask) para consultar a previsão por família e produto. |
| `slides/` | Slides em HTML gerados por `slides/gerar_slides.py`. |

`dados_favorita/` fica fora do git (~5 GB).

## Períodos (nada é embaralhado)

```
2013-01 ....... 2015-08 | 2015-09 ... 2016-08 | 2016-09 ... 2017-08 | 2017-09 ... 2018-08
treino da escolha       | VALIDAÇÃO (escolha) | CHECAGEM            | PREVISÃO
treino da checagem ------------------------->|
treino final ---------------------------------------------------->|
```

1. **Escolha:** todos os candidatos (gradient boosting Poisson, floresta, Ridge em log, média
   boosting+floresta) e os baselines (mesmo mês do ano anterior, média de 3 e de 12 meses) são treinados
   até 2015-08 e medidos na validação. Regras (em `treinamento.py`): menor WAPE família × mês; elimina
   |viés| > 10%; precisa ganhar do melhor baseline; empate (< 0,5 ponto) fica o mais simples.
   Tudo registrado em `modelos_favorita/decisao_modelo.json`.
2. **Checagem:** só o escolhido, treinado até 2016-08, comparado com o real de set/2016 a ago/2017
   (real × previsto por mês, por família e da cerveja; `checagem*.csv`, `checagem.json`, gráfico).
3. **Previsão:** o escolhido, treinado com tudo, prevê set/2017 a ago/2018
   (`previsao_produtos_12m.csv`, `previsao_familias_12m.csv`).

Previsão direta: um modelo por distância (1 a 12 meses). Unidade: vendas **por dia** do mês
(dezembro tem 30 dias na base — falta o 25/12 — e ago/2017 só 15).

## Como rodar

Pré-requisitos: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `flask`, `jupyter` (e `kaggle` para baixar).

```bash
python3 baixar_favorita.py               # precisa do token do Kaggle em ~/.kaggle/
python3 main.py --etapas preparar        # uma vez: train.csv -> agregados (~2 min, leitura em partes)
python3 analisar_favorita.py             # opcional: gráficos de sazonalidade
python3 main.py                          # escolher + checar + prever
python3 main.py --horizontes 1 6 12 --arvores 30   # teste rápido (não serve para decidir)
python3 slides/gerar_slides.py           # slides com os números da última rodada
python3 app.py                           # interface em http://127.0.0.1:8050
```

**Treino para todos os produtos:** cada horizonte treina com todos os produtos que já existiam na origem
(~3,7 mil na checagem, ~4 mil na previsão final). A cerveja é só o destaque dos relatórios.

**Por que não PR-AUC:** precision-recall avalia modelos de Sim/Não (o modelo A do Instacart, seções 4.3–4.4
do notebook). Aqui o modelo prevê quantas unidades vão vender, então o erro é medido em volume (WAPE e viés).

Rode um treino por vez: a floresta usa todos os núcleos.
