# PI-6-TIME1 - Mercado, lembra?

Previsão de vendas **por produto e por família** (quanto vende e em que época do ano) sobre a base
**Corporación Favorita** (Kaggle), para o mercado planejar estoque e entender tendências.
A cerveja (família `LIQUOR,WINE,BEER`) é o exemplo em destaque.

**Documentação do Projeto:** [Abrir / Baixar PDF](./documentação%20projeto/Projeto%20Integrador%206%20-%20grupo%201.pdf)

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
| `graficos_modelo.py` | Gráficos da escolha (validação por distância) e da margem de erro (checagem por produto e família). |
| `app.py` | **Dashboard** (Dash + Plotly): filtra por família e produto; previsão × real na checagem, erro do ano, erro mês a mês, viés, pico, erro por distância e tabela de produtos. |
| `slides/` | Slides em HTML gerados por `slides/gerar_slides.py`. |

`dados_favorita/` fica fora do git (~5 GB).

## Períodos (nada é embaralhado)

```
2013-01 ....... 2015-08 | 2015-09 ... 2016-08 | 2016-09 ... 2017-08 | 2017-09 ... 2018-08
treino da escolha       | VALIDAÇÃO (escolha) | CHECAGEM            | PREVISÃO
treino da checagem ------------------------->|
treino final ---------------------------------------------------->|
```

1. **Escolha:** todos os candidatos (gradient boosting Poisson, floresta, floresta em proporção,
   Ridge em log, média boosting+floresta) e os baselines (mesmo mês do ano anterior, média de 3 e de 12 meses, nível × época
   da família, e a média entre mesmo mês do ano anterior e 12 meses) são treinados até 2014-08 e 2015-08
   e medidos na validação. Regras (em `treinamento.py`), aplicadas **para cada distância h**: menor WAPE
   família × mês; elimina |viés| > 10%; precisa ganhar do melhor baseline; empate (< 0,5 ponto) fica o
   mais simples. Tudo registrado em `modelos_favorita/decisao_modelo.json`.
2. **Checagem:** só o escolhido, treinado até 2016-08, comparado com o real de set/2016 a ago/2017
   (real × previsto por mês, por família e da cerveja; `checagem*.csv`, `checagem.json`, gráfico).
3. **Previsão:** o escolhido, treinado com tudo, prevê set/2017 a ago/2018
   (`previsao_produtos_12m.csv`, `previsao_familias_12m.csv`).

Previsão direta: um modelo por distância (1 a 12 meses). Unidade: vendas **por dia** do mês
(dezembro tem 30 dias na base — falta o 25/12 — e ago/2017 só 15).

## Como rodar

Pré-requisitos: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `dash`, `plotly`, `jupyter` (e `kaggle` para baixar).

```bash
python3 baixar_favorita.py               # precisa do token do Kaggle em ~/.kaggle/
python3 main.py --etapas preparar        # uma vez: train.csv -> agregados (~2 min, leitura em partes)
python3 analisar_favorita.py             # opcional: gráficos de sazonalidade
python3 main.py                          # escolher + checar + prever
python3 main.py --horizontes 1 6 12 --arvores 30   # teste rápido (não serve para decidir)
python3 graficos_modelo.py               # gráficos da escolha e da margem de erro
python3 slides/gerar_slides.py           # slides com os números da última rodada
python3 app.py                           # dashboard em http://127.0.0.1:8050
```

**Treino para todos os produtos:** cada horizonte treina com todos os produtos que já existiam na origem
(~3,7 mil na checagem, ~4 mil na previsão final). A cerveja é só o destaque dos relatórios.

**Por que não PR-AUC:** precision-recall avalia modelos de Sim/Não (o modelo A do Instacart, seções 4.3–4.4
do notebook). Aqui o modelo prevê quantas unidades vão vender, então o erro é medido em volume (WAPE e viés).

Rode um treino por vez: a floresta usa todos os núcleos.

## Lições aprendidas (fase Favorita)

| Problema | Causa | Correção |
|---|---|---|
| 1ª rodada: "média de 3 meses" ganhou de tudo; dezembro da cerveja −48% | Meses sem registro (jan–mai/2015, jun/2014) lidos como venda zero | Buracos viram NaN; baseline sazonal da família; validação em 2 anos |
| 2ª rodada: de novo a média de 3 meses, REPROVADA na checagem | Uma escolha só para todas as distâncias | Escolha por distância h (as mesmas regras, um vencedor por h) → APROVADO |
| Escolher o modelo olhando o ano de teste | Vazamento: a prova usada para escolher | Validação separada + checagem só do escolhido |
| Ridge com viés de +169% | Promoção padronizada e crescimento sem limite | Promoção em 0–1, crescimento limitado a 0–5, alvo em log da variação; a regra R2 ainda a elimina |
| Teste rápido (3 horizontes) escolheu a média de 3 meses | Sem dezembro na validação | Decidir só com os 12 meses |
| Floresta de h=8 prevê venda de produtos parados | Nenhuma característica de "parado há quanto tempo" | 3ª rodada: `meses_sem_venda` (abril/2018 da cerveja 205k → 202k; ajudou pouco) |
| Teste rápido: "média ano anterior + 12 meses" parecia sempre melhor | Comparada sem a média de 3 meses | Entrou nas regras e **não foi escolhida**; é a melhor na checagem (6,1% × 6,6%), mas a checagem não pode decidir |
| Modelos de ML perdiam para as regras simples em quase todo h | Aprendiam o volume (0,1 a 5.000 por dia): a árvore gasta os cortes separando a escala | 4ª rodada: **floresta em proporção** (alvo = y ÷ média 12m, peso = escala) entrou como candidata e **não foi escolhida** (14,2% × 13,8% da floresta); um modelo único para todos os h também não ganhou |
| Teste rápido dizia que a floresta em proporção ganhava em h=8 (8,1%) | O script de teste usava o real para converter "por dia" em "total do mês" e zerava a previsão de quem não vendeu (vazamento) | A rodada oficial do `main.py` (sem o erro) deu 9,9% e decidiu; teste rápido nunca substitui a rodada oficial |
| Treinar/escolher por família (teste) | Ideia: cada família tem o seu padrão (cerveja sazonal, básicos estáveis) | Escolhendo na validação e medindo na checagem: regra por família 7,3%, floresta por família 6,8%, as duas 7,6% — todas **piores** que a escolha geral (6,6%). Com 2 anos de validação, 72 escolhas por família viram sorte (sobreajuste). Mantida a escolha geral |
| Família PREPARED FOODS com erro de +65% | 39% do volume veio de códigos de produto novos, que substituíram os antigos | Comparar com o real da família inteira: +1% (`graficos_modelo.py`) |
| Gráfico sem dezembros | Filtro "mês completo" (dezembro tem 30 dias na base) | Filtro por `dias_com_dados >= 28` |
