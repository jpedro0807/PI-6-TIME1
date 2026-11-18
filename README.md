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
| `baixar_favorita.py` | Baixa a base do Kaggle (CLI `kaggle`) e extrai em `dados_favorita/`. |
| `preparar_favorita.py` | Lê o `train.csv` em partes e gera as tabelas produto × mês e família × mês. |
| `notebooks/apresentacao.ipynb` | A história do projeto (será atualizada com a base Favorita). |

`dados_favorita/` fica fora do git (~5 GB).

## Como rodar

```bash
python3 baixar_favorita.py     # precisa do token do Kaggle em ~/.kaggle/
python3 preparar_favorita.py   # gera dados_favorita/agregados/
```

Por que ler em partes: o `train.csv` tem 125 milhões de linhas (~5 GB); cada parte é resumida para
(mês, produto) antes da próxima ser lida, então a memória fica baixa.
