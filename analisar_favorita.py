"""Análise exploratória da sazonalidade (Favorita): o que o modelo vai ter de aprender.

Usa as tabelas de preparar_favorita.py e, para investigar o pico de julho/2016 da cerveja, volta ao
train.csv (só as linhas da cerveja, de jun a ago/2016).

Medida de sazonalidade: "índice do mês" = vendas por dia do mês / média por dia do ano. 1,0 = mês
normal; 2,0 = o mês vende o dobro da média. Usa só anos completos (2013 a 2016). Dividir por dia evita
que fevereiro (28 dias) pareça fraco, e dezembro (30 dias na base, falta o 25/12) pareça mais fraco do que é.

Saídas em modelos_favorita/exploracao/ (PNGs e CSVs).

Uso:
    python3 analisar_favorita.py
    python3 analisar_favorita.py --pular-julho     # não lê o train.csv de novo
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FAMILIA_CERVEJA = "LIQUOR,WINE,BEER"
ANOS = [2013, 2014, 2015, 2016]
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def indice_sazonal(df, chave, col="vendas_liquidas"):
    """Índice do mês por `chave` (família ou produto), médio dos anos completos."""
    d = df[df.ano.isin(ANOS)].copy()
    d["por_dia"] = d[col] / d.dias_com_dados
    media_ano = d.groupby([chave, "ano"]).por_dia.transform("mean")
    d["indice"] = d.por_dia / media_ano.replace(0, np.nan)
    return d.groupby([chave, "mes_num"]).indice.mean().unstack()


def grafico_cerveja(fam, saida):
    c = fam[fam.family == FAMILIA_CERVEJA].copy()
    c["por_dia"] = c.vendas_liquidas / c.dias_com_dados
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for ano, g in c[c.ano <= 2017].groupby("ano"):
        g = g[g.completo | (ano < 2017)]          # agosto/2017 (15 dias) fica fora
        ax[0].plot(g.mes_num, g.vendas_liquidas / 1000, marker="o", label=str(ano))
        ax[1].plot(g.mes_num, g.por_dia / 1000, marker="o", label=str(ano))
    for a, t in zip(ax, ["Unidades vendidas por mês (mil)", "Unidades por dia (mil)"]):
        a.set_xticks(range(1, 13), MESES)
        a.set_title(f"{FAMILIA_CERVEJA}: {t}")
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(saida / "cerveja_mensal_por_ano.png", dpi=130)
    plt.close(fig)


def grafico_mapa(idx, saida, n=15):
    """Mapa de calor família x mês: as famílias mais sazonais (maior pico / menor vale)."""
    forca = (idx.max(axis=1) / idx.min(axis=1)).sort_values(ascending=False)
    top = idx.loc[forca.index[:n]]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(top.values, cmap="RdYlBu_r", vmin=.4, vmax=2.0, aspect="auto")
    ax.set_xticks(range(12), MESES)
    ax.set_yticks(range(len(top)), top.index)
    for i in range(top.shape[0]):
        for j in range(12):
            ax.text(j, i, f"{top.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="índice do mês (1,0 = normal)")
    ax.set_title(f"Sazonalidade das {n} famílias mais sazonais (anos 2013-2016)")
    fig.tight_layout()
    fig.savefig(saida / "sazonalidade_familias.png", dpi=130)
    plt.close(fig)
    return forca


def grafico_produtos_cerveja(prod, saida):
    cerv = prod[prod.family == FAMILIA_CERVEJA]
    idx = indice_sazonal(cerv, "item_nbr")
    vol = cerv[cerv.ano.isin(ANOS)].groupby("item_nbr").vendas_liquidas.sum()
    idx = idx.loc[vol.sort_values(ascending=False).index[:15]]
    fig, ax = plt.subplots(figsize=(9, 5))
    for item, linha in idx.iterrows():
        ax.plot(range(1, 13), linha.values, alpha=.7, label=str(item))
    ax.axhline(1, color="k", lw=.8)
    ax.set_xticks(range(1, 13), MESES)
    ax.set_title("Índice sazonal dos 15 produtos de cerveja/vinho que mais vendem")
    ax.legend(ncol=3, fontsize=6, title="item_nbr")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(saida / "sazonalidade_produtos_cerveja.png", dpi=130)
    plt.close(fig)


def investigar_julho(origem, itens_cerveja, saida):
    """Julho/2016 vendeu ~20% a mais que os vizinhos: foi um evento nos dias, em lojas ou em produtos?"""
    partes = []
    leitor = pd.read_csv(origem / "train.csv", usecols=["date", "store_nbr", "item_nbr", "unit_sales"],
                         dtype={"date": "string", "store_nbr": "int16", "item_nbr": "int32",
                                "unit_sales": "float32"}, chunksize=5_000_000)
    for p in leitor:
        p = p[p.item_nbr.isin(itens_cerveja) & (p.date >= "2016-05-15") & (p.date <= "2016-08-31")]
        if len(p):
            partes.append(p)
    d = pd.concat(partes)
    diario = d.groupby("date").unit_sales.sum()
    diario.to_csv(saida / "cerveja_diario_jun_ago_2016.csv")
    por_loja = d[d.date.str.startswith("2016-07")].groupby("store_nbr").unit_sales.sum()
    ref = d[d.date.str.startswith("2016-08")].groupby("store_nbr").unit_sales.sum()
    razao = (por_loja / ref).sort_values(ascending=False)
    por_item = d[d.date.str.startswith("2016-07")].groupby("item_nbr").unit_sales.sum()
    ref_i = d[d.date.str.startswith("2016-08")].groupby("item_nbr").unit_sales.sum()
    razao_i = (por_item / ref_i).replace(np.inf, np.nan).dropna().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(11, 4))
    diario.index = pd.to_datetime(diario.index)
    ax.plot(diario.index, diario.values / 1000)
    ax.set_title("Cerveja/vinho/licor: unidades por dia, 15/mai a 31/ago de 2016 (mil)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(saida / "cerveja_julho_2016_diario.png", dpi=130)
    plt.close(fig)

    print("\n--- Pico de julho/2016 (cerveja) ---")
    print("dias de maior venda:")
    print(diario.sort_values(ascending=False).head(8).round(0).to_string())
    print(f"\nmediana diária em jun: {diario['2016-06-01':'2016-06-30'].median():,.0f} | "
          f"jul: {diario['2016-07-01':'2016-07-31'].median():,.0f} | ago: {diario['2016-08-01':'2016-08-31'].median():,.0f}")
    print("\nlojas com maior razão julho/agosto:")
    print(razao.head(5).round(2).to_string())
    print("\nparticipação das 3 maiores lojas no total de julho: "
          f"{por_loja.sort_values(ascending=False).head(3).sum() / por_loja.sum():.1%}")
    print("\nprodutos com maior razão julho/agosto:")
    print(razao_i.head(5).round(2).to_string())
    return diario, razao, razao_i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=Path("dados_favorita"))
    ap.add_argument("--saida", type=Path, default=Path("modelos_favorita/exploracao"))
    ap.add_argument("--pular-julho", action="store_true")
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    agg = args.origem / "agregados"

    fam = pd.read_csv(agg / "familia_mes.csv")
    prod = pd.read_csv(agg / "produto_mes.csv")
    for d in (fam, prod):
        d["ano"] = d.mes.str[:4].astype(int)
        d["mes_num"] = d.mes.str[5:7].astype(int)

    grafico_cerveja(fam, args.saida)
    idx_fam = indice_sazonal(fam, "family")
    idx_fam.round(3).to_csv(args.saida / "indice_sazonal_familias.csv")
    forca = grafico_mapa(idx_fam, args.saida)
    print("famílias mais sazonais (pico/vale do índice) e mês do pico:")
    resumo = pd.DataFrame({"pico/vale": forca.round(2), "mes_pico": [MESES[int(idx_fam.loc[f].idxmax()) - 1] for f in forca.index],
                           "indice_pico": [idx_fam.loc[f].max().round(2) for f in forca.index]})
    print(resumo.head(12).to_string())
    print("\nfamílias com sazonalidade fraca (pico/vale < 1,3):",
          ", ".join(forca[forca < 1.3].index) or "nenhuma")

    cerv = idx_fam.loc[FAMILIA_CERVEJA]
    print("\nCerveja, índice por mês:", " ".join(f"{m}={v:.2f}" for m, v in zip(MESES, cerv)))
    anual = fam[(fam.family == FAMILIA_CERVEJA) & (fam.ano <= 2016)].groupby("ano").vendas_liquidas.sum()
    print("cerveja, total por ano:", anual.round(0).to_dict(), "| crescimento:",
          (anual.pct_change().dropna() * 100).round(1).to_dict())

    idx_prod = indice_sazonal(prod, "item_nbr")
    idx_prod.round(3).to_csv(args.saida / "indice_sazonal_produtos.csv")
    mes_pico = idx_prod.idxmax(axis=1).value_counts().sort_index()
    print("\nmês do pico por produto (nº de produtos):", {MESES[int(m) - 1]: int(n) for m, n in mes_pico.items()})
    grafico_produtos_cerveja(prod, args.saida)

    if not args.pular_julho:
        itens = set(prod[prod.family == FAMILIA_CERVEJA].item_nbr.unique())
        investigar_julho(args.origem, itens, args.saida)
    print(f"\nsaídas em {args.saida.resolve()}")


if __name__ == "__main__":
    main()
