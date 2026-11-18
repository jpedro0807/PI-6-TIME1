"""Prepara a base Corporación Favorita: lê o train.csv (125 milhões de linhas) em PARTES e agrega.

Por que agregar cedo: o train.csv tem ~5 GB e não cabe confortável na memória. Cada pedaço é
resumido para "produto x mês" (somando todas as lojas) e os resumos são somados no final.

Saídas (em dados_favorita/agregados/):
- produto_mes.csv   uma linha por (mês, produto): vendas líquidas, vendas brutas, devoluções, % em promoção
- familia_mes.csv   o mesmo somado por família (usa items.csv)
- meses.csv         por mês: quantos dias têm dados x quantos dias o mês tem, e se está completo

Cuidados:
- unit_sales pode ser negativo (devolução): guardamos vendas_brutas (só as positivas), devolucoes
  (só as negativas) e vendas_liquidas (a soma das duas), e a escolha do alvo fica para o modelo.
- onpromotion é vazio no começo da base: contamos separadamente as linhas COM informação de promoção,
  para não confundir "sem promoção" com "sem dado".
- Meses incompletos (ex.: agosto/2017 vai só até o dia 15; o dia 25/12 não existe na base): meses.csv
  traz dias_com_dados e dias_no_mes para o modelo poder normalizar ou descartar.

Uso:
    python3 preparar_favorita.py
    python3 preparar_favorita.py --origem dados_favorita --linhas-por-parte 5000000
"""
import argparse
import calendar
import time
from pathlib import Path

import numpy as np
import pandas as pd

ORIGEM = Path("dados_favorita")


def agregar_parte(parte):
    """Resume um pedaço do train.csv para (mês, produto)."""
    ym = parte["date"].str.slice(0, 7)
    promo = parte["onpromotion"].map({"True": 1, "False": 0})          # vazio vira NaN
    v = parte["unit_sales"].to_numpy(np.float64)
    tab = pd.DataFrame({
        "mes": ym.to_numpy(), "item_nbr": parte["item_nbr"].to_numpy(),
        "vendas_liquidas": v,
        "vendas_brutas": np.clip(v, 0, None),
        "devolucoes": np.clip(v, None, 0),
        "linhas": 1,                                                     # (loja, dia) com registro
        "linhas_com_info_promo": promo.notna().to_numpy().astype(np.int32),
        "linhas_em_promo": promo.fillna(0).to_numpy().astype(np.int32),
    })
    agregado = tab.groupby(["mes", "item_nbr"], as_index=False).sum()
    return agregado, set(parte["date"].unique())


def ler_train(caminho, linhas_por_parte):
    partes, datas = [], set()
    t0, lidas = time.time(), 0
    leitor = pd.read_csv(caminho, usecols=["date", "item_nbr", "unit_sales", "onpromotion"],
                         dtype={"date": "string", "item_nbr": "int32", "unit_sales": "float32",
                                "onpromotion": "string"},
                         chunksize=linhas_por_parte)
    for i, parte in enumerate(leitor, 1):
        ag, d = agregar_parte(parte)
        partes.append(ag)
        datas |= d
        lidas += len(parte)
        if i % 10 == 0:                                                  # junta de vez em quando: memória baixa
            partes = [pd.concat(partes).groupby(["mes", "item_nbr"], as_index=False).sum()]
        print(f"  {lidas:>12,} linhas lidas | {(time.time() - t0) / 60:.1f} min", flush=True)
    total = pd.concat(partes).groupby(["mes", "item_nbr"], as_index=False).sum()
    return total, datas, lidas


def tabela_meses(datas):
    """Dias com dados x dias do mês. O mês é 'completo' só se todos os dias do calendário existem."""
    d = pd.Series(sorted(datas))
    dias = d.str.slice(0, 7).value_counts().sort_index()
    m = pd.DataFrame({"mes": dias.index, "dias_com_dados": dias.values})
    m["dias_no_mes"] = [calendar.monthrange(int(x[:4]), int(x[5:7]))[1] for x in m.mes]
    m["completo"] = m.dias_com_dados == m.dias_no_mes
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=ORIGEM, help="pasta com train.csv, items.csv...")
    ap.add_argument("--saida", type=Path, default=None, help="padrão: <origem>/agregados")
    ap.add_argument("--linhas-por-parte", type=int, default=5_000_000)
    args = ap.parse_args()
    saida = args.saida or args.origem / "agregados"
    saida.mkdir(parents=True, exist_ok=True)

    print("lendo train.csv em partes...")
    prod_mes, datas, n = ler_train(args.origem / "train.csv", args.linhas_por_parte)
    print(f"{n:,} linhas -> {len(prod_mes):,} linhas produto x mês")

    meses = tabela_meses(datas)
    itens = pd.read_csv(args.origem / "items.csv")
    prod_mes = prod_mes.merge(itens, on="item_nbr", how="left")
    prod_mes["frac_promo"] = (prod_mes.linhas_em_promo / prod_mes.linhas_com_info_promo.replace(0, np.nan))
    prod_mes = prod_mes.merge(meses[["mes", "dias_com_dados", "dias_no_mes", "completo"]], on="mes")

    soma = ["vendas_liquidas", "vendas_brutas", "devolucoes", "linhas", "linhas_com_info_promo", "linhas_em_promo"]
    fam_mes = prod_mes.groupby(["mes", "family"], as_index=False)[soma].sum()
    fam_mes["frac_promo"] = fam_mes.linhas_em_promo / fam_mes.linhas_com_info_promo.replace(0, np.nan)
    fam_mes = fam_mes.merge(meses, on="mes")

    prod_mes.to_csv(saida / "produto_mes.csv", index=False)
    fam_mes.to_csv(saida / "familia_mes.csv", index=False)
    meses.to_csv(saida / "meses.csv", index=False)

    # olhar o volume por mês ANTES de modelar (lição do Instacart: artefatos de calendário enganam)
    print("\nvolume total por mês (todas as lojas) e cobertura de dias:")
    tot = prod_mes.groupby("mes")[["vendas_liquidas", "devolucoes"]].sum().join(meses.set_index("mes"))
    print(tot.round(0).to_string())
    cerv = fam_mes[fam_mes.family == "LIQUOR,WINE,BEER"].set_index("mes")
    print("\nLIQUOR,WINE,BEER por mês:")
    print(cerv[["vendas_liquidas", "dias_com_dados", "frac_promo"]].round(3).to_string())
    print(f"\nsaídas em {saida.resolve()}")


if __name__ == "__main__":
    main()
