"""Pipeline compartilhado do projeto (dataset Instacart / dados1).

Reúne a limpeza dos dados brutos, a montagem dos eventos (um por usuário×produto×pedido) e a
construção da "tabelona" por usuário. É importado por:
    - agrupamento.py      (tabela por usuário -> KMeans)
    - treinar_modelo.py   (classificação: "vai comprar ou não")
    - prever_quando.py    (regressão: "quando vai comprar")

Os dados não têm datas reais: "dia" é relativo ao primeiro pedido de cada usuário, reconstruído
somando `days_since_prior_order` (limitado a 30). Também não há quantidade nem preço: o item só está
ou não no pedido.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ORIGEM = Path("dados1")
DESTINO = Path("dados1_limpos")
SAIDA = Path("modelos1")
SEMENTE = 42

# departamentos (dados1/departments.csv): 1..21
DEPARTAMENTOS = list(range(1, 22))


def etapa(texto):
    print(f"\n=== {texto} ===", flush=True)


# ---------------------------------------------------------------- leitura / limpeza
def ler(pasta, nome, obrigatorio=True):
    caminho = next((p for p in pasta.iterdir() if p.name.lower() == nome.lower()), None)
    if caminho is None:
        if obrigatorio:
            raise FileNotFoundError(f"{nome} não encontrado em {pasta.resolve()}.")
        return None
    df = pd.read_csv(caminho)
    df.columns = df.columns.str.strip().str.lower()
    return df


def exigir(df, nome, colunas):
    faltam = [c for c in colunas if c not in df.columns]
    if faltam:
        raise ValueError(f"{nome} sem as colunas {faltam}. Colunas encontradas: {list(df.columns)}")


def limpar(origem=ORIGEM, destino=DESTINO):
    """Limpa os CSVs brutos de `origem` e salva pedidos/itens/produtos em `destino`."""
    destino.mkdir(exist_ok=True)
    pedidos = ler(origem, "orders.csv")
    exigir(pedidos, "orders.csv", ["order_id", "user_id", "order_number", "order_dow", "order_hour_of_day", "days_since_prior_order"])
    prior = ler(origem, "order_products__prior.csv")
    exigir(prior, "order_products__prior.csv", ["order_id", "product_id", "add_to_cart_order"])
    train = ler(origem, "order_products__train.csv", obrigatorio=False)
    produtos = ler(origem, "products.csv")
    exigir(produtos, "products.csv", ["product_id", "aisle_id", "department_id"])
    itens = pd.concat([prior, train], ignore_index=True) if train is not None else prior
    print(f"brutos: {len(pedidos):,} pedidos, {pedidos.user_id.nunique():,} usuários, {len(itens):,} itens, {len(produtos):,} produtos")

    n0 = len(itens)
    itens = itens.drop_duplicates(["order_id", "product_id"]).dropna(subset=["order_id", "product_id"])
    itens = itens[itens.product_id.isin(produtos.product_id) & itens.order_id.isin(pedidos.order_id)]
    # pedidos do conjunto "test" não têm itens nos dados públicos; sem itens não servem
    pedidos = pedidos[pedidos.order_id.isin(itens.order_id)].drop_duplicates("order_id")
    print(f"itens: {n0:,} -> {len(itens):,} | pedidos com itens: {len(pedidos):,}")

    pedidos = pedidos.sort_values(["user_id", "order_number"]).reset_index(drop=True)
    pedidos = pedidos.rename(columns={"days_since_prior_order": "dias_desde_pedido_anterior"})
    pedidos["dia"] = pedidos.groupby("user_id").dias_desde_pedido_anterior.transform(lambda s: s.fillna(0).cumsum())
    pedidos = pedidos[["order_id", "user_id", "order_number", "order_dow", "order_hour_of_day", "dias_desde_pedido_anterior", "dia"]]
    produtos = produtos.drop_duplicates("product_id")[["product_id", "aisle_id", "department_id"]]

    pedidos.to_csv(destino / "pedidos.csv", index=False)
    itens[["order_id", "product_id", "add_to_cart_order"]].to_csv(destino / "itens.csv", index=False)
    produtos.to_csv(destino / "produtos.csv", index=False)
    print(f"dados limpos salvos em {destino.resolve()}")
    return pedidos, itens, produtos


def carregar_limpos(destino=DESTINO):
    pedidos = pd.read_csv(destino / "pedidos.csv")
    itens = pd.read_csv(destino / "itens.csv", dtype={"order_id": "int32", "product_id": "int32", "add_to_cart_order": "int16"})
    return pedidos, itens, pd.read_csv(destino / "produtos.csv")


def amostrar_usuarios(pedidos, itens, max_usuarios):
    """Reduz para uma amostra de `max_usuarios` usuários (0 = todos). Mantém itens coerentes."""
    if max_usuarios and pedidos.user_id.nunique() > max_usuarios:
        sorteados = np.random.default_rng(SEMENTE).choice(pedidos.user_id.unique(), max_usuarios, replace=False)
        pedidos = pedidos[pedidos.user_id.isin(sorteados)]
        itens = itens[itens.order_id.isin(pedidos.order_id)]
        print(f"amostra de {max_usuarios:,} usuários (use --max-usuarios 0 para usar todos)")
    return pedidos, itens


# ---------------------------------------------------------------- tabela por usuário
def tabela_usuarios(pedidos, itens, produtos):
    """Uma linha por usuário, com características agregadas (a "tabelona" do agrupamento).

    Comportamento + mistura por departamento (fração dos itens do usuário em cada departamento).
    """
    it = itens.merge(pedidos[["order_id", "user_id", "order_number"]], on="order_id")
    it = it.merge(produtos[["product_id", "department_id"]], on="product_id", how="left")

    # repetição: para cada (usuário, produto), a partir da 2ª compra conta como recompra
    it = it.sort_values(["user_id", "product_id", "order_number"])
    recompra = it.groupby(["user_id", "product_id"], sort=False).cumcount() > 0

    g = it.groupby("user_id")
    tab = pd.DataFrame({
        "total_itens": g.size(),
        "n_produtos_distintos": g.product_id.nunique(),
        "taxa_recompra": recompra.groupby(it.user_id).mean(),
    })

    ped_g = pedidos.groupby("user_id")
    tab["n_pedidos"] = ped_g.order_id.nunique()
    tab["dias_entre_pedidos_medio"] = ped_g.dias_desde_pedido_anterior.mean()
    tab["dias_entre_pedidos_std"] = ped_g.dias_desde_pedido_anterior.std()
    tab["dias_como_cliente"] = ped_g.dia.max()
    tab["hora_media"] = ped_g.order_hour_of_day.mean()
    tab["frac_fim_de_semana"] = ped_g.order_dow.apply(lambda s: s.isin([0, 6]).mean())
    tab["itens_por_pedido_medio"] = tab.total_itens / tab.n_pedidos

    # fração de itens por departamento
    dep = it.groupby(["user_id", "department_id"]).size().unstack(fill_value=0)
    dep = dep.reindex(columns=DEPARTAMENTOS, fill_value=0)
    dep = dep.div(dep.sum(axis=1).replace(0, 1), axis=0)
    dep.columns = [f"frac_dep_{int(c)}" for c in dep.columns]

    tab = tab.join(dep)
    tab["dias_entre_pedidos_std"] = tab.dias_entre_pedidos_std.fillna(0)
    tab = tab.drop(columns=["total_itens"]).reset_index()

    comportamento = ["n_pedidos", "itens_por_pedido_medio", "n_produtos_distintos",
                     "dias_entre_pedidos_medio", "dias_entre_pedidos_std", "dias_como_cliente",
                     "hora_media", "frac_fim_de_semana", "taxa_recompra"]
    colunas_cluster = comportamento + [c for c in tab.columns if c.startswith("frac_dep_")]
    return tab, colunas_cluster


def juntar_cluster(ev, caminho_clusters):
    """Junta o rótulo de cluster (coluna `cluster`) por usuário. Faltante vira -1."""
    caminho = Path(caminho_clusters)
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode agrupamento.py antes (gera clusters_usuarios.csv).")
    clusters = pd.read_csv(caminho)[["user_id", "cluster"]]
    ev = ev.merge(clusters, on="user_id", how="left")
    ev["cluster"] = ev["cluster"].fillna(-1).astype("int16")
    return ev


# ---------------------------------------------------------------- eventos (item a item)
def montar_eventos(pedidos, itens, produtos, max_usuarios=0):
    """Um evento por item de cada pedido, com características que usam só o passado do usuário."""
    pedidos, itens = amostrar_usuarios(pedidos, itens, max_usuarios)

    ultimo_dia = pedidos.groupby("user_id").dia.max().rename("ultimo_dia")
    ev = itens.merge(pedidos.rename(columns={"order_dow": "dia_semana", "order_hour_of_day": "hora",
                                             "dias_desde_pedido_anterior": "dias_desde_ultima_visita",
                                             "dia": "dias_desde_primeira_visita"}),
                     on="order_id").merge(produtos, on="product_id", how="left")
    ev = ev.merge(ultimo_dia, on="user_id")
    ev["tamanho_cesta"] = ev.groupby("order_id").product_id.transform("size")
    ev["posicao_relativa"] = ev.add_to_cart_order / ev.tamanho_cesta

    ev = ev.sort_values(["user_id", "product_id", "order_number"]).reset_index(drop=True)
    par = ev.groupby(["user_id", "product_id"], sort=False)
    dia = ev.dias_desde_primeira_visita
    ev["dias_ate_proxima"] = par.dias_desde_primeira_visita.shift(-1) - dia      # alvo (só olha o futuro)
    ev["compras_par_antes"] = par.cumcount()
    antes = ev.compras_par_antes.where(ev.compras_par_antes > 0)
    ev["dias_desde_anterior_par"] = dia - par.dias_desde_primeira_visita.shift(1)
    ev["pedidos_desde_anterior_par"] = ev.order_number - par.order_number.shift(1)
    ev["intervalo_medio_par"] = (dia - par.dias_desde_primeira_visita.transform("min")) / antes
    ev["taxa_recompra_par"] = ev.compras_par_antes / (ev.order_number - 1).where(ev.order_number > 1)
    return ev


def separar_usuarios(ev, teste_frac):
    """Divide os eventos por usuário (os de teste não aparecem no treino) e calcula a popularidade do
    produto a partir do treino. Não aplica alvo nem filtro de elegibilidade — isso cabe a cada tarefa."""
    usuarios = ev.user_id.unique()
    teste_u = np.random.default_rng(SEMENTE).choice(usuarios, int(len(usuarios) * teste_frac), replace=False)
    em_teste = ev.user_id.isin(teste_u)
    treino, teste = ev[~em_teste].copy(), ev[em_teste].copy()
    popularidade = treino.product_id.value_counts() / max(len(treino), 1)
    for df in (treino, teste):
        df["popularidade_produto"] = df.product_id.map(popularidade).fillna(0)
    return treino, teste
