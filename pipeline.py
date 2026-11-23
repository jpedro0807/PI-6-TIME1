"""PIPELINE DE DADOS (Favorita): do train.csv bruto até as tabelas que os modelos recebem.

Etapas:
1. preparar()        lê o train.csv (125 milhões de linhas, ~5 GB) em PARTES e agrega por produto x mês.
                     Por que em partes: o arquivo inteiro não cabe com folga na memória; cada parte é
                     resumida para (mês, produto) e descartada antes de ler a próxima.
2. carregar()        monta a matriz produto x mês de vendas POR DIA (todas as lojas somadas) e marca
                     os meses sem registro de cada família como NaN (não como venda zero).
3. calendario()      nº de feriados e de eventos nacionais por mês (holidays_events.csv).
4. montar()          uma linha por produto com as características conhecidas num mês de ORIGEM,
                     para prever o mês origem + h.
5. tabela_treino()   empilha todas as origens de um período de treino.

Por que "por dia": dezembro tem 30 dias na base (falta o 25/12, lojas fechadas), fevereiro 28 e
agosto/2017 só 15. Comparar totais do mês misturaria "mês curto" com "vendeu pouco".

Cuidados com os dados (vistos na análise exploratória):
- unit_sales negativo = devolução: guardamos bruto, devolução e líquido. As devoluções são 0,013% do volume,
  então o alvo é a venda líquida (negativa vira 0).
- onpromotion é vazio até mar/2014: a % de promoção só conta linhas COM informação (vazio != sem promoção).
"""
import calendar as cal_mod
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ORIGEM = Path("dados_favorita")
AGREGADOS = ORIGEM / "agregados"
MESES_ORIGEM_MIN = 6           # as primeiras origens precisam de algum histórico para as médias
PRIMEIRO_MES = pd.Period("2013-01", "M")
LIMITE_BURACO = 0.5            # família x mês abaixo de 50% da mediana móvel = mês sem registro
# média de uma janela sem nenhum dado (produto recém-lançado) dá NaN de propósito; o aviso só polui a saída
warnings.filterwarnings("ignore", message="Mean of empty slice")


# ---------------------------------------------------------------- 1. preparar (train.csv -> produto x mês)
def _agregar_parte(parte):
    promo = parte["onpromotion"].map({"True": 1, "False": 0})            # vazio -> NaN (sem informação)
    v = parte["unit_sales"].to_numpy(np.float64)
    tab = pd.DataFrame({
        "mes": parte["date"].str.slice(0, 7).to_numpy(), "item_nbr": parte["item_nbr"].to_numpy(),
        "vendas_liquidas": v, "vendas_brutas": np.clip(v, 0, None), "devolucoes": np.clip(v, None, 0),
        "linhas": 1,
        "linhas_com_info_promo": promo.notna().to_numpy().astype(np.int32),
        "linhas_em_promo": promo.fillna(0).to_numpy().astype(np.int32),
    })
    return tab.groupby(["mes", "item_nbr"], as_index=False).sum(), set(parte["date"].unique())


def preparar(origem=ORIGEM, linhas_por_parte=5_000_000):
    """Gera agregados/produto_mes.csv, familia_mes.csv e meses.csv a partir do train.csv."""
    saida = origem / "agregados"
    saida.mkdir(parents=True, exist_ok=True)
    partes, datas, lidas, t0 = [], set(), 0, time.time()
    leitor = pd.read_csv(origem / "train.csv", usecols=["date", "item_nbr", "unit_sales", "onpromotion"],
                         dtype={"date": "string", "item_nbr": "int32", "unit_sales": "float32",
                                "onpromotion": "string"}, chunksize=linhas_por_parte)
    for i, parte in enumerate(leitor, 1):
        ag, d = _agregar_parte(parte)
        partes.append(ag)
        datas |= d
        lidas += len(parte)
        if i % 10 == 0:                                                   # junta de tempos em tempos: memória baixa
            partes = [pd.concat(partes).groupby(["mes", "item_nbr"], as_index=False).sum()]
        print(f"  {lidas:>12,} linhas lidas | {(time.time() - t0) / 60:.1f} min", flush=True)
    prod = pd.concat(partes).groupby(["mes", "item_nbr"], as_index=False).sum()

    dias = pd.Series(sorted(datas)).str.slice(0, 7).value_counts().sort_index()
    meses = pd.DataFrame({"mes": dias.index, "dias_com_dados": dias.values})
    meses["dias_no_mes"] = [cal_mod.monthrange(int(m[:4]), int(m[5:]))[1] for m in meses.mes]
    meses["completo"] = meses.dias_com_dados == meses.dias_no_mes

    prod = prod.merge(pd.read_csv(origem / "items.csv"), on="item_nbr", how="left")
    prod["frac_promo"] = prod.linhas_em_promo / prod.linhas_com_info_promo.replace(0, np.nan)
    prod = prod.merge(meses, on="mes")
    soma = ["vendas_liquidas", "vendas_brutas", "devolucoes", "linhas", "linhas_com_info_promo", "linhas_em_promo"]
    fam = prod.groupby(["mes", "family"], as_index=False)[soma].sum()
    fam["frac_promo"] = fam.linhas_em_promo / fam.linhas_com_info_promo.replace(0, np.nan)
    fam = fam.merge(meses, on="mes")
    prod.to_csv(saida / "produto_mes.csv", index=False)
    fam.to_csv(saida / "familia_mes.csv", index=False)
    meses.to_csv(saida / "meses.csv", index=False)
    print(f"{lidas:,} linhas -> {len(prod):,} linhas produto x mês | meses incompletos: "
          f"{', '.join(meses[~meses.completo].mes)}")


# ---------------------------------------------------------------- 2. matriz produto x mês
class Dados:
    """Tudo o que os modelos precisam, já em matrizes (produto x mês)."""

    def __init__(self, origem=ORIGEM):
        agg = origem / "agregados"
        if not (agg / "produto_mes.csv").exists():
            raise FileNotFoundError("faltam os agregados: rode `python3 main.py --etapas preparar` antes")
        prod = pd.read_csv(agg / "produto_mes.csv", usecols=["mes", "item_nbr", "vendas_liquidas", "frac_promo",
                                                             "family", "class", "perishable", "dias_com_dados"])
        self.meses = pd.read_csv(agg / "meses.csv")
        self.lista = list(self.meses.mes)                       # 2013-01 ... 2017-08
        self.dias_com_dados = self.meses.set_index("mes").dias_com_dados
        self.itens = (prod.drop_duplicates("item_nbr").set_index("item_nbr")[["family", "class", "perishable"]]
                      .sort_index())
        self.itens["familia"] = self.itens.family.astype("category").cat.codes
        pos = pd.Series(np.arange(len(self.itens)), index=self.itens.index)
        i = pos.loc[prod.item_nbr].to_numpy()
        t = prod.mes.map({m: k for k, m in enumerate(self.lista)}).to_numpy()
        self.M = np.full((len(self.itens), len(self.lista)), np.nan)        # vendas por dia
        self.M[i, t] = np.clip(prod.vendas_liquidas / prod.dias_com_dados, 0, None)
        self.P = np.full_like(self.M, np.nan)                               # % das vendas em promoção
        self.P[i, t] = prod.frac_promo
        # 1º mês com venda = "lançamento". Antes dele o produto não existia (NaN); depois, mês sem linha = 0.
        self.primeira = np.argmax(~np.isnan(self.M), axis=1)
        for k in range(len(self.M)):
            self.M[k, self.primeira[k]:] = np.nan_to_num(self.M[k, self.primeira[k]:])
        self._marcar_buracos()
        self.feriados, self.eventos = calendario(origem)

    def _marcar_buracos(self):
        """Meses em que uma família inteira quase não tem registro viram "sem dado" (NaN), não venda zero.

        Na 1ª rodada completa, 12 famílias tinham meses vazios (ex.: PRODUCE, PET SUPPLIES e outras de jan a
        mai/2015; quase todas em jun/2014) e BEVERAGES alternava ~70 mil e ~140 mil por dia em 2014. Lidos como
        zero, esses buracos estragavam as defasagens, o "mesmo mês do ano anterior" e os alvos de treino — e a
        "média de 3 meses" ganhou de todos os modelos. Regra: família x mês com venda por dia abaixo de
        LIMITE_BURACO da mediana móvel de 13 meses = buraco. (A mediana olha meses dos dois lados: é limpeza
        de dados, feita uma vez, não uma característica de previsão.)"""
        fam = self.itens.familia.to_numpy()
        nomes = self.itens.family.astype("category").cat.categories
        F = np.vstack([np.nansum(self.M[fam == f], axis=0) for f in range(len(nomes))])   # família x mês
        med = pd.DataFrame(F.T).rolling(13, center=True, min_periods=3).median().to_numpy().T
        buraco = F < LIMITE_BURACO * med
        self.buracos = [(nomes[f], self.lista[t]) for f, t in zip(*np.where(buraco))]
        for f, t in zip(*np.where(buraco)):
            self.M[(fam == f) & (self.primeira <= t), t] = np.nan
        F[buraco] = np.nan
        self.F = F                                  # vendas por dia da família (NaN nos buracos)
        print(f"buracos de registro (família x mês tratados como sem dado): {len(self.buracos)}")

    def indice(self, mes):
        return self.lista.index(mes)

    def linha(self, item_nbrs):
        return np.searchsorted(self.itens.index, item_nbrs)


def nome_mes(i):
    """Índice do mês (0 = jan/2013) -> 'AAAA-MM'. Funciona também para meses futuros."""
    return str(PRIMEIRO_MES + int(i))


def dias_previstos(mes):
    """Dias de venda num mês futuro: o calendário, menos o 25/12 em dezembro (a base não tem esse dia)."""
    return pd.Period(mes).days_in_month - (1 if mes.endswith("-12") else 0)


# ---------------------------------------------------------------- 3. calendário de feriados
def calendario(origem=ORIGEM):
    """Feriados e eventos NACIONAIS por mês. O arquivo vai até dez/2017; para 2018 em diante usamos a média
    do mesmo mês em 2014-2016 (feriados de data fixa se repetem; Carnaval e Páscoa mudam de mês)."""
    h = pd.read_csv(origem / "holidays_events.csv")
    nac = h[(h.locale == "National") & (~h.transferred)]
    feriados = nac[nac.type.isin(["Holiday", "Additional", "Bridge", "Transfer"])].date.str[:7].value_counts()
    eventos = nac[nac.type == "Event"].date.str[:7].value_counts()

    def por_mes(contagem):
        s = {f"{a}-{m:02d}": float(contagem.get(f"{a}-{m:02d}", 0)) for a in range(2013, 2018) for m in range(1, 13)}
        for a in (2018, 2019):
            for m in range(1, 13):
                s[f"{a}-{m:02d}"] = float(np.mean([s[f"{b}-{m:02d}"] for b in (2014, 2015, 2016)]))
        return s
    return por_mes(feriados), por_mes(eventos)


# ---------------------------------------------------------------- 4. características
def montar(d, o, h):
    """Uma linha por produto já lançado no mês `o`, só com o que se sabia em `o`, para prever o mês o+h.

    Devolve (X, y): y = vendas por dia no mês o+h (NaN se o mês ainda não aconteceu)."""
    t = o + h
    vivos = np.where(d.primeira <= o)[0]
    Mv, Pv = d.M[vivos], d.P[vivos]
    vazio = np.full(len(vivos), np.nan)

    def col(j):
        return Mv[:, j] if 0 <= j <= o else vazio

    def media(a, b):
        return np.nanmean(Mv[:, max(a, 0):b + 1], axis=1) if b >= 0 else vazio

    # índice sazonal da FAMÍLIA no mês j = venda por dia em j / média dos 12 meses até j (só dados <= origem).
    # Medido na família (centenas de produtos) e não no produto, que é ruidoso demais para isso.
    fv = d.itens.familia.to_numpy()[vivos]

    def indice_familia(j):
        if j < 0 or j > o:
            return vazio
        with np.errstate(invalid="ignore", divide="ignore"):       # família sem venda nenhuma -> NaN
            return (d.F[:, j] / np.nanmean(d.F[:, max(j - 11, 0):j + 1], axis=1))[fv]

    idx_alvo = indice_familia(t - 12)                                  # o mesmo mês, um ano antes
    idx_alvo = np.where(np.isnan(idx_alvo), indice_familia(t - 24), idx_alvo)   # buraco? usa 2 anos antes
    with np.errstate(invalid="ignore", divide="ignore"):
        # nível recente SEM a época: cada um dos últimos 3 meses dividido pelo índice daquele mês
        nivel = np.nanmean([col(o - k) / indice_familia(o - k) for k in range(3)], axis=0)
    nivel = np.where(np.isfinite(nivel), nivel, np.nan)

    m12, ano_anterior = media(o - 11, o), media(o - 23, o - 12)
    with np.errstate(invalid="ignore", divide="ignore"):
        # limitado a 0..5: um produto que quase não vendia e passou a vender daria razões de 100x, 1000x,
        # e a Ridge extrapola esses valores (na 1ª versão saiu com viés de +169%)
        crescimento = np.clip(np.where(ano_anterior > 0, m12 / ano_anterior, np.nan), 0, 5)
    m3 = media(o - 2, o)
    mesmo_mes_1a = col(t - 12)
    # meses seguidos sem venda até a origem (0 = vendeu no último mês). Ensina os modelos que um produto parado
    # há muitos meses provavelmente saiu de linha (na 1ª versão a floresta de h=8 previa venda para eles).
    # Mês em buraco de registro (NaN) interrompe a contagem: não sabemos se vendeu.
    parado = (Mv[:, :o + 1] == 0)[:, ::-1]
    meses_sem_venda = np.cumprod(parado, axis=1).sum(axis=1)
    X = pd.DataFrame({
        # o passado recente do produto
        "lag1": col(o), "lag2": col(o - 1), "lag3": col(o - 2),
        "m3": m3, "m6": media(o - 5, o), "m12": m12,
        "meses_sem_venda": meses_sem_venda,
        # a ÉPOCA: o mesmo mês do alvo 1 e 2 anos antes (sempre <= origem, pois h <= 12)
        "mesmo_mes_1a": mesmo_mes_1a, "mesmo_mes_2a": col(t - 24),
        # regra simples: média entre o mesmo mês do ano anterior (sem ele, a média de 3 meses) e a de 12 meses
        "media_ano_anterior_e_12m": np.nanmean([np.where(np.isnan(mesmo_mes_1a), m3, mesmo_mes_1a), m12], axis=0),
        "crescimento": crescimento,                      # tendência: últimos 12 meses / 12 anteriores
        "idx_familia_alvo": idx_alvo, "nivel_dessazonalizado": nivel,
        "prev_sazonal": nivel * idx_alvo,                # regra simples: nível recente x época da família
        "meses_de_vida": o - d.primeira[vivos] + 1,
        "mes_alvo": int(nome_mes(t)[5:]), "h": h,
        # promoção: a do mesmo mês do ano anterior é a estimativa para o futuro (o plano real não é conhecido)
        "promo_ult3": np.nanmean(Pv[:, max(o - 2, 0):o + 1], axis=1),
        "promo_mesmo_mes_1a": Pv[:, t - 12] if 0 <= t - 12 <= o else vazio,
        "feriados_alvo": d.feriados[nome_mes(t)], "eventos_alvo": d.eventos[nome_mes(t)],
        "familia": d.itens.familia.to_numpy()[vivos], "classe": d.itens["class"].to_numpy()[vivos],
        "perecivel": d.itens.perishable.to_numpy()[vivos],
    }, index=d.itens.index[vivos])
    y = d.M[vivos, t] if t < d.M.shape[1] else vazio
    return X, y


def tabela_treino(d, h, ultimo_alvo):
    """Empilha todas as origens o cujo alvo o+h <= `ultimo_alvo` (índice do último mês do período de treino).

    Assim o treino NUNCA vê um mês depois do fim do período. Alvos em buracos (NaN) ficam de fora."""
    Xs, ys = [], []
    for o in range(MESES_ORIGEM_MIN, ultimo_alvo - h + 1):
        X, y = montar(d, o, h)
        ok = ~np.isnan(y)
        Xs.append(X[ok])
        ys.append(y[ok])
    return pd.concat(Xs), np.concatenate(ys)
