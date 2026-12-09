"""TREINAMENTO (Favorita): escolher o modelo, checar se ele prevê certo e prever o futuro.

Três períodos, sempre em ordem no tempo (nada é embaralhado):

    2013-01 ... 2014-08 | 2014-09 ... 2015-08 | 2015-09 ... 2016-08 | 2016-09 ... 2017-08 | 2017-09 ... 2018-08
    treino escolha 1    | VALIDAÇÃO 1         |                     |                     |
    treino escolha 2 ------------------------>| VALIDAÇÃO 2         |                     |
    treino da CHECAGEM ------------------------------------------->| CHECAGEM            |
    treino FINAL --------------------------------------------------------------------->| PREVISÃO (futuro)

1. escolher_modelo(): treina TODOS os candidatos só com dados até o fim de cada treino da escolha e mede o
   erro nas DUAS validações juntas (dois anos: a escolha não depende de um ano atípico — 2016 teve o
   terremoto de abril e o pico de jun-ago). Segue as REGRAS abaixo e fica registrada em decisao_modelo.json.
2. checar(): treina SÓ o modelo escolhido com dados até o fim do treino da checagem e compara a previsão
   com o que de fato aconteceu num ano que nem o modelo nem a escolha viram. É a prova final.
3. prever_futuro(): treina o escolhido com todo o histórico e prevê os 12 meses seguintes.

Previsão direta: um modelo por distância h = 1..12 meses (o modelo de h=3 aprende "daqui a 3 meses").

Regras de decisão (na validação; o período de checagem não é usado para escolher nada).
A previsão é SEMPRE de um modelo de ML treinado (MODELOS_ML); os baselines (regras simples, sem treino) ficam
só como régua de comparação.
    R1. Critério principal: WAPE família x mês = erro de volume quando somamos os produtos de cada família
        em cada mês — é o nível em que o mercado planeja o estoque.
    R2. Eliminado quem tiver |viés| > 10% (erra sistematicamente para um lado: falta ou sobra de estoque).
        Se TODOS os modelos passarem do limite, a R2 é relaxada naquele h (ficam todos) e isso é registrado:
        acontece em distâncias em que até o melhor baseline erra o total em mais de 10% (o 1º ano de validação,
        set/2014-ago/2015, cresceu ~20% acima de qualquer previsão feita com o passado).
    R3. Comparação com o melhor baseline: registrada (quanto o ML ganha ou perde da regra simples), não decide.
    R4. Empate técnico (diferença < 0,5 ponto de WAPE): fica o mais simples, na ordem de MODELOS_ML.
    As regras são aplicadas SEPARADAMENTE para cada distância h (escolha por distância): na 1ª versão, uma
    escolha única para todos os h ficou com a "média de 3 meses", ótima para 1-3 meses à frente mas que errou
    dezembro da cerveja em -48% e foi REPROVADA na checagem. A escolha única continua registrada no json.
    Até a 4ª rodada a R3 decidia (se nenhum modelo ganhasse do baseline, ficava o baseline) e a previsão saía
    de regras simples em 11 dos 12 h; na 5ª rodada a entrega passou a ser só de modelos de ML.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pipeline import dias_previstos, montar, nome_mes, tabela_treino

SEMENTE = 42
FAMILIA_CERVEJA = "LIQUOR,WINE,BEER"
COLS_LOG = ["lag1", "lag2", "lag3", "m3", "m6", "m12", "mesmo_mes_1a", "mesmo_mes_2a",
            "nivel_dessazonalizado", "prev_sazonal", "media_ano_anterior_e_12m"]
CATEGORICAS = ["familia"]
# boosting em proporção: valores fixados à mão (ponto de partida); `python3 main.py --etapas otimizar` procura
# melhores com Optuna (otimizacao.py) e grava hiperparametros.json, lido por carregar_hiperparametros()
HIPER_PADRAO = {"learning_rate": 0.08, "max_iter": 250, "max_leaf_nodes": 31, "min_samples_leaf": 50,
                "l2_regularization": 0.0, "max_features": 1.0}
HIPERPARAMETROS = dict(HIPER_PADRAO)
LIMITE_VIES = 0.10                 # R2
EMPATE = 0.005                     # R4
# baselines: regras simples, sem treino (o modelo tem de ganhar delas)
BASELINES = {"baseline_mesmo_mes_ano_anterior": "mesmo_mes_1a",   # "sazonal ingênuo"
             "baseline_media_3m": "m3", "baseline_media_12m": "m12",
             # nível dos últimos 3 meses (sem a época) x índice sazonal da família no mês do alvo
             "baseline_sazonal_familia": "prev_sazonal",
             # média das duas regras que mais acertaram: mesmo mês do ano anterior + média de 12 meses.
             # No teste rápido ganhou nos 3 períodos (validação 2014, 2015 e checagem); entra como candidato
             # e só é escolhida se ganhar pelas regras R1-R4
             "baseline_media_ano_anterior_e_12m": "media_ano_anterior_e_12m"}
ESCOLHIDO = "escolhido_por_h"      # coluna com a previsão do vencedor de cada distância
# modelos de ML treinados, do mais simples ao mais complexo (R4). Só eles podem ser escolhidos.
MODELOS_ML = ["ridge_log", "hist_gradient_boosting_poisson", "floresta_aleatoria", "floresta_proporcao",
              "boosting_proporcao", "media_boosting_floresta"]
SIMPLICIDADE = list(BASELINES) + MODELOS_ML


# ---------------------------------------------------------------- candidatos
class RidgeLog(RegressorMixin, BaseEstimator):
    """Ridge (uma 'reta' com freio) em escala log: as vendas variam de 0,1 a milhares por dia.

    Prevê a VARIAÇÃO em relação à média dos últimos 3 meses: log(1+y) - log(1+m3). Na 1ª versão ela
    previa o nível log(1+y) direto; os pesos das várias defasagens somavam mais que 1 e os produtos
    grandes saíam ~2,4x acima do real (viés de +169% na validação)."""

    def __init__(self, features):
        self.features = features

    def fit(self, X, y):
        # % de promoção já está entre 0 e 1 e é quase sempre 0: padronizada, um mês com 100% de promoção
        # virava 36 desvios-padrão e, em log, multiplicava a previsão por milhares. Fica sem padronizar.
        promo = [f for f in self.features if f.startswith("promo")]
        outras = [f for f in self.features if f not in COLS_LOG + CATEGORICAS + promo]
        imp = dict(strategy="median", keep_empty_features=True)
        pre = ColumnTransformer([
            ("log", Pipeline([("imp", SimpleImputer(**imp)), ("log", FunctionTransformer(np.log1p)),
                              ("esc", StandardScaler())]), COLS_LOG),
            ("promo", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True), promo),
            ("num", Pipeline([("imp", SimpleImputer(**imp)), ("esc", StandardScaler())]), outras),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS + ["mes_alvo"])])
        # Limitação conhecida (por isso ela costuma cair na regra R2): em log a reta prevê a MEDIANA; com
        # previsões dispersas nos produtos grandes, voltar do log infla a soma (desigualdade de Jensen).
        # Testamos dar peso pelo volume e o viés piorou (+108%), então ficou sem peso.
        self.pipe_ = Pipeline([("pre", pre), ("modelo", Ridge(alpha=1.0))]).fit(X, np.log1p(y) - self._base(X))
        return self

    @staticmethod
    def _base(X):
        return np.log1p(np.nan_to_num(X["m3"].to_numpy()))

    def predict(self, X):
        # a variação prevista fica entre ~1/12x e ~12x a média de 3 meses: sem esse limite, combinações raras
        # de características (ex.: lag1 alto e m3 ~0) davam variações de 8.000x no log e explodiam o total
        variacao = np.clip(self.pipe_.predict(X), -2.5, 2.5)
        return np.expm1(self._base(X) + variacao).clip(min=0)


class Media(RegressorMixin, BaseEstimator):
    """Média das previsões de vários modelos (ensemble): erros em direções opostas se compensam."""

    def __init__(self, modelos):
        self.modelos = modelos

    def fit(self, X, y):
        self.ajustados_ = [clone(m).fit(X, y) for m in self.modelos]
        return self

    def predict(self, X):
        return np.mean([np.clip(m.predict(X), 0, None) for m in self.ajustados_], axis=0)


class Proporcao(RegressorMixin, BaseEstimator):
    """Modelo (floresta ou boosting) que aprende a PROPORÇÃO sobre a escala do produto, não o volume.

    escala = média dos últimos 12 meses (sem ela, a de 3 meses). Alvo = y / escala (ex.: dezembro = 1,9x o
    normal), com peso = escala para os produtos grandes continuarem pesando como no estoque. Assim um produto
    de 0,1/dia e um de 5.000/dia ficam comparáveis e cada um aprende a época com os dezembros dos outros.
    Entram também as características relativas (lag1, m3, mesmo mês do ano anterior ... divididos pela escala).
    Na 4ª rodada (validação 2014 e 2015) não foi escolhida em nenhuma distância: erro família x mês de 14,2% contra
    13,8% da floresta em volume. (Um teste rápido anterior parecia mostrar 8,1% em h=8, mas tinha um erro: usava o
    real para converter por dia -> total do mês e zerava a previsão dos produtos que não venderam.)
    5ª rodada (só ML): entra também a versão com gradient boosting (tipo="boosting"), mesma ideia e mesmo peso."""

    RELATIVAS = ["lag1", "lag2", "lag3", "m3", "m6", "mesmo_mes_1a", "mesmo_mes_2a", "prev_sazonal",
                 "media_ano_anterior_e_12m"]

    def __init__(self, tipo="floresta", n_arvores=100, params=None):
        self.tipo = tipo
        self.n_arvores = n_arvores
        self.params = params               # boosting: hiperparâmetros (None = HIPER_PADRAO)

    @staticmethod
    def _escala(X):
        return X["m12"].fillna(X["m3"]).to_numpy()

    def _com_relativas(self, X):
        X, e = X.copy(), self._escala(X)
        with np.errstate(invalid="ignore", divide="ignore"):
            for c in self.RELATIVAS:
                X[c + "_rel"] = np.where(e > 0, X[c].to_numpy() / e, np.nan)
        return X

    def fit(self, X, y):
        e = self._escala(X)
        ok = e > 0                         # sem escala não há proporção: a linha fica de fora do treino
        if self.tipo == "boosting":
            # o boosting lida com NaN sozinho; perda quadrática porque o alvo é uma proporção (~1), não contagem
            modelo = HistGradientBoostingRegressor(**{**HIPER_PADRAO, **(self.params or {})},
                                                   categorical_features=CATEGORICAS, random_state=SEMENTE)
        else:
            modelo = RandomForestRegressor(n_estimators=self.n_arvores, min_samples_leaf=50, max_features=0.5,
                                           n_jobs=-1, random_state=SEMENTE)
        self.pipe_ = Pipeline([("imp", "passthrough" if self.tipo == "boosting" else
                                SimpleImputer(strategy="median", keep_empty_features=True)), ("modelo", modelo)])
        # proporção limitada a 0..10: evita que um mês atípico de um produto minúsculo vire 1.000x
        self.pipe_.fit(self._com_relativas(X)[ok], np.clip(y[ok] / e[ok], 0, 10), modelo__sample_weight=e[ok])
        return self

    def predict(self, X):
        e = self._escala(X)
        p = np.clip(self.pipe_.predict(self._com_relativas(X)), 0, None) * np.nan_to_num(e)
        return np.where(e > 0, p, np.nan_to_num(X["m3"].to_numpy()))   # sem escala: média de 3 meses (~0)


def candidatos(features, n_arvores=100):
    boosting = HistGradientBoostingRegressor(
        loss="poisson",                       # vendas são contagens >= 0 com variância que cresce com a média
        max_iter=250, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50,
        categorical_features=CATEGORICAS, random_state=SEMENTE)
    floresta = Pipeline([
        ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
        # min_samples_leaf: sem limite, a floresta de regressão estourou a memória no projeto anterior
        ("modelo", RandomForestRegressor(n_estimators=n_arvores, min_samples_leaf=50, max_features=0.5,
                                         n_jobs=-1, random_state=SEMENTE))])
    return {"hist_gradient_boosting_poisson": boosting,
            "floresta_aleatoria": floresta,
            "floresta_proporcao": Proporcao("floresta", n_arvores),
            "boosting_proporcao": Proporcao("boosting", params=dict(HIPERPARAMETROS)),
            "ridge_log": RidgeLog(features),
            "media_boosting_floresta": Media([boosting, floresta])}


def carregar_hiperparametros(saida):
    """Usa os hiperparâmetros da última otimização (hiperparametros.json), se houver; senão os fixados à mão."""
    arq = saida / "hiperparametros.json"
    HIPERPARAMETROS.clear()
    HIPERPARAMETROS.update(HIPER_PADRAO)
    if arq.exists():
        HIPERPARAMETROS.update(json.loads(arq.read_text(encoding="utf-8"))["melhor"]["params"])
        print(f"hiperparâmetros do boosting em proporção (Optuna, {arq}): {HIPERPARAMETROS}")
    else:
        print("hiperparâmetros do boosting em proporção: valores fixados à mão (rode --etapas otimizar)")


# ---------------------------------------------------------------- métricas
def wape(y, p):
    """Erro absoluto total / volume total: 'quanto do volume eu errei'. 0,05 = 5%."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


def vies(y, p):
    """Previsto total / real total - 1. Positivo = previu a mais (sobra estoque)."""
    return float(np.sum(p) / max(np.sum(y), 1e-9) - 1)


def resumo(df, col):
    """Métricas nos níveis que interessam ao mercado. df: produto x mês, em TOTAL do mês."""
    df = df[df.y.notna()]                  # meses em buraco de registro não têm "real" para comparar
    prod = df.groupby("item_nbr")[["y", col]].sum()
    fam_mes = df.groupby(["family", "mes"])[["y", col]].sum()
    fam = df.groupby("family")[["y", col]].sum()
    return {"wape_familia_mes": wape(fam_mes.y, fam_mes[col]), "wape_familia_ano": wape(fam.y, fam[col]),
            "wape_produto_mes": wape(df.y, df[col]), "wape_produto_ano": wape(prod.y, prod[col]),
            "vies": vies(df.y, df[col])}


def tabela_metricas(df, cols):
    return pd.DataFrame({c: resumo(df, c) for c in cols}).T


# ---------------------------------------------------------------- treinar num período e prever o seguinte
def treinar_e_prever(d, fim_treino, nomes, horizontes, n_arvores, escolha=None):
    """Treina `nomes` com alvos até `fim_treino` ('AAAA-MM') e prevê os meses fim+1 ... fim+12.

    escolha: {h: modelo} da escolha por distância. Se vier, cada h treina só o modelo escolhido para ele e a
    coluna ESCOLHIDO recebe a previsão desse modelo.
    Devolve uma linha por produto x mês, com o real (y, se já aconteceu) e cada previsão, em TOTAL do mês."""
    if escolha:
        nomes = sorted(set(escolha.values()))
    o = d.indice(fim_treino)
    feats = montar(d, o, 1)[0].columns.tolist()
    fab = candidatos(feats, n_arvores)
    partes = []
    for h in horizontes:
        t0 = time.time()
        mes = nome_mes(o + h)
        X, y = montar(d, o, h)
        df = pd.DataFrame({"item_nbr": X.index, "h": h, "mes": mes, "y_dia": y})
        for b, col in BASELINES.items():
            # sem o dado da regra (ex.: o mês do ano anterior foi buraco) -> usa a média de 3 meses
            df[b] = X[col].fillna(X["m3"]).fillna(0).to_numpy()
        modelos = [n for n in nomes if n in fab and (not escolha or escolha[h] == n)]
        for n in [n for n in nomes if n in fab and n not in modelos]:
            df[n] = np.nan                                     # não é o escolhido deste h: não treina
        if modelos:
            Xtr, ytr = tabela_treino(d, h, o)
            for n in modelos:
                df[n] = np.clip(clone(fab[n]).fit(Xtr, ytr).predict(X), 0, None)
        if escolha:
            df[ESCOLHIDO] = df[escolha[h]]
        # frequente = vendeu em >= 10 dos 12 meses até a origem
        df["frequente"] = (d.M[d.linha(X.index), max(o - 11, 0):o + 1] > 0).sum(axis=1) >= 10
        partes.append(df)
        extra = f"{len(Xtr):,} linhas de treino, " if modelos else ""
        print(f"  h={h:>2} ({mes}): {extra}{len(X):,} produtos | {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(partes, ignore_index=True).merge(d.itens[["family"]], left_on="item_nbr", right_index=True)
    df["fim_treino"] = fim_treino
    # por dia -> total do mês. Meses passados: dias que existem na base. Futuros: calendário (sem 25/12).
    dias = df.mes.map(lambda m: d.dias_com_dados.get(m, dias_previstos(m)))
    df["y"] = df.y_dia * dias
    for c in list(BASELINES) + [n for n in nomes if n in fab] + ([ESCOLHIDO] if escolha else []):
        df[c] = df[c] * dias
    return df


def aplicar_regras(tab, nomes):
    """Regras R1..R4 sobre uma tabela de métricas (linhas = baselines + modelos). Só modelos de ML podem ser
    escolhidos; o baseline entra como comparação (R3). Devolve (escolhido, passos)."""
    passos = []
    nomes = [n for n in MODELOS_ML if n in nomes]
    melhor_base = tab.loc[list(BASELINES), "wape_familia_mes"].idxmin()
    passos.append(f"R1: melhor baseline (referência) {melhor_base} ({tab.loc[melhor_base, 'wape_familia_mes']:.3f}, "
                  f"viés {tab.loc[melhor_base, 'vies']:+.1%})")
    ok = [n for n in nomes if abs(tab.loc[n, "vies"]) <= LIMITE_VIES]
    if ok:
        for n in [n for n in nomes if n not in ok]:
            passos.append(f"R2: {n} eliminado (viés {tab.loc[n, 'vies']:+.1%})")
    else:
        ok = list(nomes)
        passos.append("R2 relaxada: todos os modelos com |viés| > 10% (" +
                      ", ".join(f"{n} {tab.loc[n, 'vies']:+.1%}" for n in nomes) + ")")
    menor = min(tab.loc[n, "wape_familia_mes"] for n in ok)
    empatados = [n for n in ok if tab.loc[n, "wape_familia_mes"] - menor < EMPATE]
    escolhido = min(empatados, key=MODELOS_ML.index)
    dif = tab.loc[escolhido, "wape_familia_mes"] - tab.loc[melhor_base, "wape_familia_mes"]
    passos.append(f"R4: melhores {empatados} -> o mais simples: {escolhido} ({tab.loc[escolhido, 'wape_familia_mes']:.3f})")
    passos.append(f"R3: {escolhido} {'ganha do' if dif < 0 else 'perde para o'} baseline por {abs(dif) * 100:.1f} ponto(s)")
    return escolhido, passos


# ---------------------------------------------------------------- 1. escolha do modelo
def escolher_modelo(d, fins_treino, horizontes, n_arvores, saida):
    """fins_treino: lista de fins de treino (ex.: ['2014-08', '2015-08']); cada um valida nos 12 meses seguintes
    e as métricas são calculadas nas validações JUNTAS."""
    nomes = list(candidatos([], n_arvores))
    partes = []
    for fim in fins_treino:
        print(f"\n=== 1. ESCOLHA DO MODELO: treino até {fim}, validação nos 12 meses seguintes ===")
        partes.append(treinar_e_prever(d, fim, nomes, horizontes, n_arvores))
    val = pd.concat(partes, ignore_index=True)
    cols = list(BASELINES) + nomes
    for fim, g in val.groupby("fim_treino"):
        print(f"\nValidação depois de {fim} (só para ver se os anos concordam):")
        print(tabela_metricas(g, cols)[["wape_familia_mes", "vies"]].round(3).T.to_string())
    tab = tabela_metricas(val, cols)
    tab_cerv = tabela_metricas(val[val.family == FAMILIA_CERVEJA], cols)
    print(f"\nValidação dos {len(fins_treino)} anos juntos, todos os produtos (menor é melhor):")
    print(tab.round(3).to_string())
    print(f"\nValidação, só {FAMILIA_CERVEJA}:")
    print(tab_cerv.round(3).to_string())

    # ---- 1ª versão: UMA escolha para todas as distâncias (fica registrada para comparação)
    escolhido_unico, passos_unico = aplicar_regras(tab, nomes)
    print(f"\nEscolha única (1ª versão, só para comparar): {escolhido_unico}")

    # ---- escolha POR DISTÂNCIA h: as mesmas regras R1..R4, separadas por h.
    # Por quê: na 1ª rodada a média de 3 meses ganhou no geral porque é ótima para 1-3 meses à frente, mas
    # erra dezembro da cerveja em -48% quando ele está 4 meses à frente; ali o "mesmo mês do ano anterior"
    # ganha. Como já existe um modelo por distância (previsão direta), cada h pode ter o seu vencedor.
    escolha, passos = {}, []
    tab_h = {}
    for h in horizontes:
        tab_h[h] = tabela_metricas(val[val.h == h], cols)
        escolha[h], p = aplicar_regras(tab_h[h], nomes)
        passos.append(f"h={h:>2}: " + " | ".join(p))
    for p in passos:
        print("  " + p)
    print(f"\n>>> ESCOLHA POR DISTÂNCIA: {escolha}")

    val.to_csv(saida / "validacao_produto_mes.csv.gz", index=False)
    with open(saida / "decisao_modelo.json", "w", encoding="utf-8") as f:
        json.dump({"fins_treino": list(fins_treino),
                   "periodos_validacao": [[nome_mes(d.indice(f) + 1), nome_mes(d.indice(f) + max(horizontes))] for f in fins_treino],
                   "buracos_de_registro": [f"{fam} {mes}" for fam, mes in d.buracos],
                   "regras": {"criterio": "wape_familia_mes", "limite_vies": LIMITE_VIES, "empate": EMPATE,
                              "simplicidade": SIMPLICIDADE},
                   "metricas_validacao": tab.round(4).to_dict(orient="index"),
                   "metricas_validacao_cerveja": tab_cerv.round(4).to_dict(orient="index"),
                   "metricas_validacao_por_h": {str(h): t.round(4).to_dict(orient="index") for h, t in tab_h.items()},
                   "escolha_unica_1a_versao": {"escolhido": escolhido_unico, "passos": passos_unico},
                   "passos": passos, "escolhido": ESCOLHIDO,
                   "escolha_por_h": {str(h): n for h, n in escolha.items()}}, f, indent=2, ensure_ascii=False)
    return escolha


# ---------------------------------------------------------------- 2. checagem
def checar(d, escolha, fim_treino, horizontes, n_arvores, saida):
    """escolha: {h: modelo}. A coluna ESCOLHIDO tem, em cada h, a previsão do vencedor daquele h."""
    escolhido = ESCOLHIDO
    print(f"\n=== 2. CHECAGEM: escolha por distância {escolha}, treinada até {fim_treino}, "
          f"comparada com o real dos 12 meses seguintes ===")
    chk = treinar_e_prever(d, fim_treino, [], horizontes, n_arvores, escolha=escolha)
    o = d.indice(fim_treino)
    novos = np.where(d.primeira > o)[0]
    vol_novos = sum(np.nansum(d.M[novos, o + h]) * d.dias_com_dados[nome_mes(o + h)] for h in horizontes)
    cols = list(dict.fromkeys(list(BASELINES) + [escolhido]))   # sem repetir se o escolhido for um baseline

    grupos = {"todos": chk, "frequentes": chk[chk.frequente], "raros": chk[~chk.frequente],
              "cerveja": chk[chk.family == FAMILIA_CERVEJA]}
    metricas = {g: tabela_metricas(df, cols).round(4).to_dict(orient="index") for g, df in grupos.items()}
    for g, df in grupos.items():
        print(f"\n{g} ({df.item_nbr.nunique()} produtos, {df.y.sum() / chk.y.sum():.1%} do volume):")
        print(tabela_metricas(df, cols).round(3).to_string())

    # real x previsto mês a mês (todas as famílias e só cerveja)
    def mes_a_mes(df):
        df = df[df.y.notna()]                     # compara só onde existe o real
        m = df.groupby("mes")[["y", escolhido]].sum().rename(columns={"y": "real", escolhido: "previsto"})
        m["erro_%"] = (m.previsto / m.real - 1) * 100
        return m.round(1)
    total, cerv = mes_a_mes(chk), mes_a_mes(chk[chk.family == FAMILIA_CERVEJA])
    print("\nReal x previsto por mês (todos os produtos):")
    print(total.to_string())
    print(f"\nReal x previsto por mês ({FAMILIA_CERVEJA}):")
    print(cerv.to_string())
    fam = chk[chk.y.notna()].groupby("family")[["y", escolhido]].sum()
    fam["erro_%"] = (fam[escolhido] / fam.y - 1) * 100
    print("\nReal x previsto no ano, por família (maiores erros em %):")
    print(fam.reindex(fam["erro_%"].abs().sort_values(ascending=False).index).head(10).round(1).to_string())

    # aprovado = no ano nunca visto, o escolhido continua o melhor (ou empatado, < 0,5 ponto) entre ele e os baselines
    w = {c: resumo(chk, c)["wape_familia_mes"] for c in cols}
    rival = min((c for c in cols if c != escolhido), key=w.get)
    aprovado = bool(w[escolhido] - w[rival] < EMPATE)
    print(f"\nprodutos lançados depois de {fim_treino} (sem previsão): {len(novos)} = {vol_novos / chk.y.sum():.1%} do volume")
    print(f">>> CHECAGEM: WAPE família x mês {w[escolhido]:.3f} vs melhor baseline ({rival}) {w[rival]:.3f} -> "
          f"{'APROVADO' if aprovado else 'REPROVADO (um baseline foi melhor)'}")

    chk.to_csv(saida / "checagem_produto_mes.csv.gz", index=False)
    total.to_csv(saida / "checagem_real_x_previsto_mes.csv")
    cerv.to_csv(saida / "checagem_real_x_previsto_cerveja.csv")
    fam.round(1).to_csv(saida / "checagem_real_x_previsto_familia.csv")
    with open(saida / "checagem.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": escolhido, "escolha_por_h": {str(h): n for h, n in escolha.items()},
                   "fim_treino": fim_treino, "aprovado": aprovado, "rival": rival,
                   "wape_familia_mes": {c: round(v, 4) for c, v in w.items()}, "metricas": metricas,
                   "frac_volume_lancamentos": float(vol_novos / chk.y.sum())}, f, indent=2, ensure_ascii=False)
    _grafico_checagem(chk, escolhido, saida)
    return aprovado


def _grafico_checagem(chk, escolhido, saida):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, df, titulo in [(ax[0], chk, "todos os produtos"), (ax[1], chk[chk.family == FAMILIA_CERVEJA], FAMILIA_CERVEJA)]:
        refs = [c for c in ["baseline_mesmo_mes_ano_anterior", "baseline_sazonal_familia"] if c != escolhido]
        m = df[df.y.notna()].groupby("mes")[["y", escolhido] + refs].sum() / 1000
        a.plot(m.index, m.y, "k-o", label="real")
        a.plot(m.index, m[escolhido], "o-", label=f"previsto ({escolhido})")
        for r in refs:
            a.plot(m.index, m[r], "--", alpha=.7, label=r)
        a.set_title(f"Checagem: {titulo} (mil unidades)")
        a.tick_params(axis="x", rotation=60)
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(saida / "checagem_real_x_previsto.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 3. previsão do futuro
def prever_futuro(d, escolha, horizontes, n_arvores, saida):
    escolhido = ESCOLHIDO
    fim = d.lista[-1]
    print(f"\n=== 3. PREVISÃO: escolha por distância treinada com todo o histórico (até {fim}) ===")
    prev = treinar_e_prever(d, fim, [], horizontes, n_arvores, escolha=escolha)
    prev["modelo"] = prev.h.map(escolha)
    prev = prev[["item_nbr", "family", "mes", "h", "modelo", escolhido]].rename(columns={escolhido: "previsao_mes"})
    prev["previsao_mes"] = prev.previsao_mes.round(1)
    fam = prev.groupby(["family", "mes"], as_index=False).previsao_mes.sum()
    prev.to_csv(saida / "previsao_produtos_12m.csv", index=False)
    fam.to_csv(saida / "previsao_familias_12m.csv", index=False)
    cerv = fam[fam.family == FAMILIA_CERVEJA].set_index("mes").previsao_mes
    print(f"\n{FAMILIA_CERVEJA}, previsão por mês:")
    print(cerv.round(0).to_string())

    hist = pd.read_csv("dados_favorita/agregados/familia_mes.csv")
    # só fica de fora ago/2017 (15 dias). Não usar a coluna "completo": dezembro tem 30 dias na base (falta o
    # 25/12) e sumiria do gráfico justamente o pico da cerveja
    hist = hist[(hist.family == FAMILIA_CERVEJA) & (hist.dias_com_dados >= 28)].set_index("mes").vendas_liquidas
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(pd.PeriodIndex(hist.index, freq="M").to_timestamp(), hist / 1000, "k-", label="real")
    ax.plot(pd.PeriodIndex(cerv.index, freq="M").to_timestamp(), cerv / 1000, "s-", label=f"previsão ({escolhido})")
    ax.set_title(f"{FAMILIA_CERVEJA}: unidades por mês (mil)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(saida / "previsao_cerveja_12m.png", dpi=130)
    plt.close(fig)
