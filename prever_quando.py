"""Predição B — "em quantos dias este usuário vai comprar este produto de novo?" (regressão).

Mesmo pipeline do `treinar_modelo.py`, mas o alvo é contínuo: `dias_ate_proxima` (dias até a próxima
compra do mesmo par usuário×produto). Só entram os eventos em que existe uma próxima compra (os
demais são censurados: não sabemos quando/se compraria de novo).

1. Limpa (ou reaproveita `dados1_limpos/`) e monta os eventos.
2. Junta o **cluster** do usuário como característica.
3. **Testa vários modelos** (gradient boosting, Ridge, floresta aleatória) e compara com um baseline
   (o intervalo médio daquele par, ou a mediana global).
4. Salva o melhor modelo e as métricas (MAE, RMSE, R²).

Rode `agrupamento.py` antes, para existir `dados1_limpos/clusters_usuarios.csv`.

Uso:
    python prever_quando.py --pular-limpeza
    python prever_quando.py --sem-cluster
    python prever_quando.py --max-usuarios 50000 --max-treino 2000000   # versão reduzida

Por padrão usa a base inteira (todos os usuários e todos os eventos de treino).
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import comum
from comum import DESTINO, SAIDA, SEMENTE, etapa
from modelos_comuns import modelos_regressao, montar_X

CATEGORICAS = ["department_id", "aisle_id"]
FEATURES = ["add_to_cart_order", "posicao_relativa", "tamanho_cesta", "dia_semana", "hora", "order_number",
            "dias_desde_ultima_visita", "dias_desde_primeira_visita",
            "compras_par_antes", "dias_desde_anterior_par", "pedidos_desde_anterior_par", "intervalo_medio_par",
            "taxa_recompra_par", "popularidade_produto"] + CATEGORICAS


def avaliar(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(root_mean_squared_error(y, pred)),
            "r2": float(r2_score(y, pred))}


def preparar(treino, teste):
    """Só eventos com próxima compra conhecida (alvo = dias até a próxima, não censurado)."""
    saida = []
    for df in (treino, teste):
        df = df[df.dias_ate_proxima.notna()].copy()
        df["alvo"] = df.dias_ate_proxima.astype("float32")
        saida.append(df)
    treino, teste = saida
    print(f"treino: {len(treino):,} eventos de {treino.user_id.nunique():,} usuários | teste: {len(teste):,} eventos de {teste.user_id.nunique():,} usuários")
    print(f"dias até a próxima compra — média: treino {treino.alvo.mean():.1f} | teste {teste.alvo.mean():.1f}")
    return treino, teste


def comparar(treino, teste, features, categoricas, n_arvores, so_modelo=None):
    Xtr, ytr = montar_X(treino, features, categoricas), treino.alvo.values
    Xte, yte = montar_X(teste, features, categoricas), teste.alvo.values
    candidatos = modelos_regressao(features, categoricas, n_arvores)
    if so_modelo:
        candidatos = {so_modelo: candidatos[so_modelo]}
    resultados, modelos = {}, {}
    for nome, modelo in candidatos.items():
        t = time.time()
        modelo.fit(Xtr, ytr)
        pred = modelo.predict(Xte)
        resultados[nome] = avaliar(yte, pred)
        modelos[nome] = modelo
        print(f"  {nome:>24}: MAE {resultados[nome]['mae']:.2f} | RMSE {resultados[nome]['rmse']:.2f} | R² {resultados[nome]['r2']:.3f} ({time.time()-t:.0f}s)")
    # baseline: intervalo médio daquele par quando houver; senão, mediana global do treino
    base = teste.intervalo_medio_par.fillna(treino.alvo.median()).clip(lower=0).values
    resultados["baseline_intervalo_medio"] = avaliar(yte, base)
    return resultados, modelos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=comum.ORIGEM)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    ap.add_argument("--saida", type=Path, default=SAIDA)
    ap.add_argument("--clusters", type=Path, default=DESTINO / "clusters_usuarios.csv")
    ap.add_argument("--pular-limpeza", action="store_true", help="usa dados1_limpos/ sem refazer a limpeza")
    ap.add_argument("--sem-cluster", action="store_true", help="não usa o cluster como feature")
    ap.add_argument("--teste-frac", type=float, default=0.2, help="fração dos usuários reservada para teste")
    ap.add_argument("--max-usuarios", type=int, default=0, help="usuários usados (amostra); 0 usa todos (padrão)")
    ap.add_argument("--max-treino", type=int, default=0, help="máximo de eventos no treino; 0 usa todos (padrão)")
    ap.add_argument("--arvores", type=int, default=100, help="nº de árvores da floresta aleatória")
    ap.add_argument("--modelo", default="todos",
                    choices=["todos", "hist_gradient_boosting", "ridge", "floresta_aleatoria"],
                    help="treina só um algoritmo em vez de comparar os três")
    args = ap.parse_args()
    t0 = time.time()

    if args.pular_limpeza:
        etapa("1. Carregando dados limpos")
        pedidos, itens, produtos = comum.carregar_limpos(args.destino)
    else:
        etapa("1. Limpeza dos dados brutos")
        pedidos, itens, produtos = comum.limpar(args.origem, args.destino)

    etapa("2. Montando eventos e características")
    ev = comum.montar_eventos(pedidos, itens, produtos, args.max_usuarios)
    del pedidos, itens

    features, categoricas = list(FEATURES), list(CATEGORICAS)
    if not args.sem_cluster:
        ev = comum.juntar_cluster(ev, args.clusters)
        features, categoricas = features + ["cluster"], categoricas + ["cluster"]
        print("cluster incluído como feature")
    print(f"{len(ev):,} eventos | {ev.user_id.nunique():,} usuários")

    treino, teste = comum.separar_usuarios(ev, args.teste_frac)
    del ev
    treino, teste = preparar(treino, teste)
    if args.max_treino and len(treino) > args.max_treino:
        treino = treino.sample(args.max_treino, random_state=SEMENTE)
        print(f"treino reduzido para {len(treino):,} eventos (amostra uniforme)")

    etapa("3. Testando modelos" if args.modelo == "todos" else f"3. Treinando {args.modelo}")
    so = None if args.modelo == "todos" else args.modelo
    resultados, modelos = comparar(treino, teste, features, categoricas, args.arvores, so)
    print("\nComparação (no período de teste; MAE/RMSE em dias, menor é melhor):")
    print(pd.DataFrame(resultados).T.round(3).to_string())

    treinaveis = {n: r for n, r in resultados.items() if not n.startswith("baseline")}
    melhor = min(treinaveis, key=lambda n: treinaveis[n]["mae"])
    print(f"\nmelhor modelo: {melhor}")

    etapa("4. Importância das características (melhor modelo)")
    amostra = teste.sample(min(50_000, len(teste)), random_state=SEMENTE)
    imp = permutation_importance(modelos[melhor], montar_X(amostra, features, categoricas), amostra.alvo,
                                 scoring="neg_mean_absolute_error", n_repeats=3, random_state=SEMENTE)
    importancia = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
    print(importancia.round(4).to_string())

    args.saida.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelos[melhor], "nome": melhor, "features": features,
                 "categoricas": categoricas}, args.saida / "modelo_quando.joblib")
    with open(args.saida / "metricas_quando.json", "w", encoding="utf-8") as f:
        json.dump({"usou_cluster": not args.sem_cluster, "melhor_modelo": melhor,
                   "media_dias_teste": float(teste.alvo.mean()), "resultados": resultados,
                   "importancia": importancia.round(5).to_dict()}, f, indent=2, ensure_ascii=False)
    print(f"\nmodelo salvo em {args.saida.resolve()} | tempo total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
