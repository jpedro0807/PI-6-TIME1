"""Predição A — "este usuário vai (re)comprar este produto em até H dias?" (classificação).

Caminho completo para o dataset Instacart (dados1):
1. Limpa os dados brutos (ou reaproveita `dados1_limpos/`).
2. Monta um evento por usuário×produto×pedido, com características só do passado.
3. Junta o **cluster** do usuário (de `agrupamento.py`) como característica.
4. **Testa vários modelos** (gradient boosting, regressão logística, floresta aleatória) e compara
   com baselines simples, separando usuários de treino e de teste.
5. Salva o melhor modelo e a tabela de métricas.

Rode `agrupamento.py` antes, para existir `dados1_limpos/clusters_usuarios.csv`.

Uso:
    python treinar_modelo.py                    # limpa e treina
    python treinar_modelo.py --pular-limpeza    # reaproveita dados1_limpos/
    python treinar_modelo.py --sem-cluster      # não usa o cluster como feature
    python treinar_modelo.py --max-usuarios 50000 --max-treino 2000000   # versão reduzida (menos memória)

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
from sklearn.metrics import average_precision_score, roc_auc_score

import comum
from comum import DESTINO, SAIDA, SEMENTE, etapa
from modelos_comuns import modelos_classificacao, montar_X

CATEGORICAS = ["department_id", "aisle_id"]
FEATURES = ["add_to_cart_order", "posicao_relativa", "tamanho_cesta", "dia_semana", "hora", "order_number",
            "dias_desde_ultima_visita", "dias_desde_primeira_visita",
            "compras_par_antes", "dias_desde_anterior_par", "pedidos_desde_anterior_par", "intervalo_medio_par",
            "taxa_recompra_par", "popularidade_produto"] + CATEGORICAS


def avaliar(y, score):
    topo = score >= np.quantile(score, 0.99)
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score)),
            "precisao_top1pct": float(y[topo].mean()), "lift_top1pct": float(y[topo].mean() / y.mean())}


def preparar(treino, teste, horizonte):
    """Só eventos com `horizonte` dias de seguimento do próprio usuário; alvo binário de recompra."""
    saida = []
    for df in (treino, teste):
        df = df[df.dias_desde_primeira_visita <= df.ultimo_dia - horizonte].copy()
        df["alvo"] = (df.dias_ate_proxima <= horizonte).astype("int8")
        saida.append(df)
    treino, teste = saida
    print(f"treino: {len(treino):,} eventos de {treino.user_id.nunique():,} usuários | teste: {len(teste):,} eventos de {teste.user_id.nunique():,} usuários")
    print(f"taxa de recompra em {horizonte} dias: treino {treino.alvo.mean():.2%} | teste {teste.alvo.mean():.2%}")
    return treino, teste


def comparar(treino, teste, features, categoricas, n_arvores, so_modelo=None):
    Xtr, ytr = montar_X(treino, features, categoricas), treino.alvo.values
    Xte, yte = montar_X(teste, features, categoricas), teste.alvo.values
    candidatos = modelos_classificacao(features, categoricas, n_arvores)
    if so_modelo:
        candidatos = {so_modelo: candidatos[so_modelo]}
    resultados, modelos = {}, {}
    for nome, modelo in candidatos.items():
        t = time.time()
        modelo.fit(Xtr, ytr)
        score = modelo.predict_proba(Xte)[:, 1]
        resultados[nome] = avaliar(yte, score)
        modelos[nome] = modelo
        print(f"  {nome:>24}: ROC-AUC {resultados[nome]['roc_auc']:.4f} | PR-AUC {resultados[nome]['pr_auc']:.4f} ({time.time()-t:.0f}s)")
    rng = np.random.default_rng(SEMENTE)
    resultados["baseline_ja_comprou_antes"] = avaliar(yte, teste.compras_par_antes.clip(upper=1).values + rng.random(len(teste)) * 1e-6)
    resultados["baseline_aleatorio"] = avaliar(yte, rng.random(len(teste)))
    return resultados, modelos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=comum.ORIGEM)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    ap.add_argument("--saida", type=Path, default=SAIDA)
    ap.add_argument("--clusters", type=Path, default=DESTINO / "clusters_usuarios.csv")
    ap.add_argument("--pular-limpeza", action="store_true", help="usa dados1_limpos/ sem refazer a limpeza")
    ap.add_argument("--sem-cluster", action="store_true", help="não usa o cluster como feature")
    ap.add_argument("--horizonte", type=int, default=30, help="janela (dias) para considerar que recomprou")
    ap.add_argument("--teste-frac", type=float, default=0.2, help="fração dos usuários reservada para teste")
    ap.add_argument("--max-usuarios", type=int, default=0, help="usuários usados (amostra); 0 usa todos (padrão)")
    ap.add_argument("--max-treino", type=int, default=0, help="máximo de eventos no treino; 0 usa todos (padrão)")
    ap.add_argument("--arvores", type=int, default=100, help="nº de árvores da floresta aleatória")
    ap.add_argument("--modelo", default="todos",
                    choices=["todos", "hist_gradient_boosting", "regressao_logistica", "floresta_aleatoria"],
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
    treino, teste = preparar(treino, teste, args.horizonte)
    if args.max_treino and len(treino) > args.max_treino:
        treino = treino.sample(args.max_treino, random_state=SEMENTE)
        print(f"treino reduzido para {len(treino):,} eventos (amostra uniforme)")

    etapa("3. Testando modelos" if args.modelo == "todos" else f"3. Treinando {args.modelo}")
    so = None if args.modelo == "todos" else args.modelo
    resultados, modelos = comparar(treino, teste, features, categoricas, args.arvores, so)
    print("\nComparação (no período de teste):")
    print(pd.DataFrame(resultados).T.round(4).to_string())
    print(f"(taxa base de recompra no teste: {teste.alvo.mean():.2%})")

    treinaveis = {n: r for n, r in resultados.items() if not n.startswith("baseline")}
    melhor = max(treinaveis, key=lambda n: treinaveis[n]["pr_auc"])
    print(f"\nmelhor modelo: {melhor}")

    etapa("4. Importância das características (melhor modelo)")
    amostra = teste.sample(min(50_000, len(teste)), random_state=SEMENTE)
    imp = permutation_importance(modelos[melhor], montar_X(amostra, features, categoricas), amostra.alvo,
                                 scoring="roc_auc", n_repeats=3, random_state=SEMENTE)
    importancia = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
    print(importancia.round(4).to_string())

    args.saida.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelos[melhor], "nome": melhor, "features": features,
                 "categoricas": categoricas, "horizonte": args.horizonte}, args.saida / "modelo_recompra.joblib")
    with open(args.saida / "metricas_recompra.json", "w", encoding="utf-8") as f:
        json.dump({"horizonte_dias": args.horizonte, "usou_cluster": not args.sem_cluster,
                   "taxa_base_teste": float(teste.alvo.mean()), "melhor_modelo": melhor,
                   "resultados": resultados, "importancia": importancia.round(5).to_dict()}, f, indent=2, ensure_ascii=False)
    print(f"\nmodelo salvo em {args.saida.resolve()} | tempo total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
