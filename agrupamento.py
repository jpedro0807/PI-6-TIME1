"""Agrupamento (segmentação) dos usuários do Instacart com KMeans.

Passos:
1. Monta a "tabelona" por usuário (uma linha por usuário) a partir de `dados1_limpos/`.
2. Padroniza as características (StandardScaler) — obrigatório para a distância euclidiana do KMeans
   não ficar dominada pela escala de cada coluna.
3. Escolhe o número de clusters k varrendo k=2..10 (curva do cotovelo + silhueta); usa `--k` se dado.
4. Treina o KMeans final, perfila os clusters e salva tudo.

Saídas:
    dados1_limpos/tabela_usuarios.csv     a tabela por usuário
    dados1_limpos/clusters_usuarios.csv   user_id, cluster  (usado como feature nas predições)
    modelos1/kmeans.joblib                scaler + modelo + colunas
    modelos1/perfil_clusters.csv          média de cada característica por cluster
    modelos1/agrupamento_k.png            cotovelo + silhueta
    modelos1/agrupamento_perfil.png       heatmap do perfil dos clusters

Uso:
    python agrupamento.py                     # limpa (se preciso), agrupa todos os usuários
    python agrupamento.py --pular-limpeza     # reaproveita dados1_limpos/
    python agrupamento.py --k 6               # fixa o número de clusters
    python agrupamento.py --max-usuarios 20000  # usa uma amostra de usuários
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import comum
from comum import DESTINO, SAIDA, SEMENTE, etapa


def escolher_k(X, ks, caminho_png):
    """Varre os k, salva o gráfico cotovelo+silhueta e devolve (inercias, silhuetas)."""
    inercias, silhuetas = [], []
    amostra = X if len(X) <= 20000 else X[np.random.default_rng(SEMENTE).choice(len(X), 20000, replace=False)]
    for k in ks:
        km = KMeans(n_clusters=k, random_state=SEMENTE, n_init=10)
        rotulos = km.fit_predict(X)
        inercias.append(km.inertia_)
        rot_am = km.predict(amostra)
        silhuetas.append(silhouette_score(amostra, rot_am))
        print(f"k={k}: inércia={km.inertia_:,.0f} | silhueta={silhuetas[-1]:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(list(ks), inercias, "o-"); ax1.set_title("Cotovelo (inércia)"); ax1.set_xlabel("k"); ax1.set_ylabel("inércia")
    ax2.plot(list(ks), silhuetas, "o-", color="tab:orange"); ax2.set_title("Silhueta (maior = melhor)"); ax2.set_xlabel("k"); ax2.set_ylabel("silhueta")
    fig.tight_layout(); fig.savefig(caminho_png, dpi=120); plt.close(fig)
    print(f"gráfico de escolha de k salvo em {caminho_png}")
    return inercias, silhuetas


def perfilar(tab, colunas, caminho_png):
    """Média de cada característica por cluster e um heatmap (z-score entre clusters)."""
    perfil = tab.groupby("cluster")[colunas].mean()
    perfil.insert(0, "n_usuarios", tab.cluster.value_counts().sort_index())

    z = perfil[colunas]
    z = (z - z.mean()) / z.std().replace(0, 1)
    fig, ax = plt.subplots(figsize=(min(0.5 * len(colunas) + 3, 20), 0.6 * len(perfil) + 2))
    im = ax.imshow(z.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_xticks(range(len(colunas))); ax.set_xticklabels(colunas, rotation=90, fontsize=7)
    ax.set_yticks(range(len(perfil))); ax.set_yticklabels([f"cluster {i}" for i in perfil.index])
    ax.set_title("Perfil dos clusters (z-score por característica)")
    fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout(); fig.savefig(caminho_png, dpi=120); plt.close(fig)
    print(f"heatmap de perfil salvo em {caminho_png}")
    return perfil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=comum.ORIGEM)
    ap.add_argument("--destino", type=Path, default=DESTINO)
    ap.add_argument("--saida", type=Path, default=SAIDA)
    ap.add_argument("--pular-limpeza", action="store_true", help="usa dados1_limpos/ sem refazer a limpeza")
    ap.add_argument("--k", type=int, default=0, help="número de clusters (0 = escolher pela silhueta)")
    ap.add_argument("--max-usuarios", type=int, default=0, help="amostra de usuários (0 = todos)")
    args = ap.parse_args()
    args.saida.mkdir(exist_ok=True)

    if args.pular_limpeza:
        etapa("1. Carregando dados limpos")
        pedidos, itens, produtos = comum.carregar_limpos(args.destino)
    else:
        etapa("1. Limpeza dos dados brutos")
        pedidos, itens, produtos = comum.limpar(args.origem, args.destino)
    pedidos, itens = comum.amostrar_usuarios(pedidos, itens, args.max_usuarios)

    etapa("2. Montando a tabela por usuário")
    tab, colunas = comum.tabela_usuarios(pedidos, itens, produtos)
    tab.to_csv(args.destino / "tabela_usuarios.csv", index=False)
    print(f"{len(tab):,} usuários x {len(colunas)} características")

    etapa("3. Padronizando e escolhendo k")
    scaler = StandardScaler()
    X = scaler.fit_transform(tab[colunas])
    if args.k:
        k = args.k
        print(f"k fixado em {k}")
    else:
        _, silhuetas = escolher_k(X, range(2, 11), args.saida / "agrupamento_k.png")
        k = int(np.argmax(silhuetas)) + 2
        print(f"k escolhido pela silhueta: {k}")

    etapa("4. Agrupando (KMeans, distância euclidiana)")
    km = KMeans(n_clusters=k, random_state=SEMENTE, n_init=10)
    tab["cluster"] = km.fit_predict(X)
    print(tab.cluster.value_counts().sort_index().to_string())

    perfil = perfilar(tab, colunas, args.saida / "agrupamento_perfil.png")
    perfil.round(3).to_csv(args.saida / "perfil_clusters.csv")
    print("\nPerfil dos clusters (média por característica):")
    print(perfil.round(2).to_string())

    tab[["user_id", "cluster"]].to_csv(args.destino / "clusters_usuarios.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "colunas": colunas}, args.saida / "kmeans.joblib")
    print(f"\nclusters salvos em {(args.destino / 'clusters_usuarios.csv').resolve()}")
    print(f"modelo salvo em {(args.saida / 'kmeans.joblib').resolve()}")


if __name__ == "__main__":
    main()
