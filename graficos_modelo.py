"""Gráficos da escolha do modelo e da margem de erro (lê só os resultados de `python3 main.py`).

Saída em modelos_favorita/graficos/:
    escolha_por_h.png      validação: modelo de ML escolhido em cada distância h x melhor regra simples (referência)
    checagem_rivais.png    checagem: erro do escolhido x cada regra simples no ano que ninguém viu
    erro_por_produto.png   checagem: quanto do volume tem erro anual de até 10%, 20%, 50% (a margem de erro)
    erro_por_familia.png   checagem: erro do ano em cada família (onde confiar mais e onde menos)
    resumo_graficos.json   inclui o PR-AUC de "mês de pico" (ver pr_auc_pico)

Uso: python3 graficos_modelo.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from treinamento import LIMITE_VIES

MOD = Path(__file__).resolve().parent / "modelos_favorita"
AGG = Path(__file__).resolve().parent / "dados_favorita" / "agregados"
SAIDA = MOD / "graficos"
# paleta (categórica em ordem fixa + tinta de texto e cinza recessivo)
AZUL, LARANJA, VERDE, CINZA, TINTA, TINTA2 = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b1", "#0b0b0b", "#52514e"
NOMES = {"baseline_mesmo_mes_ano_anterior": "mesmo mês do ano anterior", "baseline_media_3m": "média 3 meses",
         "baseline_media_12m": "média 12 meses", "baseline_sazonal_familia": "nível × época da família",
         "baseline_media_ano_anterior_e_12m": "média (ano anterior + 12 meses)",
         "hist_gradient_boosting_poisson": "gradient boosting", "floresta_aleatoria": "floresta",
         "floresta_proporcao": "floresta em proporção", "ridge_log": "Ridge em log",
         "media_boosting_floresta": "média boosting+floresta", "boosting_proporcao": "boosting em proporção",
         "escolhido_por_h": "ESCOLHIDO (vencedor de cada h)"}


def estilo(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    for lado in ["left", "bottom"]:
        ax.spines[lado].set_color(CINZA)
    ax.tick_params(colors=TINTA2, labelsize=10)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(SAIDA / nome, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    print("  ", SAIDA / nome)


def escolha_por_h(dec):
    """Na validação, para cada h: a melhor regra simples (referência) e o modelo de ML escolhido pelas regras."""
    linhas = []
    for h, t in dec["metricas_validacao_por_h"].items():
        base = {m: v for m, v in t.items() if m.startswith("baseline_")}
        b = min(base, key=lambda m: base[m]["wape_familia_mes"])
        m = dec["escolha_por_h"][h]
        linhas.append({"h": int(h), "regra": base[b]["wape_familia_mes"], "regra_nome": b,
                       "ml": t[m]["wape_familia_mes"], "ml_nome": m, "vies_ml": t[m]["vies"],
                       "r2_relaxada": abs(t[m]["vies"]) > LIMITE_VIES, "escolhido": m})
    t = pd.DataFrame(linhas).sort_values("h")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    estilo(ax)
    x = t.h.to_numpy()
    ax.plot(x, t.regra * 100, "-o", color=CINZA, lw=2, ms=7, label="melhor regra simples (referência)", zorder=3)
    ax.plot(x, t.ml * 100, "-s", color=LARANJA, lw=2, ms=8, label="modelo de ML escolhido", zorder=3)
    for _, r in t.iterrows():                       # anel no escolhido + nome embaixo (* = R2 relaxada)
        ax.scatter(r.h, r.ml * 100, s=260, facecolors="none", edgecolors=TINTA, linewidths=1.6, zorder=4)
        ax.annotate(NOMES[r.escolhido].replace(" em proporção", "\nproporção") + ("*" if r.r2_relaxada else ""),
                    (r.h, 0), xytext=(0, -30), textcoords="offset points", ha="center", va="top",
                    fontsize=8, color=TINTA2, annotation_clip=False)
    ax.set_xticks(x, [f"h={h}" for h in x])
    ax.set_ylim(0, max(t.regra.max(), t.ml.max()) * 100 * 1.15)
    ax.set_ylabel("erro de volume família × mês (WAPE, %)", color=TINTA2)
    ax.set_title("Validação 2014 e 2015: o modelo de ML escolhido em cada distância contra a melhor regra simples\n"
                 "* = todos os modelos com viés > 10% naquele h (R2 relaxada)",
                 loc="left", fontsize=11, color=TINTA)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    fig.subplots_adjust(bottom=0.25)
    salvar(fig, "escolha_por_h.png")
    return t


def checagem_rivais(chk):
    w = pd.Series(chk["wape_familia_mes"]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    estilo(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    cores = [AZUL if m == chk["modelo"] else CINZA for m in w.index]
    ax.barh([NOMES.get(m, m) for m in w.index], w * 100, color=cores, height=0.6, edgecolor="#fcfcfb", linewidth=2)
    for i, v in enumerate(w * 100):
        ax.text(v + 0.1, i, f"{v:.1f}%".replace(".", ","), va="center", fontsize=10, color=TINTA)
    ax.invert_yaxis()
    ax.set_xlabel("erro de volume família × mês (WAPE, %) em set/2016–ago/2017", color=TINTA2)
    ax.set_title(f"Checagem: {'APROVADO' if chk['aprovado'] else 'REPROVADO'} — o ML escolhido contra cada regra simples",
                 loc="left", fontsize=11, color=TINTA)
    salvar(fig, "checagem_rivais.png")


def erro_por_produto(chk_prod, col):
    c = chk_prod[chk_prod.y.notna()].groupby("item_nbr")[["y", col]].sum()
    erro = np.where(c.y > 0, (c[col] - c.y).abs() / c.y.where(c.y > 0), np.inf)
    faixas = pd.cut(erro, [-0.001, 0.10, 0.20, 0.50, np.inf], labels=["até 10%", "10–20%", "20–50%", "mais de 50%"])
    vol = c.y.groupby(faixas, observed=False).sum() / c.y.sum()
    n = pd.Series(faixas).value_counts().reindex(vol.index)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    estilo(ax)
    # faixas em ordem: uma cor só, do escuro (erro pequeno) ao claro (erro grande)
    ax.bar(vol.index.astype(str), vol * 100, color=["#1c5cab", "#3987e5", "#6da7ec", "#b7d3f6"], width=0.6,
           edgecolor="#fcfcfb", linewidth=2)
    for i, (v, k) in enumerate(zip(vol * 100, n)):
        ax.text(i, v + 1, f"{v:.0f}% do volume\n({k:,} produtos)".replace(",", "."), ha="center", fontsize=9, color=TINTA)
    ax.set_ylim(0, vol.max() * 100 * 1.3)
    ax.set_xlabel("erro do ano, produto a produto (|previsto − real| ÷ real)", color=TINTA2)
    ax.set_ylabel("% do volume vendido", color=TINTA2)
    ax.set_title("Margem de erro por produto na checagem (set/2016–ago/2017)", loc="left", fontsize=11, color=TINTA)
    salvar(fig, "erro_por_produto.png")
    return vol, n


def erro_por_familia(chk_prod, col):
    """Previsto x real da FAMÍLIA INTEIRA (inclusive produtos lançados depois da origem, que não têm previsão).

    É o que o mercado vê no estoque. Comparar só os produtos antigos engana quando a família troca de códigos:
    em PREPARED FOODS 39% do volume da checagem veio de códigos novos e o erro 'só antigos' saía +65%."""
    meses = chk_prod.mes.unique()
    hist = pd.read_csv(AGG / "produto_mes.csv", usecols=["mes", "family", "vendas_liquidas"])
    real = hist[hist.mes.isin(meses)].groupby("family").vendas_liquidas.sum()
    f = pd.DataFrame({"y": real, col: chk_prod.groupby("family")[col].sum()}).dropna()
    f["erro"] = f[col] / f.y - 1
    f = f.sort_values("y", ascending=False).head(20).sort_values("erro")
    fig, ax = plt.subplots(figsize=(9, 6))
    estilo(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
    cores = [LARANJA if e > 0 else AZUL for e in f.erro]
    ax.barh(f.index, f.erro * 100, color=cores, height=0.65, edgecolor="#fcfcfb", linewidth=2)
    ax.axvline(0, color=TINTA2, lw=1)
    for lim in [-10, 10]:
        ax.axvline(lim, color=CINZA, lw=1, ls="--")
    for i, e in enumerate(f.erro * 100):
        ax.text(e + (1 if e >= 0 else -1), i, f"{e:+.0f}%", va="center", ha="left" if e >= 0 else "right",
                fontsize=8, color=TINTA)
    ax.tick_params(axis="y", labelsize=8)
    lim = max(15, np.abs(f.erro).max() * 100 * 1.25)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("previsto ÷ real − 1 no ano (laranja = sobra estoque, azul = falta); tracejado = ±10%", color=TINTA2)
    ax.set_title("Erro do ano nas 20 maiores famílias (checagem, real = família inteira)", loc="left",
                 fontsize=11, color=TINTA)
    salvar(fig, "erro_por_familia.png")
    return f


LIMITE_PICO = 1.25


def pr_auc_pico(chk_prod, col):
    """PR-AUC (average precision) da pergunta sim/não "este mês vai ser de pico para o produto?".

    O modelo prevê quantidades, não sim/não; para usar PR-AUC a pergunta é transformada:
    pico = venda do mês > 1,25 x a média dos 12 meses anteriores do produto (~22% dos casos na checagem).
    Nota de cada previsão = previsto / média de 12 meses. Chute ao acaso = a fração de picos.
    "Vai vender no mês?" não serve: 98% dos produto x mês vendem e todo mundo tira ~0,98."""
    from sklearn.metrics import average_precision_score
    c = chk_prod[chk_prod.y.notna() & (chk_prod.baseline_media_12m > 0)]
    pico = c.y > LIMITE_PICO * c.baseline_media_12m
    cols = [col] + [b for b in c.columns if b.startswith("baseline_") and b != "baseline_media_12m"]
    r = {"definicao": f"pico = venda do mês > {LIMITE_PICO} x média dos 12 meses anteriores",
         "fracao_picos (chute ao acaso)": round(float(pico.mean()), 4), "linhas": int(len(c))}
    r.update({k: round(float(average_precision_score(pico, (c[k] / c.baseline_media_12m).fillna(0))), 4) for k in cols})
    print("   PR-AUC mês de pico:", r)
    return r


def main():
    SAIDA.mkdir(exist_ok=True)
    dec = json.loads((MOD / "decisao_modelo.json").read_text(encoding="utf-8"))
    chk = json.loads((MOD / "checagem.json").read_text(encoding="utf-8"))
    chk_prod = pd.read_csv(MOD / "checagem_produto_mes.csv.gz")
    t = escolha_por_h(dec)
    checagem_rivais(chk)
    vol, n = erro_por_produto(chk_prod, chk["modelo"])
    fam = erro_por_familia(chk_prod, chk["modelo"])
    resumo = {"validacao_por_h": t.to_dict("records"),
              "pr_auc_mes_de_pico": pr_auc_pico(chk_prod, chk["modelo"]),
              "erro_ano_familia_inteira": fam.erro.round(4).to_dict(),
              "volume_por_faixa_de_erro": {k: float(v) for k, v in vol.items()},
              "produtos_por_faixa_de_erro": {k: int(v) for k, v in n.items()}}
    (SAIDA / "resumo_graficos.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
