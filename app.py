"""Interface simples (Flask): consultar a previsão de vendas por família e por produto.

Mostra, para a família (ou produto) escolhida: histórico mensal, previsão dos próximos 12 meses, a
checagem (real x previsto no ano que o modelo não viu) e qual modelo foi escolhido e por quê.

Uso (da pasta do projeto, depois de `python3 main.py`):
    python3 app.py            # abre em http://127.0.0.1:8050
"""
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, Response, render_template_string, request

RAIZ = Path(__file__).resolve().parent
MOD = RAIZ / "modelos_favorita"
AGG = RAIZ / "dados_favorita" / "agregados"
app = Flask(__name__)


def carregar():
    prev = pd.read_csv(MOD / "previsao_produtos_12m.csv")
    hist = pd.read_csv(AGG / "produto_mes.csv", usecols=["mes", "item_nbr", "vendas_liquidas", "family", "dias_com_dados"])
    chk = pd.read_csv(MOD / "checagem_produto_mes.csv.gz")
    dec = json.loads((MOD / "decisao_modelo.json").read_text(encoding="utf-8"))
    info = json.loads((MOD / "checagem.json").read_text(encoding="utf-8"))
    return prev, hist, chk, dec, info


PREV, HIST, CHK, DEC, INFO = carregar()
MODELO = INFO["modelo"]
FAMILIAS = sorted(PREV.family.unique())


def filtrar(df, familia, produto):
    df = df[df.family == familia]
    return df[df.item_nbr == int(produto)] if produto else df


PAGINA = """
<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Mercado, lembra? — previsão</title>
<style>body{font-family:system-ui,sans-serif;margin:0;background:#f3f5f8;color:#1d2330}
header{background:#1f3a5f;color:#fff;padding:14px 24px}header b{color:#e8a33d}
main{max-width:1100px;margin:16px auto;padding:0 16px}form{display:flex;gap:12px;align-items:end;flex-wrap:wrap}
label{font-size:13px;color:#5b6577;display:flex;flex-direction:column;gap:4px}select,button{padding:6px 10px;font-size:14px}
.cartao{background:#fff;border-radius:6px;padding:14px 18px;margin:14px 0;box-shadow:0 1px 4px rgba(0,0,0,.08)}
.kpis{display:flex;gap:12px;flex-wrap:wrap}.kpi{background:#1f3a5f;color:#fff;border-radius:6px;padding:10px 16px}
.kpi .v{font-size:22px;color:#e8a33d;font-weight:700}table{border-collapse:collapse;font-size:13px}
td,th{border:1px solid #d8dde6;padding:4px 10px;text-align:right}th{background:#eef1f6}img{max-width:100%}
.ok{color:#2e8b57;font-weight:700}.nok{color:#c0392b;font-weight:700}</style></head><body>
<header><b>Mercado, lembra?</b> · previsão de vendas por produto e família (Corporación Favorita)</header><main>
<form class="cartao" method="get">
 <label>Família<select name="familia" onchange="this.form.produto.value='';this.form.submit()">
 {% for f in familias %}<option {{'selected' if f==familia}}>{{f}}</option>{% endfor %}</select></label>
 <label>Produto (opcional)<select name="produto"><option value="">todos da família</option>
 {% for p in produtos %}<option value="{{p}}" {{'selected' if p|string==produto}}>{{p}}</option>{% endfor %}</select></label>
 <button>Ver</button></form>
<div class="cartao kpis">
 <div class="kpi"><div class="v">{{ "{:,.0f}".format(total_prev).replace(",", ".") }}</div>unidades previstas (12 meses)</div>
 <div class="kpi"><div class="v">{{pico}}</div>mês de maior venda previsto</div>
 <div class="kpi"><div class="v">{{erro_chk}}</div>erro no ano da checagem</div>
 <div class="kpi"><div class="v">{{n_prod}}</div>produtos</div></div>
<div class="cartao"><img src="/grafico?familia={{familia|urlencode}}&produto={{produto}}" alt="gráfico"></div>
<div class="cartao"><h3>Previsão mês a mês</h3><table><tr>{% for m in meses %}<th>{{m}}</th>{% endfor %}</tr>
<tr>{% for v in valores %}<td>{{ "{:,.0f}".format(v).replace(",", ".") }}</td>{% endfor %}</tr></table></div>
<div class="cartao"><h3>Modelo usado: {{modelo}}</h3><ul>{% for p in passos %}<li>{{p}}</li>{% endfor %}</ul>
<p>Checagem (set/2016–ago/2017, ano que o modelo não viu): WAPE família×mês {{ "%.1f"|format(wape*100) }}% —
<span class="{{'ok' if aprovado else 'nok'}}">{{'APROVADO' if aprovado else 'REPROVADO'}}</span> contra o melhor baseline ({{rival}}).</p></div>
</main></body></html>"""


@app.route("/")
def inicio():
    familia = request.args.get("familia", "LIQUOR,WINE,BEER")
    produto = request.args.get("produto", "")
    p = filtrar(PREV, familia, produto)
    mensal = p.groupby("mes").previsao_mes.sum()
    c = filtrar(CHK[CHK.y.notna()], familia, produto)
    erro = f"{c[MODELO].sum() / c.y.sum() - 1:+.1%}" if len(c) and c.y.sum() > 0 else "—"
    return render_template_string(
        PAGINA, familias=FAMILIAS, familia=familia, produto=produto,
        produtos=sorted(PREV[PREV.family == familia].item_nbr.unique()), total_prev=mensal.sum(),
        pico=mensal.idxmax() if len(mensal) else "—", erro_chk=erro, n_prod=p.item_nbr.nunique(),
        meses=list(mensal.index), valores=list(mensal.values), modelo="escolha por distância (um vencedor para cada número de meses à frente)",
        passos=[f"{h} {'mês' if h == '1' else 'meses'} à frente: {n}" for h, n in DEC["escolha_por_h"].items()],
        wape=INFO["wape_familia_mes"][MODELO], aprovado=INFO["aprovado"], rival=INFO["rival"])


@app.route("/grafico")
def grafico():
    familia = request.args.get("familia", "LIQUOR,WINE,BEER")
    produto = request.args.get("produto", "")
    h = filtrar(HIST, familia, produto)
    h = h[h.dias_com_dados >= 28].groupby("mes").vendas_liquidas.sum()          # sem ago/2017 (15 dias)
    c = filtrar(CHK[CHK.y.notna() & (CHK.mes < "2017-08")], familia, produto).groupby("mes")[MODELO].sum()  # ago/2017: 15 dias
    p = filtrar(PREV, familia, produto).groupby("mes").previsao_mes.sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    para_data = lambda s: pd.PeriodIndex(s.index, freq="M").to_timestamp()
    ax.plot(para_data(h), h.values, "k-", label="real")
    ax.plot(para_data(c), c.values, "o--", label="previsto na checagem")
    ax.plot(para_data(p), p.values, "s-", color="#e8a33d", label="previsão 12 meses")
    ax.set_title(f"{familia}{' · produto ' + produto if produto else ''}: unidades por mês")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return Response(buf.getvalue(), mimetype="image/png")


if __name__ == "__main__":
    # porta 8050: no macOS a 5000 (padrão do Flask) é ocupada pelo AirPlay. Outra porta: PORT=9000 python3 app.py
    porta = int(os.environ.get("PORT", 8050))
    print(f"abra http://127.0.0.1:{porta}")
    app.run(host="127.0.0.1", port=porta, debug=False)
