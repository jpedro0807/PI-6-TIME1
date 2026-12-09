"""Dashboard (Dash + Plotly): previsão do modelo x real, por família e por produto.

Filtros: família e produto (ou clique numa linha da tabela de produtos).
Mostra:
  - indicadores: previsão dos próximos 12 meses, real x previsto no ano da checagem, erro do ano, erro mês a mês
    (WAPE), viés, mês de pico previsto, variação prevista sobre o último ano;
  - gráfico: histórico real, o que o modelo previu no ano da checagem (set/2016–ago/2017, que ele não viu) e a
    previsão de set/2017 a ago/2018;
  - real x previsto mês a mês na checagem (com o modelo usado em cada mês) e o erro por distância h;
  - tabela dos produtos da família com o erro de cada um (clique para filtrar).

Uso (da pasta do projeto, depois de `python3 main.py`):
    python3 app.py            # abre em http://127.0.0.1:8050
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html, no_update

RAIZ = Path(__file__).resolve().parent
MOD = RAIZ / "modelos_favorita"
AGG = RAIZ / "dados_favorita" / "agregados"
TODOS = "__todos__"
# paleta: identidade das séries em ordem fixa (real, previsto na checagem, previsão) + tintas de texto
REAL, PREV_CHK, PREV_FUT = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE, FUNDO = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
NOMES = {"baseline_mesmo_mes_ano_anterior": "mesmo mês do ano anterior", "baseline_media_3m": "média 3 meses",
         "baseline_media_12m": "média 12 meses", "baseline_sazonal_familia": "nível × época da família",
         "baseline_media_ano_anterior_e_12m": "média (ano anterior + 12m)", "floresta_aleatoria": "floresta aleatória",
         "floresta_proporcao": "floresta em proporção", "hist_gradient_boosting_poisson": "gradient boosting",
         "boosting_proporcao": "boosting em proporção", "ridge_log": "Ridge em log",
         "media_boosting_floresta": "média boosting+floresta"}


# ---------------------------------------------------------------- dados (lidos uma vez)
PREV = pd.read_csv(MOD / "previsao_produtos_12m.csv")
CHK = pd.read_csv(MOD / "checagem_produto_mes.csv.gz")
CHK = CHK[CHK.y.notna()]                                    # meses em buraco de registro não têm real
HIST = pd.read_csv(AGG / "produto_mes.csv", usecols=["mes", "item_nbr", "vendas_liquidas", "family", "class",
                                                      "perishable", "dias_com_dados"])
DEC = json.loads((MOD / "decisao_modelo.json").read_text(encoding="utf-8"))
INFO = json.loads((MOD / "checagem.json").read_text(encoding="utf-8"))
MODELO = INFO["modelo"]
ESCOLHA = {int(h): m for h, m in DEC["escolha_por_h"].items()}
MESES_CHK = sorted(CHK.mes.unique())
ITENS = HIST.drop_duplicates("item_nbr").set_index("item_nbr")[["family", "class", "perishable"]]
FAMILIAS = sorted(PREV.family.unique())


def rotulo(item):
    i = ITENS.loc[item]
    return f"item {item} · classe {i['class']}{' · perecível' if i.perishable else ''}"


def filtrar(df, familia, produto):
    if familia != TODOS:
        df = df[df.family == familia]
    return df[df.item_nbr == int(produto)] if produto not in (None, "", TODOS) else df


def fmt(v, casas=0):
    return "—" if v is None or not np.isfinite(v) else f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(v, sinal=True):
    return "—" if v is None or not np.isfinite(v) else (f"{v:+.1%}" if sinal else f"{v:.1%}").replace(".", ",")


# ---------------------------------------------------------------- cálculos
def indicadores(familia, produto):
    p = filtrar(PREV, familia, produto)
    c = filtrar(CHK, familia, produto)
    h = filtrar(HIST, familia, produto)
    mensal = p.groupby("mes").previsao_mes.sum()
    cm = c.groupby("mes")[["y", MODELO]].sum()
    real, prev = cm.y.sum(), cm[MODELO].sum()
    real_inteiro = h[h.mes.isin(MESES_CHK)].vendas_liquidas.sum()      # inclui produtos lançados depois da origem
    # variação prevista: set–jul previsto (2017/18) ÷ set–jul real (2016/17). Agosto fica fora: na base, ago/2017
    # só tem 15 dias, e comparar com ele inflaria a variação.
    real_11 = h[h.mes.isin(MESES_CHK[:-1])].vendas_liquidas.sum()
    prev_11 = mensal.iloc[:-1].sum()
    return {
        "previsao_12m": mensal.sum(),
        "pico": mensal.idxmax() if len(mensal) else "—",
        "real_chk": real, "prev_chk": prev,
        "erro_ano": prev / real - 1 if real > 0 else np.nan,
        "wape_mes": np.abs(cm[MODELO] - cm.y).sum() / real if real > 0 else np.nan,
        "variacao": prev_11 / real_11 - 1 if real_11 > 0 else np.nan,
        "novos": 1 - real / real_inteiro if real_inteiro > 0 else np.nan,
        "n_produtos": p.item_nbr.nunique(),
    }


def figura_linha(familia, produto):
    h = filtrar(HIST, familia, produto)
    h = h[h.dias_com_dados >= 28].groupby("mes").vendas_liquidas.sum()     # sem ago/2017 (só 15 dias na base)
    c = filtrar(CHK[CHK.mes < "2017-08"], familia, produto).groupby("mes")[MODELO].sum()
    p = filtrar(PREV, familia, produto).groupby("mes").previsao_mes.sum()
    data = lambda s: pd.PeriodIndex(s.index, freq="M").to_timestamp()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data(h), y=h.values, name="real", mode="lines", line=dict(color=REAL, width=2)))
    fig.add_trace(go.Scatter(x=data(c), y=c.values, name="previsto na checagem (ano que o modelo não viu)",
                             mode="lines+markers", line=dict(color=PREV_CHK, width=2, dash="dot"), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=data(p), y=p.values, name="previsão set/2017–ago/2018", mode="lines+markers",
                             line=dict(color=PREV_FUT, width=2), marker=dict(size=8, symbol="square")))
    fig.add_vrect(x0="2016-08-16", x1="2017-07-16", fillcolor=PREV_CHK, opacity=0.06, line_width=0,
                  annotation_text="checagem", annotation_position="top left")
    estilo(fig, "unidades por mês")
    return fig


def tabela_checagem(familia, produto):
    c = filtrar(CHK, familia, produto).groupby(["mes", "h"])[["y", MODELO]].sum().reset_index()
    c["erro"] = np.where(c.y > 0, c[MODELO] / c.y - 1, np.nan)
    linhas = [{"mes": r.mes + (" (15 dias)" if r.mes == "2017-08" else ""), "real": fmt(r.y),
               "previsto": fmt(r[MODELO]), "erro": pct(r.erro), "h": int(r.h),
               "modelo": NOMES.get(ESCOLHA[int(r.h)], ESCOLHA[int(r.h)])} for _, r in c.iterrows()]
    return linhas, c


def figura_barras(c):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=c.mes, y=c.y, name="real", marker_color=REAL, marker_line=dict(color=FUNDO, width=2)))
    fig.add_trace(go.Bar(x=c.mes, y=c[MODELO], name="previsto", marker_color=PREV_CHK,
                         marker_line=dict(color=FUNDO, width=2),
                         customdata=np.stack([c.erro * 100], axis=-1),
                         hovertemplate="previsto %{y:,.0f}<br>erro %{customdata[0]:+.1f}%<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    estilo(fig, "unidades no mês")
    return fig


def figura_erro_h(familia, produto):
    c = filtrar(CHK, familia, produto)
    if c.empty:                                    # ex.: BOOKS, só produtos lançados depois de ago/2016
        fig = go.Figure()
        fig.add_annotation(text="Sem produtos desta seleção no ano de teste<br>(todos foram lançados depois de ago/2016)",
                           showarrow=False, font=dict(size=13, color=TINTA2))
        estilo(fig, "", legenda=False)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    g = c.groupby("h").apply(lambda d: np.abs(d[MODELO] - d.y).sum() / max(d.y.sum(), 1e-9), include_groups=False)
    fig = go.Figure(go.Bar(x=[f"h={h}" for h in g.index], y=g.values * 100, marker_color=REAL,
                           marker_line=dict(color=FUNDO, width=2),
                           text=[pct(v, False) for v in g.values], textposition="outside",
                           hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    estilo(fig, "erro produto × mês (WAPE, %)", legenda=False)
    fig.update_yaxes(range=[0, max(g.max() * 100 * 1.25, 5)])
    return fig


def tabela_produtos(familia):
    if familia == TODOS:
        return []
    c = CHK[CHK.family == familia].groupby("item_nbr")[["y", MODELO]].sum()
    fr = CHK[CHK.family == familia].groupby("item_nbr").frequente.first()
    p = PREV[PREV.family == familia].groupby("item_nbr").previsao_mes.sum()
    t = pd.DataFrame({"real": c.y, "prev": c[MODELO], "frequente": fr, "previsao": p}).fillna({"previsao": 0})
    t["erro"] = np.where(t.real > 0, t.prev / t.real - 1, np.nan)
    t = t.sort_values("real", ascending=False)
    return [{"item_nbr": int(i), "produto": rotulo(i), "tipo": "frequente" if r.frequente else "raro",
             "real": fmt(r.real), "prev": fmt(r.prev), "erro": pct(r.erro),
             "erro_abs": abs(r.erro) if np.isfinite(r.erro) else 9.99, "previsao": fmt(r.previsao)}
            for i, r in t.iterrows()]


def estilo(fig, titulo_y, legenda=True):
    fig.update_layout(template="plotly_white", paper_bgcolor=FUNDO, plot_bgcolor=FUNDO, height=340,
                      margin=dict(l=60, r=20, t=30, b=40), hovermode="x unified" if legenda else "closest",
                      font=dict(family="system-ui, sans-serif", color=TINTA2, size=12), showlegend=legenda,
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TINTA)), separators=",.")
    fig.update_xaxes(showgrid=False, linecolor="#b9b8b1")
    fig.update_yaxes(title=titulo_y, gridcolor=GRADE, zeroline=False, rangemode="tozero")


# ---------------------------------------------------------------- layout
def cartao_kpi(id_, legenda, ajuda):
    """Indicador: valor, o que é (curto) e uma explicação em linguagem simples (também ao passar o mouse)."""
    return html.Div([html.Div(id=id_, className="v"), html.Div(legenda, className="l"),
                     html.Div(ajuda, className="ajuda")], className="kpi", title=ajuda)


def avaliacao(erro):
    """Erro (fração, sem sinal) -> selo em texto (nunca só cor): até 10% bom, até 20% razoável, acima atenção."""
    if erro is None or not np.isfinite(erro):
        return ""
    e = abs(erro)
    texto, classe = (("✓ bom", "bom") if e <= 0.10 else ("~ razoável", "medio") if e <= 0.20 else ("! atenção", "ruim"))
    return html.Span(texto, className=f"selo {classe}")


def como_ler(texto):
    return html.Div([html.B("Como ler: "), texto], className="como-ler")


CSS = f"""
body{{margin:0;background:#f3f3f0;font-family:system-ui,sans-serif;color:{TINTA}}}
header{{background:#1f3a5f;color:#fff;padding:14px 24px;font-size:17px}} header b{{color:#e8a33d}}
main{{max-width:1240px;margin:0 auto;padding:12px 16px 40px}}
.cartao{{background:{FUNDO};border-radius:8px;padding:14px 18px;margin:12px 0;box-shadow:0 1px 3px rgba(0,0,0,.07)}}
.filtros{{display:flex;gap:16px;flex-wrap:wrap;align-items:end}} .filtros>div{{min-width:260px;flex:1}}
.filtros label{{font-size:12px;color:{TINTA2};display:block;margin-bottom:4px}}
.kpis{{display:grid;grid-template-columns:repeat(7,1fr);gap:10px}}
@media(max-width:1100px){{.kpis{{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}}}}
.kpi{{background:{FUNDO};border-radius:8px;padding:12px 14px;box-shadow:0 1px 3px rgba(0,0,0,.07)}}
.kpi .v{{font-size:19px;font-weight:700;color:{TINTA}}} .kpi .l{{font-size:12px;color:{TINTA2};margin-top:2px}}
h3{{margin:2px 0 6px;font-size:15px}} .nota{{font-size:12px;color:{TINTA2}}}
.duas{{display:grid;grid-template-columns:1.4fr 1fr;gap:12px}} @media(max-width:900px){{.duas{{grid-template-columns:1fr}}}}
.kpi .ajuda{{font-size:11px;color:#7a7972;margin-top:6px;line-height:1.35}} .kpi{{cursor:help}}
.selo{{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:10px;margin-left:6px;vertical-align:middle}}
.selo.bom{{background:#dff3e6;color:#11643a}} .selo.medio{{background:#fdf1d6;color:#7a5200}} .selo.ruim{{background:#fbe1df;color:#9b2c24}}
.como-ler{{font-size:12.5px;color:{TINTA2};background:#f3f6fa;border-left:3px solid {REAL};padding:6px 10px;margin-top:6px}}
.passos{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;font-size:13px;color:{TINTA2}}}
.passos b{{color:{TINTA}}} @media(max-width:900px){{.passos{{grid-template-columns:1fr}}}}
.resumo{{font-size:15px;line-height:1.5;border-left:4px solid #e8a33d}}
details summary{{cursor:pointer;font-weight:600;font-size:15px}} dl{{font-size:13px;margin:8px 0 0}}
dt{{font-weight:600;margin-top:8px}} dd{{margin:2px 0 0 0;color:{TINTA2}}}
"""

app = Dash(__name__, title="Mercado, lembra? — dashboard")
app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")
app.layout = html.Div([
    html.Header([html.B("Mercado, lembra?"), " · quanto cada produto vai vender nos próximos 12 meses, "
                 "e o quanto o modelo acertou quando foi testado (Corporación Favorita, Equador)"]),
    html.Main([
        html.Div([html.H3("Como usar este painel"), html.Div([
            html.Div([html.B("1. Escolha uma família ou um produto "), "nos filtros abaixo (ou clique num produto na tabela do "
                      "fim da página). Tudo na página muda para a sua escolha."]),
            html.Div([html.B("2. Veja a previsão: "), "quanto deve vender de set/2017 a ago/2018 e em que mês vende mais. "
                      "É o número para planejar o estoque."]),
            html.Div([html.B("3. Veja se dá para confiar: "), "o modelo foi testado num ano que ele não viu (set/2016–ago/2017, "
                      "a \"checagem\"). Comparamos o que ele previu com o que vendeu de verdade."]),
        ], className="passos")], className="cartao"),
        html.Div([
            html.Div([html.Label("Família"), dcc.Dropdown(
                [{"label": "Todas as famílias", "value": TODOS}] + [{"label": f, "value": f} for f in FAMILIAS],
                "LIQUOR,WINE,BEER", id="familia", clearable=False)]),
            html.Div([html.Label("Produto (digite o número para buscar)"),
                      dcc.Dropdown(id="produto", placeholder="todos os produtos da família")]),
        ], className="cartao filtros"),
        html.Div(id="resumo", className="cartao resumo"),
        html.Div([cartao_kpi("k-prev", "unidades previstas de set/2017 a ago/2018",
                             "Soma da previsão dos próximos 12 meses para a seleção. Base para o pedido de estoque do ano."),
                  cartao_kpi("k-var", "crescimento previsto",
                             "Previsão de set–jul comparada com o que vendeu de verdade em set–jul do ano anterior. "
                             "Agosto fica fora: a base só tem 15 dias de ago/2017."),
                  cartao_kpi("k-pico", "mês com mais venda prevista",
                             "Mês em que o estoque precisa estar mais alto. Na cerveja é dezembro."),
                  cartao_kpi("k-real", "vendeu × previsto no teste",
                             "No ano de teste (set/2016–ago/2017): em cima, quanto vendeu de verdade; embaixo, quanto o "
                             "modelo tinha previsto sem ver esse ano."),
                  cartao_kpi("k-erro", "erro no total do ano de teste",
                             "Previsto ÷ vendido − 1. Positivo: previu a mais (sobraria estoque). Negativo: previu a menos "
                             "(faltaria). Até 10% é bom; até 20%, razoável."),
                  cartao_kpi("k-wape", "erro médio mês a mês no teste",
                             "Soma dos erros de cada mês (sem sinal) ÷ total vendido (WAPE). Diz quanto do volume o modelo "
                             "errou, mês a mês. Até 10% é bom; até 20%, razoável."),
                  cartao_kpi("k-n", "produtos na seleção",
                             "Quantos produtos entram nos números. Produto lançado depois de ago/2016 não tem previsão "
                             "no teste.")], className="kpis"),
        html.Div([html.H3("Vendas por mês: o passado, o teste e a previsão"),
                  dcc.Graph(id="g-linha", config={"displaylogo": False}),
                  como_ler(["a linha ", html.B("azul"), " é o que vendeu de verdade. Na faixa \"checagem\", a linha ",
                            html.B("laranja pontilhada"), " é o que o modelo previu sem ver aquele ano: quanto mais perto da "
                            "azul, melhor. A linha ", html.B("verde"), " é a previsão para os próximos 12 meses. Passe o mouse "
                            "para ver os números; arraste para dar zoom e clique duas vezes para voltar."]),
                  html.Div(id="nota", className="nota", style={"marginTop": "6px"})], className="cartao"),
        html.Div([
            html.Div([html.H3("Teste: vendeu × previsto em cada mês"),
                      dcc.Graph(id="g-barras", config={"displaylogo": False}),
                      como_ler(["para cada mês do ano de teste, a barra ", html.B("azul"), " é o que vendeu e a ",
                                html.B("laranja"), " é o que o modelo previu. Barras da mesma altura = acerto. "
                                "Ago/2017 é baixo porque a base só tem 15 dias desse mês (nos dois lados)."])],
                     className="cartao"),
            html.Div([html.H3("Erro conforme a distância da previsão"),
                      dcc.Graph(id="g-h", config={"displaylogo": False}),
                      como_ler(["h é quantos meses à frente o modelo previu (h=1: o mês seguinte; h=12: um ano depois). "
                                "Barra mais baixa = erro menor. Por produto o erro é maior que por família, porque os erros "
                                "dos produtos se compensam na soma."])], className="cartao"),
        ], className="duas"),
        html.Div([html.H3("Teste mês a mês: os números e qual modelo foi usado"), dash_table.DataTable(
            id="t-chk", columns=[{"name": n, "id": i} for i, n in [
                ("mes", "mês"), ("real", "vendeu de verdade"), ("previsto", "modelo previu"),
                ("erro", "erro (+ a mais, − a menos)"), ("h", "meses à frente (h)"), ("modelo", "modelo usado")]],
            style_cell={"fontFamily": "system-ui", "fontSize": 13, "padding": "4px 10px", "textAlign": "right"},
            style_header={"backgroundColor": "#eef1f6", "fontWeight": 600}, style_as_list_view=True),
            como_ler("cada mês foi previsto a partir de ago/2016. Para cada distância (h) foi escolhido o modelo de "
                     "aprendizado de máquina que mais acertou nos testes de 2014 e 2015 — por exemplo, \"boosting em "
                     "proporção\" aprende quanto o mês vai vender em relação à média do produto (dezembro = 1,9x o normal).")], className="cartao"),
        html.Div([html.H3(id="t-prod-titulo"), dash_table.DataTable(
            id="t-prod", columns=[{"name": n, "id": i} for i, n in [
                ("produto", "produto"), ("tipo", "vende todo mês?"), ("real", "vendeu no teste"),
                ("prev", "previsto no teste"), ("erro", "erro do ano"), ("previsao", "previsão próximos 12 meses")]],
            page_size=12, sort_action="native", filter_action="native",
            style_cell={"fontFamily": "system-ui", "fontSize": 13, "padding": "4px 10px", "textAlign": "right"},
            style_cell_conditional=[{"if": {"column_id": "produto"}, "textAlign": "left"}],
            style_header={"backgroundColor": "#eef1f6", "fontWeight": 600}, style_as_list_view=True,
            style_data_conditional=[
                {"if": {"filter_query": "{erro_abs} > 0.5"}, "color": "#c0392b"},
                {"if": {"filter_query": "{erro_abs} <= 0.1"}, "color": "#1c7c54"}]),
            como_ler(["clique numa linha para ver só aquele produto. Use a linha em branco sob o cabeçalho para filtrar "
                      "(ex.: digite >0 em \"erro do ano\") e clique no cabeçalho para ordenar. Texto ",
                      html.B("verde", style={"color": "#1c7c54"}), ": erro do ano até 10%; ",
                      html.B("vermelho", style={"color": "#c0392b"}), ": acima de 50%. \"Frequente\" = vendeu em pelo menos "
                      "10 dos 12 meses antes do teste; \"raro\" = vende de vez em quando (mais difícil de prever)."])],
            className="cartao", id="bloco-produtos"),
        html.Div([html.H3("Como o modelo foi escolhido"),
                  html.P("Não é um modelo só: para cada distância (meses à frente) foi escolhido o modelo de aprendizado de "
                         "máquina que mais acertou nos testes de 2014 e 2015, seguindo regras escritas no código antes de olhar "
                         "o ano de teste:", className="nota"),
                  html.Ul([html.Li(f"{h} {'mês' if h == 1 else 'meses'} à frente: {NOMES.get(m, m)}")
                           for h, m in ESCOLHA.items()], style={"fontSize": "13px", "columns": 2}),
                  html.P(["Regras: (1) menor erro por família e mês; (2) elimina quem erra sempre para o mesmo lado (viés "
                          "acima de 10%; se todos passarem disso, ficam todos); (3) as regras simples servem só de "
                          "comparação; (4) empate (diferença menor que 0,5 ponto) fica o mais simples. "
                          "Resultado no ano de teste: ",
                          html.B("APROVADO" if INFO["aprovado"] else "REPROVADO"),
                          f" — erro de {pct(INFO['wape_familia_mes'][MODELO], False)} contra "
                          f"{pct(INFO['wape_familia_mes'][INFO['rival']], False)} da melhor regra simples "
                          f"({NOMES.get(INFO['rival'], INFO['rival'])})."], className="nota")],
                 className="cartao"),
        html.Div(html.Details([html.Summary("Glossário (clique para abrir)"), html.Dl([
            html.Dt("Checagem / ano de teste"),
            html.Dd("set/2016 a ago/2017. O modelo foi treinado só até ago/2016 e previu esse ano sem vê-lo; depois comparamos "
                    "com o que vendeu de verdade. É a prova de que a previsão funciona."),
            html.Dt("Previsão"), html.Dd("set/2017 a ago/2018: o modelo treinado com todo o histórico, prevendo o futuro."),
            html.Dt("Erro do ano"), html.Dd("Previsto ÷ vendido − 1, somando o ano todo. +10% = previu 10% a mais."),
            html.Dt("Erro mês a mês (WAPE)"),
            html.Dd("Soma dos erros de cada mês, sem sinal, dividida pelo total vendido. Não deixa um mês a mais compensar "
                    "outro a menos; por isso é mais exigente que o erro do ano."),
            html.Dt("Viés"), html.Dd("Se o modelo erra sempre para o mesmo lado (sempre a mais ou sempre a menos)."),
            html.Dt("h (meses à frente)"), html.Dd("Distância entre o fim do treino e o mês previsto. Prever longe é mais difícil."),
            html.Dt("Regra simples"),
            html.Dd("Conta sem aprendizado de máquina: \"média dos últimos 3 meses\", \"mesmo mês do ano anterior\", \"média "
                    "de 12 meses\". Servem de régua: mostram quanto o modelo ganha (ou perde) de uma conta simples."),
            html.Dt("Floresta aleatória"), html.Dd("Modelo de aprendizado de máquina (muitas árvores de decisão votando)."),
            html.Dt("Boosting em proporção"),
            html.Dd("Modelo de aprendizado de máquina (árvores em sequência, cada uma corrigindo a anterior) que prevê a "
                    "proporção sobre a média do produto em vez do volume: assim um produto pequeno e um grande aprendem "
                    "a época juntos."),
            html.Dt("Frequente × raro"), html.Dd("Frequente vendeu em pelo menos 10 dos 12 meses antes do teste."),
            html.Dt("Unidades"), html.Dd("Unidades vendidas somadas em todas as 54 lojas (produtos a granel, em kg)."),
            html.Dt("Produto lançado depois"),
            html.Dd("Produto que começou a vender depois de ago/2016: o modelo não o conhecia, então fica fora do teste."),
        ])]), className="cartao"),
    ]),
])


# ---------------------------------------------------------------- interações
@app.callback(Output("produto", "options"), Output("produto", "value"), Input("familia", "value"))
def opcoes_produto(familia):
    itens = PREV.item_nbr.unique() if familia == TODOS else PREV[PREV.family == familia].item_nbr.unique()
    vol = CHK.groupby("item_nbr").y.sum().reindex(itens).fillna(0).sort_values(ascending=False)
    return [{"label": rotulo(i), "value": str(i)} for i in vol.index], None


@app.callback(Output("produto", "value", allow_duplicate=True), Input("t-prod", "active_cell"),
              State("t-prod", "derived_viewport_data"), prevent_initial_call=True)
def clicar_produto(celula, linhas):
    if not celula or not linhas:
        return no_update
    return str(linhas[celula["row"]]["item_nbr"])


@app.callback(
    [Output(k, "children") for k in ["k-prev", "k-var", "k-pico", "k-real", "k-erro", "k-wape", "k-n"]] +
    [Output("g-linha", "figure"), Output("g-barras", "figure"), Output("g-h", "figure"), Output("t-chk", "data"),
     Output("t-prod", "data"), Output("t-prod-titulo", "children"), Output("bloco-produtos", "style"), Output("nota", "children"),
     Output("resumo", "children")],
    Input("familia", "value"), Input("produto", "value"))
def atualizar(familia, produto):
    k = indicadores(familia, produto)
    linhas, c = tabela_checagem(familia, produto)
    nota = (f"Observação: {pct(k['novos'], False)} do que esta seleção vendeu no ano de teste veio de produtos lançados "
            "depois de ago/2016, que o modelo não conhecia; eles ficam fora da comparação do teste." if not produto else
            "Meses sem registro na base (falhas de coleta) ficam fora da comparação.")
    nome = (rotulo(int(produto)) if produto else "todas as famílias" if familia == TODOS else f"a família {familia}")
    lado = "a mais" if k["erro_ano"] > 0 else "a menos"
    resumo = [html.B("Resumo: "), f"para {nome}, o modelo prevê ", html.B(f"{fmt(k['previsao_12m'])} unidades"),
              f" de set/2017 a ago/2018 ({pct(k['variacao'])} sobre o ano anterior), com pico em ", html.B(k["pico"]),
              ". No ano de teste ele errou ", html.B(f"{pct(k['erro_ano'])} no total"), f" (previu {lado})",
              avaliacao(k["erro_ano"]), " e ", html.B(f"{pct(k['wape_mes'], False)} mês a mês"), avaliacao(k["wape_mes"]), "."]
    return (fmt(k["previsao_12m"]), pct(k["variacao"]), k["pico"], [fmt(k["real_chk"]), html.Br(), "× " + fmt(k["prev_chk"])],
            [pct(k["erro_ano"]), avaliacao(k["erro_ano"])], [pct(k["wape_mes"], False), avaliacao(k["wape_mes"])],
            fmt(k["n_produtos"]),
            figura_linha(familia, produto), figura_barras(c), figura_erro_h(familia, produto), linhas,
            tabela_produtos(familia) if not produto else [],
            f"Produtos de {familia}, do que mais vende para o que menos vende" if familia != TODOS else "",
            {"display": "none"} if (produto or familia == TODOS) else {}, nota, resumo)


if __name__ == "__main__":
    # porta 8050: no macOS a 5000 é ocupada pelo AirPlay. Outra porta: PORT=9000 python3 app.py
    porta = int(os.environ.get("PORT", 8050))
    print(f"abra http://127.0.0.1:{porta}")
    app.run(host="127.0.0.1", port=porta, debug=False)
