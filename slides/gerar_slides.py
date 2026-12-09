"""Gera slides/apresentacao.html: a história do projeto em capítulos, um slide por ideia, com animações.

Lê os resultados que existirem em modelos_favorita/ e dados_favorita/agregados/: gráficos e números saem
da última rodada. Se uma etapa ainda não rodou, o slide mostra "pendente" e o comando a rodar.
Um arquivo só, sem internet: os gráficos são SVG desenhados aqui e as imagens vão embutidas.

Uso (da pasta do projeto):
    python3 main.py                      # gera os resultados (escolha, checagem, previsão)
    python3 slides/gerar_slides.py       # gera os slides
Apresentar: → / espaço avança (revela os itens um a um), ← volta, N mostra o que falar, F tela cheia,
O visão geral, Ctrl+P salva em PDF (um slide por página, tudo revelado).
"""
import base64
import html
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
MOD = RAIZ / "modelos_favorita"
EXP = MOD / "exploracao"
GRA = MOD / "graficos"
AGG = RAIZ / "dados_favorita" / "agregados"
SAIDA = Path(__file__).resolve().parent / "apresentacao.html"
CERVEJA = "LIQUOR,WINE,BEER"
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
CAPITULOS = ["A pergunta", "1ª tentativa", "Nova base", "Preparar", "Descobrir", "Prever", "Checar", "Lições"]
NOMES = {"baseline_mesmo_mes_ano_anterior": "mesmo mês do ano anterior",
         "baseline_media_3m": "média dos últimos 3 meses",
         "baseline_media_12m": "média dos últimos 12 meses",
         "baseline_sazonal_familia": "nível 3 meses × época da família",
         "baseline_media_ano_anterior_e_12m": "média (ano anterior + 12 meses)",
         "hist_gradient_boosting_poisson": "gradient boosting", "floresta_aleatoria": "floresta aleatória",
         "ridge_log": "ridge em log", "floresta_proporcao": "floresta em proporção",
         "media_boosting_floresta": "média boosting + floresta", "escolhido_por_h": "vencedor de cada distância"}

# cores (iguais às do CSS)
TINTA, AZUL, AMBAR, VERDE, CORAL, CINZA = "#14213d", "#3a5a8c", "#f2a541", "#2a9d8f", "#e76f51", "#b8bfcc"


# ---------------------------------------------------------------- utilidades
def esc(t):
    return html.escape(str(t))


def img(caminho, alt):
    if not caminho.exists():
        return pendente(f"imagem {caminho.name} ainda não gerada")
    b64 = base64.b64encode(caminho.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{esc(alt)}">'


def pendente(o_que, comando="python3 main.py"):
    return (f'<div class="pendente"><b>Pendente:</b> {esc(o_que)}.<br>Rode <code>{comando}</code> e depois '
            f'<code>python3 slides/gerar_slides.py</code>.</div>')


def codigo(txt):
    return f'<pre class="codigo"><code>{esc(txt.strip())}</code></pre>'


def pct(x, casas=1, sinal=False):
    s = f"{x * 100:+.{casas}f}%" if sinal else f"{x * 100:.{casas}f}%"
    return s.replace(".", ",")


def num(x):
    return f"{x:,.0f}".replace(",", ".")


def ler_json(nome, pasta=MOD):
    p = pasta / nome
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def contar(valor, casas=0, suf="", pre=""):
    """Número que conta de 0 até o valor quando o slide aparece."""
    final = f"{pre}{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".") + suf
    return f'<span class="conta" data-n="{valor}" data-c="{casas}" data-s="{esc(suf)}" data-p="{esc(pre)}">{final}</span>'


def d(k, passo=0.12, ini=0.15):
    """Atraso da animação de entrada do k-ésimo elemento."""
    return f'style="--d:{ini + k * passo:.2f}s"'


# ---------------------------------------------------------------- gráficos SVG (animados pelo CSS)
def _escala(vmin, vmax, a, b):
    return lambda v: a + (v - vmin) / (vmax - vmin or 1) * (b - a)


def grafico_linhas(series, rotulos, w=900, h=380, fmt=num, notas=(), ymin=0):
    """series: lista de (nome, valores, cor, espessura, tracejado). Desenha linhas que se traçam ao entrar."""
    m = dict(e=60, d=130, c=20, b=40)
    todos = [v for _, vs, *_ in series for v in vs if v == v]
    vmax = max(todos) * 1.08
    x = _escala(0, len(rotulos) - 1, m["e"], w - m["d"])
    y = _escala(ymin, vmax, h - m["b"], m["c"])
    out = [f'<svg class="graf" viewBox="0 0 {w} {h}" role="img">']
    for k in range(5):
        v = ymin + (vmax - ymin) * k / 4
        out.append(f'<line class="grade" x1="{m["e"]}" x2="{w - m["d"]}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="eixo" x="{m["e"] - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
    for i, r in enumerate(rotulos):
        out.append(f'<text class="eixo" x="{x(i):.1f}" y="{h - 14}" text-anchor="middle">{esc(r)}</text>')
    rotulos_serie = []
    for k, (nome, vs, cor, esp, tr) in enumerate(series):
        trechos, atual = [], []
        for i, v in enumerate(vs):  # NaN quebra a linha (mês sem dado)
            if v == v:
                atual.append(f"{x(i):.1f},{y(v):.1f}")
            elif atual:
                trechos.append(atual)
                atual = []
        if atual:
            trechos.append(atual)
        dash = ' stroke-dasharray="6 6"' if tr else ""
        cls = "traco" if not tr else "traco tracejado"
        for pts in trechos:
            out.append(f'<polyline class="{cls}" style="--d:{0.2 + k * 0.35:.2f}s" pathLength="1" points="{" ".join(pts)}" '
                       f'fill="none" stroke="{cor}" stroke-width="{esp}" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        ult = max(i for i, v in enumerate(vs) if v == v)
        rotulos_serie.append([y(vs[ult]) + 6, x(ult) + 12, k, cor, nome])
    rotulos_serie.sort()
    for a, b in zip(rotulos_serie, rotulos_serie[1:]):  # afasta rótulos que se sobrepõem
        b[0] = max(b[0], a[0] + 22)
    for yy, xx, k, cor, nome in rotulos_serie:
        if nome:
            out.append(f'<text class="rot-serie" style="--d:{0.9 + k * 0.35:.2f}s;fill:{cor}" x="{xx:.1f}" y="{yy:.1f}">{esc(nome)}</text>')
    for i, v, txt in notas:
        out.append(f'<g class="nota-graf" style="--d:1.8s"><circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="9"/>'
                   f'<text x="{x(i):.1f}" y="{y(v) - 20:.1f}" text-anchor="middle">{esc(txt)}</text></g>')
    out.append("</svg>")
    return "".join(out)


def grafico_barras(rotulos, valores, cores, w=900, h=360, fmt=num, rot_valor=None):
    m = dict(e=20, d=20, c=40, b=40)
    vmax = max(valores) * 1.1
    n = len(valores)
    larg = (w - m["e"] - m["d"]) / n
    y = _escala(0, vmax, h - m["b"], m["c"])
    out = [f'<svg class="graf" viewBox="0 0 {w} {h}" role="img">',
           f'<line class="grade" x1="{m["e"]}" x2="{w - m["d"]}" y1="{h - m["b"]}" y2="{h - m["b"]}"/>']
    for i, (r, v, c) in enumerate(zip(rotulos, valores, cores)):
        x0 = m["e"] + i * larg + larg * 0.14
        out.append(f'<rect class="barra-g" style="--d:{0.15 + i * 0.06:.2f}s" x="{x0:.1f}" y="{y(v):.1f}" '
                   f'width="{larg * 0.72:.1f}" height="{h - m["b"] - y(v):.1f}" rx="5" fill="{c}"/>')
        t = rot_valor[i] if rot_valor else fmt(v)
        if t:
            out.append(f'<text class="val-barra" style="--d:{0.6 + i * 0.06:.2f}s" x="{x0 + larg * 0.36:.1f}" '
                       f'y="{y(v) - 8:.1f}" text-anchor="middle">{esc(t)}</text>')
        out.append(f'<text class="eixo" x="{x0 + larg * 0.36:.1f}" y="{h - 14}" text-anchor="middle">{esc(r)}</text>')
    out.append("</svg>")
    return "".join(out)


def grafico_duelo(linhas, w=900, h=520):
    """Para cada distância h: barra da melhor regra simples × melhor ML; o escolhido ganha um ✓."""
    m = dict(e=50, d=20, c=30, b=46)
    vals = [v for l in linhas for v in (l["regra"], l["ml"]) if v == v and v is not None]
    vmax = max(vals) * 1.15
    n = len(linhas)
    larg = (w - m["e"] - m["d"]) / n
    y = _escala(0, vmax, h - m["b"], m["c"])
    out = [f'<svg class="graf" viewBox="0 0 {w} {h}" role="img">']
    for k in range(4):
        v = vmax * k / 4
        out.append(f'<line class="grade" x1="{m["e"]}" x2="{w - m["d"]}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="eixo" x="{m["e"] - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{pct(v, 0)}</text>')
    for i, l in enumerate(linhas):
        x0 = m["e"] + i * larg + larg * 0.12
        bl = larg * 0.36
        ml_ganha = l["escolhido"] == l["ml_nome"]
        for j, (chave, cor) in enumerate([("regra", AZUL), ("ml", AMBAR)]):
            v = l[chave]
            xx = x0 + j * (bl + 2)
            if v is None or v != v:
                out.append(f'<text class="eixo" x="{xx + bl / 2:.1f}" y="{h - m["b"] - 6}" text-anchor="middle">–</text>')
                continue
            out.append(f'<rect class="barra-g" style="--d:{0.15 + i * 0.07 + j * 0.03:.2f}s" x="{xx:.1f}" y="{y(v):.1f}" '
                       f'width="{bl:.1f}" height="{h - m["b"] - y(v):.1f}" rx="3" fill="{cor}"/>')
            if (j == 1) == ml_ganha:
                out.append(f'<text class="check" style="--d:{1.2 + i * 0.07:.2f}s" x="{xx + bl / 2:.1f}" '
                           f'y="{y(v) - 8:.1f}" text-anchor="middle">✓</text>')
        out.append(f'<text class="eixo" x="{x0 + bl:.1f}" y="{h - 20}" text-anchor="middle">{l["h"]}</text>')
    out.append(f'<text class="eixo" x="{w / 2}" y="{h + 14}" text-anchor="middle">meses à frente (h)</text></svg>')
    return "".join(out)


def mapa_calor(idx, familias):
    def cor(v):
        if v >= 1:
            t = min((v - 1) / 0.9, 1)
            a, b = (255, 255, 255), (242, 165, 65)
        else:
            t = min((1 - v) / 0.45, 1)
            a, b = (255, 255, 255), (58, 90, 140)
        c = tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))
        return f"rgb{c}"
    cab = '<div class="mc-cel mc-cab"></div>' + "".join(f'<div class="mc-cel mc-cab">{m}</div>' for m in MESES)
    linhas = []
    for k, f in enumerate(familias):
        vs = idx.loc[f]
        cels = "".join(
            f'<div class="mc-cel" style="background:{cor(v)};--d:{0.1 + k * 0.05 + j * 0.02:.2f}s" title="{v:.2f}">'
            f'{"%.1f" % v if v >= 1.45 or v <= 0.6 else ""}</div>'.replace(".", ",")
            for j, v in enumerate(vs.values))
        linhas.append(f'<div class="mc-nome">{esc(f.title())}</div>{cels}')
    return f'<div class="mapa-calor">{cab}{"".join(linhas)}</div>'


# ---------------------------------------------------------------- slides
def slides():
    s = []

    def add(cap, titulo, corpo, fala, classe=""):
        s.append(dict(cap=cap, titulo=titulo, corpo=corpo, fala=fala, classe=classe))

    # ------------------------------------------------ capa
    barras_capa = "".join(f'<span style="--h:{v}%;--d:{0.4 + i * 0.07:.2f}s"></span>'
                          for i, v in enumerate([34, 42, 40, 37, 41, 43, 38, 42, 39, 43, 45, 96]))
    add(None, "", f"""
      <div class="capa">
        <div class="capa-txt">
          <div class="capa-tag anim" {d(0)}>PI-6 · Time 1</div>
          <h1 class="anim" {d(1)}>Mercado,<br><em>lembra?</em></h1>
          <p class="capa-sub anim" {d(2)}>Quanto cada produto vai vender — e em que época do ano.</p>
          <p class="capa-desc anim" {d(3)}>A história do projeto: o que tentamos, o que deu errado<br>e como chegamos a uma previsão confiável.</p>
        </div>
        <div class="capa-graf anim" {d(2)}><div class="capa-barras">{barras_capa}</div>
          <div class="capa-leg"><span>jan</span><span>🍺 dez</span></div></div>
      </div>""",
        "Apresentar o time e a ideia em uma frase: queremos que o mercado saiba quanto vai vender de cada produto "
        "e em que mês. O gráfico já adianta o final: a cerveja dobra em dezembro.", "slide-capa")

    # ------------------------------------------------ capítulo 1: a pergunta
    add(0, "A pergunta", f"""
      <div class="pergunta">
        <div class="perg-card anim" {d(0)}><div class="perg-ico">📦</div><h3>Quanto?</h3>
          <p>Unidades de cada <b>produto</b> e de cada <b>família</b></p></div>
        <div class="perg-mais anim" {d(1)}>+</div>
        <div class="perg-card anim" {d(2)}><div class="perg-ico">📅</div><h3>Quando?</h3>
          <p>Mês a mês, nos <b>próximos 12 meses</b></p></div>
        <div class="perg-mais anim" {d(3)}>=</div>
        <div class="perg-card destaque anim" {d(4)}><div class="perg-ico">🏪</div><h3>Para o mercado</h3>
          <p>Planejar <b>estoque</b> e entender <b>tendências</b></p></div>
      </div>
      <div class="faixa anim" {d(6)}>Fio condutor da apresentação: a família <b>LIQUOR, WINE, BEER</b> 🍺 — em dezembro ela vende <b>o dobro</b>.</div>""",
        "A pergunta é do lado do mercado, não do cliente. Duas partes: quanto e quando. "
        "Vou usar a cerveja como exemplo durante toda a apresentação porque a época dela é muito clara.")

    add(0, "A jornada em 7 passos", f"""
      <div class="jornada">
        {"".join(f'<div class="passo anim" {d(i, 0.1)}><div class="passo-n">{i + 1}</div><div class="passo-ico">{ico}</div>'
                 f'<b>{t}</b><span>{sub}</span></div>' for i, (ico, t, sub) in enumerate([
            ("🛒", "1ª tentativa", "base Instacart"), ("🔄", "Nova base", "Corporación Favorita"),
            ("🧹", "Preparar", "125 mi de linhas"), ("🔍", "Descobrir", "cada família tem época"),
            ("🤖", "Prever", "regras × ML"), ("✅", "Checar", "um ano que ninguém viu"),
            ("📚", "Lições", "o que deu errado")]))}
      </div>""",
        "Mapa da apresentação. Começamos com uma base que não serviu, trocamos, preparamos os dados, exploramos, "
        "treinamos, checamos e terminamos com as lições.")

    # ------------------------------------------------ capítulo 2: Instacart
    add(1, "1ª tentativa: base Instacart", f"""
      <div class="tres">
        <div class="res-card anim" {d(0)}><div class="res-tag">Modelo A</div><p>O cliente vai recomprar em 30 dias?</p>
          <div class="res-num bom">{contar(0.780, 3)}</div><div class="res-leg">PR-AUC · referência 0,590</div></div>
        <div class="res-card anim" {d(1)}><div class="res-tag">Modelo B</div><p>Em quantos dias vai recomprar?</p>
          <div class="res-num ruim">{contar(21.2, 1, " dias")}</div><div class="res-leg">erro médio · referência 23,0 (fraco)</div></div>
        <div class="res-card anim" {d(2)}><div class="res-tag">Modelo C</div><p>Compras por produto em 1 ano</p>
          <div class="res-num bom">{contar(2.5, 1, "%")}</div><div class="res-leg">erro por departamento · referência 8,3%</div></div>
      </div>
      <p class="nota anim" {d(4)}>Clientes agrupados com KMeans (k = 3), usados como característica nos modelos A e B.</p>""",
        "Na primeira fase usamos a base Instacart, de clientes. Construímos três modelos. O A e o C foram bem, "
        "o B quase não ganhou da referência simples.")

    add(1, "Por que não deu para continuar", f"""
      <div class="duas">
        <div class="anim" {d(0)}><div class="grande-frase">Sem <span class="riscado">datas</span>,<br>sem <b>época do ano</b>.</div>
          <ul class="lista-x">
            <li class="frag">Só dia da semana, hora e "dias desde o pedido anterior" (máx. 30)</li>
            <li class="frag">Ninguém com mais de <b>365 dias</b> de histórico</li>
            <li class="frag">Sem quantidade e sem preço</li></ul></div>
        <div class="anim" {d(1)}><h3>Erros que viraram lições</h3>
          <div class="licao frag"><b>9,7×</b> mais pedidos num "dia 0" falso → previsão inflada em até <b>+42%</b></div>
          <div class="licao frag">Floresta sem limite de folhas <b>estourou 15 GB</b> de memória</div>
          <div class="licao frag">Treinos em paralelo deixaram tudo <b>mais lento</b></div></div>
      </div>
      <div class="faixa frag">Lição principal: <b>olhar o volume por dia/mês antes de modelar.</b></div>""",
        "O problema da Instacart: ela não tem datas, então é impossível ver dezembro. "
        "E três erros que nos ensinaram algo — o principal: olhar os dados por dia antes de modelar.")

    # ------------------------------------------------ capítulo 3: Favorita
    add(2, "Nova base: Corporación Favorita", f"""
      <div class="kpis">
        <div class="kpi anim" {d(0)}><div class="v">{contar(125, 0, " mi")}</div><div class="r">linhas de venda (4,7 GB)</div></div>
        <div class="kpi anim" {d(1)}><div class="v">{contar(4100)}</div><div class="r">produtos em 33 famílias</div></div>
        <div class="kpi anim" {d(2)}><div class="v">{contar(54)}</div><div class="r">lojas no Equador</div></div>
        <div class="kpi anim" {d(3)}><div class="v">{contar(4.6, 1, " anos")}</div><div class="r">jan/2013 → ago/2017</div></div>
      </div>
      <div class="porque">
        <div class="frag"><span class="ok-ico">✓</span><b>Datas reais</b> → dá para ver a época do ano</div>
        <div class="frag"><span class="ok-ico">✓</span><b>Quantidade</b> vendida (inclusive por peso)</div>
        <div class="frag"><span class="ok-ico">✓</span>Cada mês aparece <b>4 vezes</b> na história</div>
      </div>""",
        "Trocamos para uma rede de supermercados do Equador. 125 milhões de linhas, com datas reais e quantidades. "
        "É exatamente o que faltava.")

    # ------------------------------------------------ capítulo 4: preparar
    add(3, "125 milhões de linhas numa máquina comum", f"""
      <div class="funil">
        <div class="funil-et anim" {d(0)}><div class="funil-v">{contar(125000000)}</div><div>linhas de venda (uma por dia, loja e produto)</div></div>
        <div class="funil-seta anim" {d(1)}>↓ lidas em partes de <b>5 milhões</b> · só 4 colunas · tipos pequenos</div>
        <div class="funil-et meio anim" {d(2)}><div class="funil-v">25 partes</div><div>cada parte vira "produto × mês" e é descartada</div></div>
        <div class="funil-seta anim" {d(3)}>↓ soma das partes</div>
        <div class="funil-et fim anim" {d(4)}><div class="funil-v">{contar(159000)}</div><div>linhas · em ~2 minutos · cabe em 16 GB</div></div>
      </div>""",
        "Não dá para abrir o arquivo inteiro na memória. Lemos em pedaços de 5 milhões, resumimos cada pedaço "
        "e jogamos fora. No fim sobram 159 mil linhas: produto por mês.")

    add(3, "Armadilhas escondidas nos dados", f"""
      <div class="grade4">
        <div class="cartao anim" {d(0)}><div class="c-ico">↩️</div><h3>Devoluções</h3><p>Venda negativa = devolução. Só <b>0,013%</b> do volume.</p></div>
        <div class="cartao anim" {d(1)}><div class="c-ico">🏷️</div><h3>Promoção vazia</h3><p>Vazio até mar/2014. "Vazio" não é "sem promoção".</p></div>
        <div class="cartao anim" {d(2)}><div class="c-ico">🎄</div><h3>Dezembro com 30 dias</h3><p>25/12 não existe: lojas fechadas.</p></div>
        <div class="cartao anim" {d(3)}><div class="c-ico">✂️</div><h3>Agosto/2017 pela metade</h3><p>A base termina no dia 15.</p></div>
      </div>
      <div class="faixa frag">Solução: comparar sempre <b>vendas por dia</b> do mês — meses curtos deixam de enganar.</div>""",
        "Quatro detalhes que, se ignorados, enganam o modelo. A solução comum para os meses de tamanho diferente "
        "foi trabalhar com vendas por dia.")

    buraco = grafico_linhas(
        [("", [float("nan")] * 4 + [101, 4, 3, 5, 2, 103] + [float("nan")] * 2, CORAL, 4, True),
         ("com a regra", [100, 104, 98, 102, 101, float("nan"), float("nan"), float("nan"), float("nan"), 103, 99, 105], VERDE, 5, False)],
        ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"], w=700, h=320,
        fmt=lambda v: "", notas=[(6.5, 3.5, "venda zero?")])
    add(3, "Mês sem registro não é venda zero", f"""
      <div class="duas larga-esq">
        <div class="anim" {d(0)}>{buraco}</div>
        <div><div class="anim" {d(1)}><h3>O que achamos</h3>
          <p>Várias famílias (PRODUCE, PET SUPPLIES, CELEBRATION…) estão <b>vazias de jan a mai/2015</b>. Lidas como zero, uma regra boba ganhou de todos os modelos.</p></div>
          <div class="regra frag"><b>Regra:</b> mês abaixo de <b>50%</b> da mediana de 13 meses → <b>"sem dado"</b>, não zero.</div>
          <p class="nota frag">Limitação: em famílias muito sazonais ou pequenas, um vale real às vezes é marcado como buraco.</p></div>
      </div>""",
        "Esse foi o erro mais caro da fase 2. Meses sem registro pareciam venda zero e estragaram tudo. "
        "A correção: se o mês cai abaixo da metade do normal, tratamos como dado faltando.")

    # ------------------------------------------------ capítulo 5: descobrir
    corpo = pendente("agregados por família × mês", "python3 main.py --etapas preparar")
    if (AGG / "familia_mes.csv").exists():
        f = pd.read_csv(AGG / "familia_mes.csv")
        c = f[f.family == CERVEJA].assign(pd_=lambda x: x.vendas_liquidas / x.dias_com_dados,
                                         ano=lambda x: x.mes.str[:4], m=lambda x: x.mes.str[5:].astype(int))
        tons = {"2013": "#d9c6a0", "2014": "#e8b86a", "2015": "#d98a2b", "2016": TINTA}
        ser = []
        for a, cor in tons.items():
            v = c[c.ano == a].set_index("m").pd_.reindex(range(1, 13)).tolist()
            ser.append((a, v, cor, 5 if a == "2016" else 3, False))
        dez16 = c[(c.ano == "2016") & (c.m == 12)].pd_.iloc[0]
        media16 = c[c.ano == "2016"].pd_.mean()
        g = grafico_linhas(ser, MESES, w=1000, h=400, fmt=lambda v: f"{v / 1000:.0f} mil",
                           notas=[(11, dez16, f"{dez16 / media16:.1f}× a média".replace(".", ","))])
        corpo = f"""<div class="graf-grande anim" {d(0)}>{g}</div>
          <p class="legenda anim" {d(3)}>Vendas por dia da família {CERVEJA}, cada linha é um ano. Dezembro ≈ <b>2×</b> em <b>todos</b> os anos — e o volume cresce de um ano para o outro.</p>"""
    add(4, "Descoberta: a cerveja tem época", corpo,
        "Este é o gráfico mais importante. Cada linha é um ano. Todo ano dezembro salta para o dobro. "
        "E cada ano fica um pouco acima do anterior: crescimento.")

    corpo = pendente("índice sazonal das famílias", "python3 analisar_favorita.py")
    if (EXP / "indice_sazonal_familias.csv").exists():
        idx = pd.read_csv(EXP / "indice_sazonal_familias.csv", index_col=0)
        forca = (idx.max(axis=1) / idx.min(axis=1)).sort_values(ascending=False)
        escolha = list(forca.index[:9]) + list(forca.index[-3:])
        corpo = f"""<div class="duas larga-esq">
          <div class="anim" {d(0)}>{mapa_calor(idx, escolha)}</div>
          <div><div class="anim" {d(1)}><h3>Como ler</h3><p>Cada célula = vendas do mês ÷ média do ano.
            <span class="chip amb">laranja</span> vende mais, <span class="chip az">azul</span> vende menos.</p></div>
            <div class="frag"><h3>As mais sazonais</h3><p>{", ".join(esc(x.title()) for x in forca.index[:3])}: picos de até <b>{idx.loc[forca.index[0]].max():.1f}×</b>.</p></div>
            <div class="frag"><h3>As estáveis</h3><p>As 3 últimas linhas ({", ".join(esc(x.title()) for x in forca.index[-3:])}) quase não mudam — para elas o calendário ajuda pouco.</p></div></div>
        </div>""".replace(f"{idx.loc[forca.index[0]].max():.1f}×", f"{idx.loc[forca.index[0]].max():.1f}×".replace(".", ","))
    add(4, "Cada família tem a sua época", corpo,
        "Não é só a cerveja. Este mapa mostra as 9 famílias mais sazonais e as 3 mais estáveis. "
        "Material escolar tem pico na volta às aulas, cerveja e celebração em dezembro.")

    add(4, "Um mistério: o pico de junho a agosto/2016", f"""
      <div class="img-caixa anim" {d(0)}>{img(EXP / "cerveja_julho_2016_diario.png", "cerveja diária 2016")}</div>
      <div class="pistas">
        <div class="pista frag"><b>🔎 Pista 1</b><br>Não é um dia isolado: o nível sobe em 18/jun (recorde de 14,7 mil) e fica alto até agosto.</div>
        <div class="pista frag"><b>🔎 Pista 2</b><br>Poucas lojas? Em parte: a loja 18 vendeu 3,6×, mas as 3 maiores somam só 14,7%.</div>
        <div class="pista frag"><b>🔎 Pista 3</b><br>Nenhum feriado nacional explica.</div>
        <div class="pista conclusao frag"><b>Veredito</b><br>Causa <b>não confirmada</b> → o modelo trata como ruído.</div>
      </div>""",
        "Achamos um pico estranho em 2016. Investigamos, não achamos a causa nos dados, então decidimos não "
        "ensinar isso ao modelo. É honesto dizer que não sabemos.")

    # ------------------------------------------------ capítulo 6: prever
    add(5, "Regra de ouro: o modelo só vê o passado", f"""
      <div class="linha-tempo">
        {"".join(f'<div class="lt-linha frag"><span class="lt-rot">{rot}</span><span class="lt treino" style="flex:{a}">{tr}</span>'
                 f'<span class="lt {cls}" style="flex:12">{nome}</span><span class="lt vazio" style="flex:{68 - a - 12}"></span></div>'
                 for rot, a, tr, cls, nome in [
                     ("Escolha 1", 20, "treino até ago/14", "valid", "validação 1"),
                     ("Escolha 2", 32, "treino até ago/15", "valid", "validação 2"),
                     ("Checagem", 44, "treino até ago/16", "check", "ano que ninguém viu"),
                     ("Previsão", 56, "treino com tudo, até ago/17", "futuro", "set/17 → ago/18")])}
        <div class="lt-eixo">{"".join(f'<span style="left:{k * 12 / 68 * 100:.2f}%">{2013 + k}</span>' for k in range(6))}</div>
      </div>
      <div class="duas compacta">
        <div class="frag"><h3>Sem embaralhar datas</h3><p><b>Dois anos</b> de validação escolhem o modelo. A checagem é um ano que <b>nem o modelo nem a escolha</b> viram.</p></div>
        <div class="frag"><h3>Um modelo por distância</h3><p>O modelo de "daqui a 3 meses" aprende só isso. Os erros não se acumulam.</p></div>
      </div>""",
        "Explicar como uma prova: estudamos com o passado, fazemos dois simulados (validação) para escolher o modelo "
        "e uma prova final (checagem) que ninguém viu antes. Só depois prevemos o futuro de verdade.")

    add(5, "O que o modelo sabe no momento da previsão", f"""
      <div class="tres">
        <div class="saber anim" {d(0)}><div class="saber-ico">⏪</div><h3>Passado recente</h3>
          <ul><li>Venda do último mês</li><li>Média de 3 e de 12 meses</li><li>Há quantos meses está parado</li></ul></div>
        <div class="saber anim" {d(1)}><div class="saber-ico">🗓️</div><h3>A época</h3>
          <ul><li>O mesmo mês 1 e 2 anos antes</li><li>Crescimento do último ano</li><li>Mês que está sendo previsto</li></ul></div>
        <div class="saber anim" {d(2)}><div class="saber-ico">🏷️</div><h3>Contexto</h3>
          <ul><li>Promoção do mesmo mês no ano anterior</li><li>Feriados e eventos do mês</li><li>Família, classe, perecível</li></ul></div>
      </div>
      <div class="faixa frag">Tudo calculado <b>só com dados até a data da previsão</b>. Usar o futuro seria "cola".</div>""",
        "As características em três grupos. O importante: nada do futuro entra. A promoção futura, por exemplo, "
        "é aproximada pela do mesmo mês do ano anterior.")

    add(5, "Os competidores", f"""
      <div class="duelo">
        <div class="lado anim" {d(0)}><div class="lado-tit az">Regras simples</div>
          <div class="item frag">Mesmo mês do ano anterior</div><div class="item frag">Média dos últimos 3 meses</div>
          <div class="item frag">Média dos últimos 12 meses</div><div class="item frag">Nível × época da família</div>
          <div class="item frag">Média: ano anterior + 12 meses</div></div>
        <div class="vs anim" {d(1)}>VS</div>
        <div class="lado anim" {d(2)}><div class="lado-tit amb">Machine learning</div>
          <div class="item frag">Gradient boosting (Poisson)</div><div class="item frag">Floresta aleatória</div>
          <div class="item frag">Floresta em proporção</div><div class="item frag">Ridge em log</div>
          <div class="item frag">Média boosting + floresta</div></div>
      </div>
      <div class="metricas frag"><div><b>WAPE</b> = quanto do volume eu errei</div><div><b>Viés</b> = sobra (+) ou falta (−) de estoque</div></div>""",
        "Colocamos regras simples contra modelos de machine learning. O ML só vale a pena se ganhar das regras. "
        "Duas métricas: WAPE, o erro em proporção do volume, e viés, se a previsão sobra ou falta.")

    add(5, "Como escolher sem trapacear", f"""
      <div class="funil-regras">
        {"".join(f'<div class="r-passo frag"><div class="r-n">R{i + 1}</div><div>{t}</div></div>' for i, t in enumerate([
            "Encontrar a <b>melhor regra simples</b>",
            "Descartar modelos com viés maior que <b>±10%</b>",
            "Ficar só com os que <b>ganham</b> da melhor regra",
            "Empate (&lt; 0,5 ponto)? Fica o <b>mais simples</b>"]))}
      </div>
      <div class="faixa frag">As regras estão escritas no código (<code>treinamento.py · aplicar_regras()</code>) e valem para cada distância de 1 a 12 meses.</div>""",
        "A escolha não foi no olho. Quatro regras escritas antes de ver o resultado, aplicadas para cada distância. "
        "Se ninguém ganha da regra simples, a regra simples é escolhida.")

    res = ler_json("resumo_graficos.json", GRA)
    if res:
        val = res["validacao_por_h"]
        regra_ganha = sum(1 for l in val if l["escolhido"] == l["regra_nome"])
        corpo = f"""<div class="duas larga-esq">
          <div class="anim" {d(0)}>{grafico_duelo(val)}
            <div class="leg-graf"><span><i style="background:{AZUL}"></i>melhor regra simples</span><span><i style="background:{AMBAR}"></i>melhor ML</span><span>✓ escolhido</span></div></div>
          <div><div class="placar anim" {d(1)}><div><span class="az">{regra_ganha}</span>regras</div><div class="x">×</div><div><span class="amb">{len(val) - regra_ganha}</span>ML</div></div>
            <div class="frag"><h3>Por quê?</h3><p>Com ~4 anos, cada produto tem só <b>3 a 4 dezembros</b> para aprender: pouco para um modelo,
            suficiente para "repetir o ano passado".</p></div>
            <div class="regra frag">Se a regra simples ganha, ela é escolhida — <b>isso é resultado, não falha.</b></div></div>
        </div>"""
    else:
        corpo = pendente("validação por distância", "python3 graficos_modelo.py")
    add(5, "Resultado: o simples venceu", corpo,
        "Para cada distância, a barra azul é a melhor regra e a laranja o melhor ML. As regras erram menos em quase todas. "
        "O modelo final usa o vencedor de cada distância.")

    # ------------------------------------------------ capítulo 7: checar
    chk = ler_json("checagem.json")
    if chk:
        m = chk["metricas"]["todos"]
        mod, riv = chk["modelo"], chk["rival"]
        wf = sorted(chk["wape_familia_mes"].items(), key=lambda kv: kv[1])
        topo_w = max(v for _, v in wf) * 1.05
        ranking = "".join(
            f'<div class="rk{" rk-eu" if n == mod else ""}"><span class="rk-nome">{esc(NOMES.get(n, n))}{" ← escolhido" if n == mod else ""}</span>'
            f'<span class="rk-barra"><i style="width:{v / topo_w * 100:.1f}%"></i></span><span class="rk-v">{pct(v)}</span></div>'
            for n, v in wf)
        selo = '<div class="selo ok">APROVADO</div>' if chk["aprovado"] else '<div class="selo nok">REPROVADO</div>'
        corpo = f"""<div class="checagem">
          <div class="anim" {d(0)}>{selo}<p class="sub-selo">Treinado até {chk['fim_treino']} e comparado com o real dos 12 meses seguintes.</p></div>
          <div class="kpis tres-k">
            <div class="kpi claro anim" {d(1)}><div class="v">{contar(m[mod]['wape_familia_mes'] * 100, 1, "%")}</div><div class="r">erro por família × mês</div></div>
            <div class="kpi claro anim" {d(2)}><div class="v">{contar(m[mod]['vies'] * 100, 1, "%")}</div><div class="r">viés (um pouco de falta)</div></div>
            <div class="kpi claro anim" {d(3)}><div class="v">{contar(m[riv]['wape_familia_mes'] * 100, 1, "%")}</div><div class="r">melhor regra rival na checagem</div></div>
          </div>
          <div class="ranking frag">{ranking}</div>
          <div class="faixa frag"><b>Empate técnico</b> com a melhor regra (diferença &lt; 0,5 ponto). A rival "{esc(NOMES.get(riv, riv))}"
            perdeu na validação — trocar agora seria <b>escolher olhando a prova</b>.</div></div>"""
    else:
        corpo = pendente("checagem (real × previsto em set/2016 a ago/2017)")
    add(6, "A prova final: o modelo acertou?", corpo,
        "A prova final. O modelo nunca viu esse ano. Errou 6,6% no nível família por mês, empatado com a melhor regra. "
        "Não trocamos de modelo depois de ver a prova, isso seria trapaça.")

    if (MOD / "checagem_real_x_previsto_cerveja.csv").exists():
        c = pd.read_csv(MOD / "checagem_real_x_previsto_cerveja.csv", index_col=0)
        rot = [MESES[int(x[5:]) - 1] + ("/" + x[2:4] if x[5:] in ("09", "01") else "") for x in c.index]
        idx_dez = list(c.index).index(next(x for x in c.index if x.endswith("-12")))
        g = grafico_linhas([("real", c.real.tolist(), TINTA, 5, False), ("previsto", c.previsto.tolist(), AMBAR, 4, True)],
                           rot, w=1000, h=380, fmt=lambda v: f"{v / 1000:.0f} mil",
                           notas=[(idx_dez, c.real.iloc[idx_dez], f"dez: erro {c['erro_%'].iloc[idx_dez]:+.1f}%".replace(".", ","))])
        tot = c.previsto.sum() / c.real.sum() - 1
        corpo = f"""<div class="graf-grande anim" {d(0)}>{g}</div>
          <p class="legenda anim" {d(3)}>O pico de <b>dezembro</b> foi previsto. No ano todo, a previsão ficou <b>{pct(tot, 1, True)}</b> do real.
          Agosto/2017 é baixo porque a base termina no dia 15.</p>"""
    else:
        corpo = pendente("tabela real × previsto da cerveja")
    add(6, "Cerveja: previsto × real", corpo,
        "De volta à cerveja. Linha escura é o que aconteceu, a tracejada é o que previmos um ano antes. "
        "O pico de dezembro foi pego; os meses comuns ficaram um pouco acima.")

    if res:
        faixas = res["volume_por_faixa_de_erro"]
        cores = [VERDE, "#8cc9a0", AMBAR, CORAL]
        segs = "".join(f'<div class="seg" style="flex:{v};background:{c};--d:{0.3 + i * 0.25:.2f}s"><b>{pct(v, 0)}</b><span>{esc(k)}</span></div>'
                       for i, ((k, v), c) in enumerate(zip(faixas.items(), cores)))
        corpo = f"""<div class="anim" {d(0)}><h3>Quanto do volume tem cada tamanho de erro (produto a produto, no ano)</h3>
            <div class="empilhada">{segs}</div></div>
          <div class="tres compacta">
            <div class="frag mini"><div class="mini-v bom">{pct(faixas['até 10%'] + faixas['10–20%'], 0)}</div>do volume com erro de até 20%</div>
            <div class="frag mini"><div class="mini-v ruim">{pct(faixas['mais de 50%'], 0)}</div>com erro &gt; 50%: produtos pequenos ou saindo de linha</div>
            <div class="frag mini"><div class="mini-v">{pct(chk['frac_volume_lancamentos'], 0) if chk else '–'}</div>é de lançamentos que o modelo não conhecia</div>
          </div>
          <div class="faixa frag"><b>Uso recomendado:</b> planejar por <b>família × mês</b> com ~10% de estoque de segurança; por produto, como ponto de partida.</div>"""
    else:
        corpo = pendente("erro por produto", "python3 graficos_modelo.py")
    add(6, "Dá para usar no estoque?", corpo,
        "Traduzindo o erro para a prática: quase metade do volume tem erro de até 10%. Os erros grandes são de produtos "
        "pequenos. Recomendação: planejar por família e mês, com uma margem de segurança de 10%.")

    if (MOD / "previsao_familias_12m.csv").exists():
        p = pd.read_csv(MOD / "previsao_familias_12m.csv")
        cv = p[p.family == CERVEJA].set_index("mes").previsao_mes
        rot = [MESES[int(x[5:]) - 1] for x in cv.index]
        cores = [AMBAR if x.endswith("-12") else CINZA for x in cv.index]
        vals = [f"{v / 1000:.0f} mil" if x.endswith("-12") else "" for x, v in cv.items()]
        g = grafico_barras(rot, cv.tolist(), cores, w=1000, h=360, rot_valor=vals)
        corpo = f"""<div class="duas larga-esq">
          <div class="anim" {d(0)}>{g}</div>
          <div><div class="kpi claro anim" {d(1)}><div class="v">{contar(cv.sum() / 1e6, 2, " mi")}</div><div class="r">unidades de cerveja previstas<br>set/2017 → ago/2018</div></div>
            <div class="kpi claro anim" {d(2)}><div class="v">{MESES[int(cv.idxmax()[5:]) - 1]}/{cv.idxmax()[2:4]}</div><div class="r">o mês de pico ({num(cv.max())} unidades)</div></div>
            <p class="nota anim" {d(3)}>A previsão sai para <b>todos</b> os ~4 mil produtos e 33 famílias; a cerveja é o destaque. No dashboard (<code>python3 app.py</code>) dá para filtrar qualquer um.</p></div>
        </div>"""
    else:
        corpo = pendente("previsão de set/2017 a ago/2018")
    add(6, "A previsão: os próximos 12 meses", corpo,
        "E finalmente o produto final: a previsão de setembro de 2017 a agosto de 2018. Dezembro de novo como pico. "
        "Tudo isso está no dashboard, por família e por produto.")

    # ------------------------------------------------ capítulo 8: lições
    erros = [
        ("Meses vazios viraram venda zero", "dezembro da cerveja −48%", "buracos viram \"sem dado\""),
        ("Uma escolha só para todas as distâncias", "reprovada na checagem", "um vencedor por distância"),
        ("Produtos parados \"voltavam\" a vender", "abril/2018 inflado", "característica \"meses sem venda\""),
        ("Teste rápido usava o real sem querer", "parecia 8,1%, era 9,9%", "só vale a rodada oficial"),
        ("Escolher olhando a prova", "vazamento na 1ª versão", "validação separada da checagem"),
    ]
    linhas = "".join(f'<div class="erro-l frag"><div class="e-prob">{esc(a)}</div><div class="e-seta">→</div>'
                     f'<div class="e-efeito">{esc(b)}</div><div class="e-seta">→</div><div class="e-fix">{esc(c)}</div></div>'
                     for a, b, c in erros)
    add(7, "O que deu errado — e como corrigimos", f"""
      <div class="erros"><div class="erro-cab anim" {d(0)}><span>Problema</span><span></span><span>Sintoma</span><span></span><span>Correção</span></div>{linhas}</div>
      <p class="nota frag">Lista completa (11 itens) no apêndice.</p>""",
        "Os cinco erros principais, cada um com o sintoma que nos alertou e a correção. "
        "O padrão: sempre desconfiar quando o resultado parece bom demais ou ruim demais.")

    add(7, "Conclusões", f"""
      <div class="duas">
        <div class="anim" {d(0)}><h3 class="bom grande-h">✓ O que deu certo</h3>
          <div class="item-c frag">Trocar de base: com datas reais, a <b>época</b> aparece</div>
          <div class="item-c frag">125 mi de linhas numa máquina comum</div>
          <div class="item-c frag">Escolha por regras escritas + checagem honesta</div>
          <div class="item-c frag">Erro de ~<b>6,6%</b> por família × mês num ano nunca visto</div></div>
        <div class="anim" {d(1)}><h3 class="grande-h">→ Próximos passos</h3>
          <div class="item-c prox frag">Previsão por loja ou cidade</div>
          <div class="item-c prox frag">Calendário de feriados de 2018 conferido</div>
          <div class="item-c prox frag">Investigar o pico de jun–ago/2016</div>
          <div class="item-c prox frag">Faixa de incerteza para o estoque de segurança</div></div>
      </div>""",
        "Fechar com o que funcionou e o que faríamos com mais tempo. A mensagem final: um modelo simples, bem testado, "
        "é melhor que um complexo que ninguém consegue checar.")

    add(None, "", f"""
      <div class="final">
        <div class="anim" {d(0)}><h1>Obrigado!</h1><p class="capa-sub">Perguntas?</p></div>
        <div class="fim-links anim" {d(1)}>
          <div><b>Dashboard</b><code>python3 app.py</code></div>
          <div><b>Verificação</b><code>notebooks/verificacao_modelo.ipynb</code></div>
          <div><b>Rodar tudo</b><code>python3 main.py</code></div></div>
      </div>""", "Abrir para perguntas. Se der tempo, mostrar o dashboard ao vivo.", "slide-capa")

    # ------------------------------------------------ apêndice
    add("ap", "Apêndice · Todos os erros da fase 2", """
      <table class="tab"><thead><tr><th>Problema</th><th>Causa</th><th>Correção</th></tr></thead><tbody>
      <tr><td>1ª rodada: a "média de 3 meses" ganhou de tudo; dezembro da cerveja <b>−48%</b></td><td>Meses sem registro lidos como venda zero</td><td>Buracos viram NaN; baseline sazonal; validação em 2 anos</td></tr>
      <tr><td>2ª rodada: "média de 3 meses" <b>reprovada</b> na checagem</td><td>Uma escolha só: ótima a 1–3 meses, péssima para dezembro a 4 meses</td><td><b>Escolha por distância h</b></td></tr>
      <tr><td>Floresta de h=8 previa venda de produtos parados</td><td>Nada dizia há quanto tempo o produto não vendia</td><td>Característica <b>meses sem venda</b></td></tr>
      <tr><td>"Média ano anterior + 12 meses" parecia ganhar sempre</td><td>Comparada só com 2 regras</td><td>Entrou como candidata: <b>não foi escolhida</b></td></tr>
      <tr><td>ML perdia para regras simples em quase todo h</td><td>Aprendia o volume (0,1 a 5.000/dia)</td><td><b>Floresta em proporção</b>: não foi escolhida</td></tr>
      <tr><td>Treinar ou escolher <b>por família</b></td><td>72 escolhas com 2 anos de validação = sorte</td><td>Testado: 7,3% e 6,8%, piores que 6,6%</td></tr>
      <tr><td>Experimento: floresta em proporção ganhava em h=8</td><td>O teste usava o <b>real</b> para converter por dia → mês</td><td>Rodada oficial: 9,9%, não escolhida</td></tr>
      <tr><td>Ridge com viés de <b>+169%</b></td><td>Promoção padronizada virava 36 desvios-padrão</td><td>Promoção na escala 0–1</td></tr>
      <tr><td>Ridge ainda com ~+57%</td><td>Voltar do log infla a soma (Jensen)</td><td>Mantida; a regra R2 elimina</td></tr>
      <tr><td>"Crescimento" de 1.000×</td><td>Produto que quase não vendia passou a vender</td><td>Limitado a 0–5</td></tr>
      <tr><td>Escolher o modelo pelo teste</td><td>1ª versão olhava o ano de teste</td><td>Validação separada + checagem só do escolhido</td></tr>
      </tbody></table>""", "Usar só se perguntarem.")

    add("ap", "Apêndice · Como ler 125 milhões de linhas", f"""
      <div class="duas larga-esq"><div>{codigo('''
leitor = pd.read_csv(origem / "train.csv",
    usecols=["date", "item_nbr", "unit_sales", "onpromotion"],
    dtype={"item_nbr": "int32", "unit_sales": "float32", ...},
    chunksize=5_000_000)              # 5 milhões de linhas por vez
for parte in leitor:
    ag, d = _agregar_parte(parte)     # resume para (mês, produto)
    partes.append(ag)                 # e descarta a parte bruta
prod = pd.concat(partes).groupby(["mes", "item_nbr"]).sum()''')}<p class="nota">pipeline.py · preparar()</p></div>
      <div>{codigo('''
F = vendas por dia de cada família x mês
med = mediana móvel de 13 meses
buraco = F < 0.5 * med
M[produtos da família, mês] = NaN   # "sem dado"''')}<p class="nota">pipeline.py · Dados._marcar_buracos()</p></div></div>""",
        "Usar só se perguntarem sobre o código.")

    add("ap", "Apêndice · Regras de escolha e como rodar", f"""
      <div class="duas"><div>{codigo('''
melhor_base = baselines com menor WAPE família × mês        # R1
ok      = [m for m in modelos if abs(viés) <= 10%]          # R2
ganham  = [m for m in ok if WAPE < WAPE(melhor_base)]       # R3
escolhido = melhor_base if not ganham else \\
            o mais simples a < 0,5 ponto do menor WAPE      # R4''')}<p class="nota">treinamento.py · aplicar_regras()</p>
        <h3>Por que não PR-AUC aqui?</h3><p>PR-AUC avalia Sim/Não (modelo A do Instacart). Aqui prevemos <b>quantas unidades</b> → erro em volume (WAPE e viés).</p></div>
      <div>{codigo('''
python3 baixar_favorita.py         # baixa a base (Kaggle)
python3 main.py --etapas preparar  # train.csv -> produto × mês
python3 analisar_favorita.py       # gráficos de sazonalidade
python3 main.py                    # escolher + checar + prever
python3 app.py                     # dashboard
python3 slides/gerar_slides.py     # estes slides''')}</div></div>""",
        "Usar só se perguntarem.")
    return s


# ---------------------------------------------------------------- HTML
CSS = """
:root{--tinta:#14213d;--azul:#3a5a8c;--ambar:#f2a541;--verde:#2a9d8f;--coral:#e76f51;--papel:#fbf8f2;--creme:#f3ede1;
--suave:#6b7385;--borda:#e4dccb;--W:1600px;--H:900px}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:#0e1628;overflow:hidden;
font-family:"Avenir Next","Segoe UI",system-ui,-apple-system,sans-serif;color:var(--tinta)}
.palco{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
.deck{position:relative;width:var(--W);height:var(--H);transform:scale(var(--s,1));flex:none}
.slide{position:absolute;inset:0;background:var(--papel);border-radius:14px;overflow:hidden;display:flex;flex-direction:column;
font-size:27px;opacity:0;visibility:hidden;transform:translateX(40px);transition:opacity .45s ease,transform .45s ease,visibility 0s .45s}
.slide.antes{transform:translateX(-40px)}
.slide.ativo{opacity:1;visibility:visible;transform:none;transition:opacity .45s ease,transform .45s ease}
.topo{padding:44px 72px 0;display:flex;flex-direction:column;gap:6px}
.cap{font-size:.62em;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:var(--ambar)}
.topo h2{margin:0;font-size:1.9em;font-weight:800;letter-spacing:-.02em;line-height:1.1}
.corpo{flex:1;padding:28px 72px 74px;display:flex;flex-direction:column;gap:22px;min-height:0}
.rodape{position:absolute;left:72px;right:72px;bottom:24px;display:flex;align-items:center;gap:10px;font-size:.5em;color:var(--suave)}
.trilha{display:flex;gap:6px;flex:1}.trilha span{flex:1;padding-top:8px;border-top:4px solid var(--borda);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.trilha span.feito{border-color:var(--tinta);color:var(--tinta)}.trilha span.agora{border-color:var(--ambar);color:var(--tinta);font-weight:700}
.num-sl{margin-left:18px;padding-top:12px}
h3{margin:0 0 .3em;font-size:1em;color:var(--azul)}p{margin:.2em 0 .5em;line-height:1.4}ul{margin:.2em 0;padding-left:1.1em}li{margin:.25em 0;line-height:1.35}
code{background:var(--creme);padding:.05em .35em;border-radius:5px;font-size:.85em;font-family:Menlo,Consolas,monospace}
b{font-weight:700}.bom{color:var(--verde)}.ruim{color:var(--coral)}.az{color:var(--azul)}.amb{color:#d98a2b}
.nota{font-size:.72em;color:var(--suave)}.legenda{font-size:.8em;color:var(--suave);text-align:center;margin:0}
.duas{display:grid;grid-template-columns:1fr 1fr;gap:56px;align-items:start}.larga-esq{grid-template-columns:1.35fr 1fr}
.tres{display:grid;grid-template-columns:repeat(3,1fr);gap:28px}.compacta{gap:24px}
.grade4{display:grid;grid-template-columns:repeat(4,1fr);gap:22px}
.faixa{margin-top:auto;background:var(--tinta);color:#fff;padding:20px 28px;border-radius:12px;font-size:.9em}
.faixa b{color:var(--ambar)}.faixa code{background:#26345a;color:#fff}
.regra{background:#fff4e2;border-left:6px solid var(--ambar);padding:14px 20px;border-radius:8px;font-size:.88em;margin-top:12px}
.chip{padding:.05em .5em;border-radius:6px;color:#fff;font-weight:700;font-size:.85em}.chip.amb{background:var(--ambar)}.chip.az{background:var(--azul)}
/* animações de entrada */
.anim{opacity:0;transform:translateY(22px)}
.ativo .anim{animation:entra .7s cubic-bezier(.2,.7,.2,1) forwards;animation-delay:var(--d,0s)}
@keyframes entra{to{opacity:1;transform:none}}
.frag{opacity:0;transform:translateY(14px);transition:opacity .45s ease,transform .45s ease}.frag.vis{opacity:1;transform:none}
/* capa */
.slide-capa{background:radial-gradient(circle at 80% 20%,#24365e 0%,#14213d 60%);color:#fff}
.slide-capa .corpo{padding:0 96px}
.capa{flex:1;display:grid;grid-template-columns:1.15fr 1fr;align-items:center;gap:60px}
.capa-tag{color:var(--ambar);text-transform:uppercase;letter-spacing:.2em;font-weight:700;font-size:.7em}
.capa h1,.final h1{font-size:4.4em;line-height:.95;margin:.2em 0 .25em;letter-spacing:-.03em;font-weight:800}.capa h1 em{color:var(--ambar);font-style:normal}
.capa-sub{font-size:1.25em;margin:0 0 1em;opacity:.95}.capa-desc{opacity:.75;border-left:5px solid var(--ambar);padding-left:20px;font-size:.85em}
.capa-graf{height:520px;display:flex;flex-direction:column}
.capa-barras{flex:1;display:flex;align-items:flex-end;gap:12px;border-bottom:3px solid #ffffff44}
.capa-barras span{flex:1;height:var(--h);background:#ffffff2e;border-radius:8px 8px 0 0;transform-origin:bottom;transform:scaleY(0)}
.capa-barras span:last-child{background:var(--ambar)}
.ativo .capa-barras span{animation:cresce 1s cubic-bezier(.2,.8,.2,1) forwards;animation-delay:var(--d)}
@keyframes cresce{to{transform:scaleY(1)}}
.capa-leg{display:flex;justify-content:space-between;font-size:.6em;opacity:.7;padding-top:10px}
/* pergunta */
.pergunta{display:flex;align-items:center;gap:22px;flex:1}
.perg-card{flex:1;background:#fff;border:2px solid var(--borda);border-radius:20px;padding:34px 30px;text-align:center;min-height:300px}
.perg-card.destaque{background:var(--tinta);color:#fff;border-color:var(--tinta)}.perg-card.destaque h3{color:var(--ambar)}
.perg-ico{font-size:2.6em;margin-bottom:14px}.perg-card h3{font-size:1.4em}.perg-mais{font-size:2.2em;font-weight:800;color:var(--ambar)}
/* jornada */
.jornada{flex:1;display:grid;grid-template-columns:repeat(7,1fr);gap:14px;align-items:center;position:relative}
.jornada::before{content:"";position:absolute;left:4%;right:4%;top:50%;height:4px;background:var(--borda)}
.passo{position:relative;background:#fff;border:2px solid var(--borda);border-radius:18px;padding:26px 12px;text-align:center;display:flex;flex-direction:column;gap:6px;font-size:.82em}
.passo:nth-child(even){transform:translateY(60px)}.ativo .passo:nth-child(even).anim{animation-name:entra2}
@keyframes entra2{from{opacity:0;transform:translateY(82px)}to{opacity:1;transform:translateY(60px)}}
.passo-n{position:absolute;top:-18px;left:50%;margin-left:-18px;width:36px;height:36px;border-radius:50%;background:var(--ambar);color:var(--tinta);font-weight:800;line-height:36px;font-size:.85em}
.passo-ico{font-size:1.8em}.passo span{color:var(--suave);font-size:.85em}
/* resultados instacart */
.res-card{background:#fff;border:2px solid var(--borda);border-radius:18px;padding:28px;display:flex;flex-direction:column;gap:8px}
.res-tag{font-size:.6em;text-transform:uppercase;letter-spacing:.14em;font-weight:700;color:var(--suave)}
.res-num{font-size:2.5em;font-weight:800;letter-spacing:-.02em;margin-top:auto}.res-leg{font-size:.65em;color:var(--suave)}
.grande-frase{font-size:1.7em;font-weight:800;line-height:1.15;margin-bottom:18px}.grande-frase b{color:var(--coral)}
.riscado{text-decoration:line-through;text-decoration-color:var(--coral);text-decoration-thickness:6px}
.lista-x{list-style:none;padding:0}.lista-x li{padding-left:36px;position:relative;font-size:.85em}.lista-x li::before{content:"✕";position:absolute;left:0;color:var(--coral);font-weight:800}
.licao{background:#fff;border-left:6px solid var(--coral);padding:14px 18px;border-radius:8px;margin:10px 0;font-size:.8em}
/* kpis */
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:22px}.tres-k{grid-template-columns:repeat(3,1fr)}
.kpi{background:var(--tinta);color:#fff;border-radius:18px;padding:28px 24px}.kpi .v{font-size:2.2em;font-weight:800;color:var(--ambar);letter-spacing:-.02em}
.kpi .r{font-size:.7em;opacity:.85}.kpi.claro{background:#fff;border:2px solid var(--borda);color:var(--tinta);margin-bottom:18px}.kpi.claro .v{color:var(--tinta)}
.porque{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:10px}.porque div{font-size:.9em}
.ok-ico{display:inline-block;width:40px;height:40px;line-height:40px;text-align:center;border-radius:50%;background:var(--verde);color:#fff;font-weight:800;margin-right:12px}
/* funil */
.funil{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px}
.funil-et{background:var(--tinta);color:#fff;border-radius:16px;padding:18px 30px;text-align:center;width:100%;font-size:.78em}
.funil-et.meio{width:72%;background:var(--azul)}.funil-et.fim{width:46%;background:var(--ambar);color:var(--tinta)}
.funil-v{font-size:2.2em;font-weight:800;letter-spacing:-.02em}.funil-seta{color:var(--suave);font-size:.75em}
.cartao{background:#fff;border:2px solid var(--borda);border-radius:18px;padding:26px 22px}.cartao p{font-size:.78em}.c-ico{font-size:1.8em;margin-bottom:8px}
/* gráficos */
.graf{width:100%;height:auto;display:block;overflow:visible}.graf-grande{flex:1;min-height:0;display:flex;justify-content:center}.graf-grande .graf{max-height:100%}
.graf .grade{stroke:#e7e0d2;stroke-width:1.5}.graf .eixo{fill:var(--suave);font-size:17px}
.graf .traco{stroke-dasharray:1;stroke-dashoffset:1}.graf .traco.tracejado{stroke-dasharray:none;stroke-dashoffset:0;opacity:0}
.ativo .graf .traco{animation:traca 1.6s ease forwards;animation-delay:var(--d)}.ativo .graf .traco.tracejado{animation:aparece 1.2s ease forwards;animation-delay:var(--d)}
@keyframes traca{to{stroke-dashoffset:0}}@keyframes aparece{to{opacity:1}}
.graf .rot-serie{font-size:20px;font-weight:800;opacity:0}.ativo .graf .rot-serie,.ativo .graf .val-barra,.ativo .graf .check,.ativo .graf .nota-graf{animation:aparece .6s ease forwards;animation-delay:var(--d)}
.graf .nota-graf{opacity:0}.graf .nota-graf circle{fill:none;stroke:var(--coral);stroke-width:4}.graf .nota-graf text{fill:var(--coral);font-weight:800;font-size:22px}
.graf .barra-g{transform-box:fill-box;transform-origin:bottom;transform:scaleY(0)}.ativo .graf .barra-g{animation:cresce .9s cubic-bezier(.2,.8,.2,1) forwards;animation-delay:var(--d)}
.graf .val-barra{font-size:20px;font-weight:800;fill:var(--tinta);opacity:0}.graf .check{font-size:22px;font-weight:800;fill:var(--verde);opacity:0}
.leg-graf{display:flex;gap:26px;font-size:.62em;color:var(--suave);justify-content:center;margin-top:6px}.leg-graf i{display:inline-block;width:16px;height:16px;border-radius:4px;margin-right:6px;vertical-align:-2px}
/* mapa de calor */
.mapa-calor{display:grid;grid-template-columns:250px repeat(12,1fr);gap:4px;font-size:.55em}
.mc-nome{display:flex;align-items:center;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding-right:8px}
.mc-cel{height:50px;border-radius:5px;display:flex;align-items:center;justify-content:center;font-weight:700;color:var(--tinta);opacity:0;transform:scale(.6)}
.mc-cab{height:24px;background:none;color:var(--suave);opacity:1;transform:none}
.ativo .mc-cel{animation:entra .5s ease forwards;animation-delay:var(--d,0s)}
/* mistério / imagens */
.img-caixa{flex:1;min-height:0;background:#fff;border-radius:14px;padding:12px;border:2px solid var(--borda);display:flex;justify-content:center}.img-caixa img{max-width:100%;max-height:100%;object-fit:contain;display:block}
.pistas{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.pista.conclusao{background:#fff4e2;border-color:var(--ambar)}
.pista{background:#fff;border:2px solid var(--borda);border-radius:12px;padding:14px 18px;font-size:.7em}
/* linha do tempo */
.linha-tempo{display:flex;flex-direction:column;gap:14px;margin:10px 0 26px}
.lt-linha{display:flex;gap:4px;align-items:stretch}.lt-rot{width:170px;font-size:.62em;font-weight:700;display:flex;align-items:center;color:var(--suave)}
.lt{padding:22px 16px;font-size:.68em;border-radius:8px;color:#fff;font-weight:600;white-space:nowrap}
.lt.treino{background:#9aa3b5}.lt.valid{background:var(--azul)}.lt.check{background:var(--verde)}.lt.futuro{background:var(--ambar);color:var(--tinta)}.lt.vazio{background:transparent}
.lt-eixo{position:relative;height:30px;margin-left:174px;font-size:.55em;color:var(--suave);border-top:2px solid var(--borda)}.lt-eixo span{position:absolute;top:6px;transform:translateX(-50%)}.lt-eixo span:first-child{transform:none}
.duas.compacta p{font-size:.9em}
/* saber */
.saber{background:#fff;border:2px solid var(--borda);border-radius:18px;padding:34px 30px;min-height:420px}.saber-ico{font-size:2.6em;margin-bottom:12px}.saber h3{font-size:1.2em}.saber li{font-size:.92em;margin:.5em 0}
/* duelo */
.duelo{display:grid;grid-template-columns:1fr auto 1fr;gap:30px;align-items:start;flex:1}
.lado{display:flex;flex-direction:column;gap:10px}.lado-tit{font-size:1.15em;font-weight:800;margin-bottom:6px}
.lado .item{background:#fff;border:2px solid var(--borda);border-radius:10px;padding:12px 18px;font-size:.78em}
.vs{align-self:center;font-size:2.4em;font-weight:900;color:var(--ambar)}
.metricas{display:grid;grid-template-columns:1fr 1fr;gap:22px}.metricas div{background:var(--creme);border-radius:10px;padding:14px 20px;font-size:.82em}
/* regras */
.funil-regras{display:flex;flex-direction:column;gap:14px;flex:1;justify-content:center}
.r-passo{display:flex;align-items:center;gap:22px;background:#fff;border:2px solid var(--borda);border-radius:14px;padding:16px 24px;font-size:.95em}
.r-passo:nth-child(2){margin-left:50px}.r-passo:nth-child(3){margin-left:100px}.r-passo:nth-child(4){margin-left:150px;border-color:var(--ambar)}
.r-n{width:62px;height:62px;flex:none;border-radius:14px;background:var(--tinta);color:var(--ambar);font-weight:900;display:flex;align-items:center;justify-content:center}
.placar{display:flex;align-items:center;justify-content:center;gap:26px;background:#fff;border:2px solid var(--borda);border-radius:18px;padding:18px;margin-bottom:18px;text-align:center;font-size:.7em;color:var(--suave)}
.placar span{display:block;font-size:3.6em;font-weight:900;line-height:1}.placar .x{font-size:2em;color:var(--borda)}
/* checagem */
.checagem{display:flex;flex-direction:column;gap:22px;flex:1}
.selo{display:inline-block;padding:10px 34px;border-radius:12px;font-weight:900;color:#fff;font-size:1.5em;letter-spacing:.1em;transform:rotate(-3deg);border:4px solid #ffffff88}
.selo.ok{background:var(--verde)}.selo.nok{background:var(--coral)}.sub-selo{display:inline-block;margin-left:24px;color:var(--suave);font-size:.8em}
.ativo .selo{animation:carimbo .6s cubic-bezier(.3,1.6,.5,1) both;animation-delay:.4s}
@keyframes carimbo{from{transform:scale(2.4) rotate(-12deg);opacity:0}to{transform:rotate(-3deg);opacity:1}}
.ranking{display:flex;flex-direction:column;gap:8px}
.rk{display:grid;grid-template-columns:440px 1fr 90px;align-items:center;gap:16px;font-size:.74em}
.rk-barra{height:28px;background:var(--creme);border-radius:6px;overflow:hidden}.rk-barra i{display:block;height:100%;background:#9aa3b5;border-radius:6px}
.rk-eu{font-weight:800}.rk-eu .rk-barra i{background:var(--ambar)}.rk-v{text-align:right;font-weight:700}
.frag.vis .rk-barra i{animation:estica .8s cubic-bezier(.2,.8,.2,1) both;transform-origin:left}
/* empilhada */
.empilhada{display:flex;height:120px;border-radius:14px;overflow:hidden;gap:3px;margin-top:10px}
.seg{display:flex;flex-direction:column;justify-content:center;padding:0 18px;color:#fff;transform-origin:left;transform:scaleX(0);min-width:0}
.seg b{font-size:1.4em}.seg span{font-size:.55em;white-space:nowrap}
.ativo .seg{animation:estica .8s cubic-bezier(.2,.8,.2,1) forwards;animation-delay:var(--d)}@keyframes estica{to{transform:scaleX(1)}}
.mini{background:#fff;border:2px solid var(--borda);border-radius:14px;padding:20px;font-size:.72em}.mini-v{font-size:2.6em;font-weight:900;color:var(--tinta);line-height:1.1}
/* erros */
.erros{display:flex;flex-direction:column;gap:16px;flex:1;justify-content:center}
.erro-cab,.erro-l{display:grid;grid-template-columns:1.3fr 40px 1fr 40px 1.1fr;align-items:center;gap:8px}
.erro-cab{font-size:.55em;text-transform:uppercase;letter-spacing:.14em;color:var(--suave);font-weight:700}
.erro-l>div{padding:20px 22px;border-radius:12px;font-size:.8em}.e-prob{background:#fff;border:2px solid var(--borda);font-weight:700}
.e-efeito{background:#fde8e2;color:#a8432a}.e-fix{background:#dff1ee;color:#1d6f65;font-weight:700}.erro-l>.e-seta{padding:0;text-align:center;color:var(--suave);font-size:1em}
.item-c{background:#fff;border:2px solid var(--borda);border-left:8px solid var(--verde);border-radius:12px;padding:24px 26px;margin:16px 0;font-size:.95em}
.item-c.prox{border-left-color:var(--ambar)}
.grande-h{font-size:1.3em}
/* fim */
.final{flex:1;display:flex;flex-direction:column;justify-content:center;gap:40px}
.fim-links{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}.fim-links div{background:#ffffff14;border-radius:14px;padding:20px;display:flex;flex-direction:column;gap:8px;font-size:.8em}
.fim-links code{background:#ffffff22;color:#fff}
/* apêndice */
.tab{border-collapse:collapse;width:100%;font-size:.64em}.tab th,.tab td{border-bottom:1px solid var(--borda);padding:10px 12px;text-align:left;vertical-align:top}
.tab thead th{background:var(--tinta);color:#fff}
.codigo{background:var(--tinta);color:#e6e9ef;padding:20px 24px;border-radius:12px;font-size:.58em;line-height:1.5;margin:0;white-space:pre;overflow:hidden}
.codigo code{background:none;padding:0;color:inherit;font-size:1em}
.pendente{background:#fff4e2;border:2px dashed var(--ambar);padding:24px;border-radius:12px;font-size:.8em}
/* notas do apresentador */
.fala{position:fixed;left:50%;bottom:58px;transform:translateX(-50%);width:min(900px,92vw);background:#fffdf7;color:var(--tinta);
border-radius:12px;padding:16px 22px;font-size:17px;line-height:1.45;box-shadow:0 10px 40px #0008;display:none;border-left:6px solid var(--ambar)}
.fala.on{display:block}.fala b{display:block;font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--suave);margin-bottom:4px}
.barra{position:fixed;bottom:12px;left:50%;transform:translateX(-50%);display:flex;gap:8px;align-items:center;font-size:13px;color:#aab3c5;white-space:nowrap;opacity:.35;transition:opacity .3s}
.barra:hover{opacity:1}.barra button{border:1px solid #33415f;background:#1a2540;color:#fff;border-radius:6px;padding:5px 12px;cursor:pointer;font-size:14px}
/* visão geral */
body.geral{overflow:auto}body.geral .palco{position:static;display:block;padding:30px}
body.geral .deck{transform:none;width:auto;height:auto;display:grid;grid-template-columns:repeat(4,1fr);gap:18px}
body.geral .slide{position:relative;inset:auto;width:var(--W);height:var(--H);zoom:.22;opacity:1;visibility:visible;transform:none;cursor:pointer;transition:none;outline:8px solid transparent}
body.geral .slide.ativo{outline-color:var(--ambar)}body.geral .anim,body.geral .frag{opacity:1;transform:none;animation:none}
@media print{@page{size:16in 9in;margin:0}html,body{background:#fff;overflow:visible;height:auto}.palco{position:static;display:block}
.deck{transform:none;width:auto;height:auto}.slide{position:relative;inset:auto;width:16in;height:9in;opacity:1;visibility:visible;transform:none;border-radius:0;page-break-after:always;font-size:27px;zoom:.96}
.anim,.frag,.seg,.mc-cel,.capa-barras span,.graf .barra-g,.graf .traco,.graf .rot-serie,.graf .val-barra,.graf .check,.graf .nota-graf,.graf .traco.tracejado,.selo{opacity:1!important;transform:none!important;animation:none!important;stroke-dashoffset:0!important}
.passo:nth-child(even){transform:translateY(60px)!important}.selo{transform:rotate(-3deg)!important}.barra,.fala{display:none!important}}
"""

JS = """
const sl=[...document.querySelectorAll('.slide')],deck=document.querySelector('.deck'),fala=document.getElementById('fala');let i=0;
const ajusta=()=>deck.style.setProperty('--s',Math.min(innerWidth/1640,(innerHeight-40)/940));addEventListener('resize',ajusta);ajusta();
const fmt=(v,c)=>v.toLocaleString('pt-BR',{minimumFractionDigits:c,maximumFractionDigits:c});
function conta(s){s.querySelectorAll('.conta').forEach(e=>{const n=+e.dataset.n,c=+e.dataset.c,t0=performance.now()+500,dur=1300;
 const passo=t=>{const p=Math.min(1,Math.max(0,(t-t0)/dur)),k=1-Math.pow(1-p,3);e.textContent=e.dataset.p+fmt(n*k,c)+e.dataset.s;if(p<1)requestAnimationFrame(passo)};requestAnimationFrame(passo)})}
function ir(n,todos){n=Math.max(0,Math.min(sl.length-1,n));const ant=i;i=n;
 sl.forEach((s,k)=>{s.classList.toggle('ativo',k===i);s.classList.toggle('antes',k<i)});
 const s=sl[i];if(ant!==i||todos!==undefined){s.querySelectorAll('.frag').forEach(f=>f.classList.toggle('vis',!!todos));
  s.classList.remove('ativo');void s.offsetWidth;s.classList.add('ativo');conta(s)}
 document.getElementById('cont').textContent=(i+1)+' / '+sl.length;fala.innerHTML='<b>O que falar</b>'+(s.dataset.fala||'');
 try{history.replaceState(null,'','#'+(i+1))}catch(e){}}
function frente(){const f=sl[i].querySelector('.frag:not(.vis)');if(f)f.classList.add('vis');else ir(i+1,false)}
function tras(){const v=[...sl[i].querySelectorAll('.frag.vis')];if(v.length)v.pop().classList.remove('vis');else ir(i-1,true)}
document.addEventListener('keydown',e=>{const k=e.key;
 if(['ArrowRight','PageDown',' ','Enter'].includes(k)){e.preventDefault();frente()}
 else if(['ArrowLeft','PageUp','Backspace'].includes(k)){e.preventDefault();tras()}
 else if(k==='Home')ir(0,false);else if(k==='End')ir(sl.length-1,true);
 else if(k==='n'||k==='N')fala.classList.toggle('on');
 else if(k==='o'||k==='O'||k==='Escape'&&document.body.classList.contains('geral'))document.body.classList.toggle('geral');
 else if(k==='f'||k==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
sl.forEach((s,k)=>s.addEventListener('click',()=>{if(document.body.classList.contains('geral')){document.body.classList.remove('geral');ir(k,false)}else frente()}));
document.getElementById('ant').onclick=tras;document.getElementById('prox').onclick=frente;
document.getElementById('bnota').onclick=()=>fala.classList.toggle('on');document.getElementById('bger').onclick=()=>document.body.classList.toggle('geral');
addEventListener('beforeprint',()=>document.querySelectorAll('.frag').forEach(f=>f.classList.add('vis')));
i=-1;ir((parseInt(location.hash.slice(1))||1)-1,false);
"""


def montar_html():
    lista = slides()
    n = len(lista)
    partes = []
    for k, sd in enumerate(lista, 1):
        topo = rodape = ""
        if sd["titulo"]:
            cap = sd["cap"]
            nome_cap = "Apêndice" if cap == "ap" else f"Capítulo {cap + 1} · {CAPITULOS[cap]}"
            topo = f'<div class="topo"><div class="cap">{nome_cap}</div><h2>{esc(sd["titulo"])}</h2></div>'
            if cap != "ap":
                trilha = "".join(f'<span class="{"agora" if j == cap else "feito" if j < cap else ""}">{esc(c)}</span>'
                                 for j, c in enumerate(CAPITULOS))
            else:
                trilha = "<span>Mercado, lembra? · apêndice</span>"
            rodape = f'<div class="rodape"><div class="trilha">{trilha}</div><span class="num-sl">{k}</span></div>'
        partes.append(f'<section class="slide {sd["classe"]}" data-fala="{esc(sd["fala"])}">{topo}'
                      f'<div class="corpo">{sd["corpo"]}</div>{rodape}</section>')
    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mercado, lembra?</title><style>{CSS}</style></head>
<body><div class="palco"><main class="deck">{''.join(partes)}</main></div>
<div class="fala" id="fala"></div>
<div class="barra"><button id="ant" aria-label="anterior">◀</button><span id="cont"></span><button id="prox" aria-label="próximo">▶</button>
<button id="bnota">N · notas</button><button id="bger">O · visão geral</button><span>F tela cheia · Ctrl+P = PDF</span></div>
<script>{JS}</script></body></html>"""


if __name__ == "__main__":
    SAIDA.write_text(montar_html(), encoding="utf-8")
    faltando = [n for n in ["decisao_modelo.json", "checagem.json", "previsao_familias_12m.csv"] if not (MOD / n).exists()]
    print(f"{len(slides())} slides em {SAIDA}")
    if faltando:
        print("pendente (rode python3 main.py e gere de novo):", ", ".join(faltando))
