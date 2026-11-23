"""Gera slides/apresentacao.html (slides 16:9, estilo PowerPoint) com todo o processo do projeto.

Lê os resultados que existirem em modelos_favorita/ e dados_favorita/agregados/: os slides de resultado
saem com os números reais. Se uma etapa ainda não rodou, o slide mostra "pendente" e o comando a rodar.
As imagens vão embutidas no HTML (um arquivo só, abre em qualquer navegador e funciona offline).

Uso (da pasta do projeto):
    python3 main.py                      # gera os resultados (escolha, checagem, previsão)
    python3 slides/gerar_slides.py       # gera os slides
Navegação: setas / espaço / clique; F = tela cheia; Ctrl+P imprime um slide por página (salvar em PDF).
"""
import base64
import html
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
MOD = RAIZ / "modelos_favorita"
EXP = MOD / "exploracao"
AGG = RAIZ / "dados_favorita" / "agregados"
SAIDA = Path(__file__).resolve().parent / "apresentacao.html"
CERVEJA = "LIQUOR,WINE,BEER"
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
NOMES = {"baseline_mesmo_mes_ano_anterior": "Baseline: mesmo mês do ano anterior",
         "baseline_media_3m": "Baseline: média dos últimos 3 meses",
         "baseline_media_12m": "Baseline: média dos últimos 12 meses",
         "baseline_sazonal_familia": "Baseline: nível 3 meses × época da família",
         "baseline_media_ano_anterior_e_12m": "Baseline: média (mesmo mês ano anterior + 12 meses)",
         "hist_gradient_boosting_poisson": "Gradient boosting (Poisson)",
         "floresta_aleatoria": "Floresta aleatória", "ridge_log": "Ridge em log",
         "floresta_proporcao": "Floresta em proporção (× escala do produto)",
         "media_boosting_floresta": "Média boosting + floresta",
         "escolhido_por_h": "Escolha por distância (vencedor de cada h)"}


# ---------------------------------------------------------------- utilidades
def img(caminho, alt):
    if not caminho.exists():
        return pendente(f"imagem {caminho.name} ainda não gerada")
    b64 = base64.b64encode(caminho.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'


def pendente(o_que, comando="python3 main.py"):
    return (f'<div class="pendente"><b>Pendente:</b> {html.escape(o_que)}.<br>Rode <code>{comando}</code> e depois '
            f'<code>python3 slides/gerar_slides.py</code>.</div>')


def codigo(txt):
    return f'<pre class="codigo"><code>{html.escape(txt.strip())}</code></pre>'


def pct(x, casas=1):
    return f"{x * 100:.{casas}f}%".replace(".", ",")


def num(x):
    return f"{x:,.0f}".replace(",", ".")


def ler_json(nome):
    p = MOD / nome
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tabela(df, destaque=None):
    linhas = []
    for idx, row in df.iterrows():
        cls = ' class="destaque"' if idx == destaque else ""
        linhas.append(f"<tr{cls}><th>{html.escape(str(idx))}</th>" +
                      "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>")
    cab = "<tr><th></th>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"
    return f'<table class="tab"><thead>{cab}</thead><tbody>{"".join(linhas)}</tbody></table>'


# ---------------------------------------------------------------- slides
def slides():
    s = []

    def add(titulo, corpo, secao="", classe=""):
        s.append((titulo, corpo, secao, classe))

    # 1. capa
    add("", """
      <div class="capa">
        <div class="capa-tag">PI-6 · Time 1</div>
        <h1>Mercado, lembra?</h1>
        <p class="capa-sub">Quanto cada produto vai vender — e em que época do ano</p>
        <p class="capa-desc">Da base Instacart (clientes) à Corporación Favorita (produtos):<br>
        o processo completo, com o que deu certo e o que deu errado.</p>
      </div>""", classe="slide-capa")

    # 2. a pergunta
    add("A pergunta do mercado", """
      <div class="duas">
        <div><h3>Para quem</h3><p>Para o <b>mercado</b>, não para o cliente: planejar estoque e entender tendências.</p>
        <h3>O que prever</h3><ul><li><b>Quanto</b> cada produto e cada família vai vender</li>
        <li><b>Em que época</b> do ano: mês a mês, nos próximos 12 meses</li></ul></div>
        <div class="cartao destaque-cartao"><div class="grande">🍺</div><h3>Exemplo em destaque</h3>
        <p>Família <b>LIQUOR, WINE, BEER</b>: dezembro vende cerca de o dobro dos outros meses.</p></div>
      </div>""", "Introdução")

    # 3-4. fase Instacart
    add("Fase 1 · Base Instacart: o que construímos", """
      <table class="tab"><thead><tr><th>Modelo</th><th>Pergunta</th><th>Resultado</th><th>Referência simples</th></tr></thead><tbody>
      <tr><th>A</th><td>O cliente vai recomprar em 30 dias? (Sim/Não)</td><td>PR-AUC <b>0,780</b>; F1 0,709 com limiar da curva PR</td><td>PR-AUC 0,590</td></tr>
      <tr><th>B</th><td>Em quantos dias vai recomprar?</td><td>MAE 21,2 dias (fraco)</td><td>MAE 23,0 dias</td></tr>
      <tr><th>C</th><td>Compras por produto em 1 ano</td><td>WAPE <b>2,5%</b> por departamento</td><td>8,3%</td></tr>
      </tbody></table>
      <p class="nota">Agrupamento de clientes com KMeans (k = 3) usado como característica nos modelos A e B.</p>""",
        "Fase 1 · Instacart")
    add("Fase 1 · O que deu errado — e por que trocamos de base", """
      <div class="duas">
        <div><h3 class="ruim">Limites da base</h3><ul>
          <li><b>Sem datas</b>: só dia da semana, hora e "dias desde o pedido anterior" (máx. 30)</li>
          <li>Nenhum cliente com mais de <b>365 dias</b> de histórico</li>
          <li>Sem quantidade e sem preço</li></ul>
          <p>→ impossível prever <b>época do ano</b>.</p></div>
        <div><h3 class="ruim">Erros que viraram lições</h3><ul>
          <li>Alinhar calendários criou um artefato: o "dia 0" tinha <b>9,7×</b> mais pedidos e inflou a previsão em <b>+18% a +42%</b></li>
          <li>Floresta de regressão sem limite de folhas <b>estourou a memória</b> (15 GB) → usar <code>min_samples_leaf</code></li>
          <li>Rodar treinos em paralelo deixou tudo mais lento → um por vez</li></ul></div>
      </div>
      <div class="faixa">Lição principal: <b>sempre olhar o volume por dia/mês antes de modelar.</b></div>""", "Fase 1 · Instacart")

    # 5. base Favorita
    add("Fase 2 · A base Corporación Favorita", """
      <div class="kpis">
        <div class="kpi"><div class="v">125 mi</div><div class="r">linhas de venda (4,7 GB)</div></div>
        <div class="kpi"><div class="v">4.100</div><div class="r">produtos em 33 famílias</div></div>
        <div class="kpi"><div class="v">54</div><div class="r">lojas no Equador</div></div>
        <div class="kpi"><div class="v">4,6 anos</div><div class="r">jan/2013 a 15/ago/2017</div></div>
      </div>
      <div class="duas"><div><h3>Arquivos usados</h3><ul>
        <li><code>train.csv</code>: data, loja, produto, unidades, promoção</li>
        <li><code>items.csv</code>: família, classe, perecível</li>
        <li><code>holidays_events.csv</code>: feriados e eventos</li></ul></div>
        <div><h3>Por que ela serve</h3><ul><li>Tem <b>datas reais</b> → dá para ver a época do ano</li>
        <li>Tem <b>quantidade</b> (unidades, inclusive por peso)</li>
        <li>Mais de 4 anos → cada mês aparece 4 vezes</li></ul></div></div>""", "Fase 2 · Favorita")

    # 6. pipeline em partes
    add("Pipeline · Ler 125 milhões de linhas em partes", f"""
      <div class="duas larga-esq">
        <div>{codigo('''
leitor = pd.read_csv(origem / "train.csv",
    usecols=["date", "item_nbr", "unit_sales", "onpromotion"],
    dtype={"item_nbr": "int32", "unit_sales": "float32", ...},
    chunksize=5_000_000)              # 5 milhões de linhas por vez
for parte in leitor:
    ag, d = _agregar_parte(parte)     # resume para (mês, produto)
    partes.append(ag)                 # e descarta a parte bruta
prod = pd.concat(partes).groupby(["mes", "item_nbr"]).sum()''')}
        <p class="arquivo">pipeline.py · preparar()</p></div>
        <div><h3>Por que em partes</h3><p>O arquivo inteiro na memória ocuparia bem mais que 4,7 GB. A máquina tem 16 GB.</p>
        <h3>Como</h3><ul><li>Lê só 4 colunas, com tipos pequenos</li><li>Cada parte vira "produto × mês" e é descartada</li>
        <li>125 milhões → <b>~159 mil</b> linhas em ~2 min</li></ul></div>
      </div>""", "Pipeline")

    # 7. cuidados com os dados
    add("Pipeline · Cuidados com os dados", """
      <div class="grade4">
        <div class="cartao"><h3>Devoluções</h3><p><code>unit_sales</code> negativo = devolução. São só <b>0,013%</b> do volume → alvo = venda líquida.</p></div>
        <div class="cartao"><h3>Promoção vazia</h3><p><code>onpromotion</code> é vazio até mar/2014. "Vazio" ≠ "sem promoção": contamos só as linhas com informação.</p></div>
        <div class="cartao"><h3>Dezembro com 30 dias</h3><p>O dia <b>25/12</b> não existe na base (lojas fechadas).</p></div>
        <div class="cartao"><h3>Agosto/2017 pela metade</h3><p>Só até o dia 15.</p></div>
      </div>
      <div class="faixa">Solução: tudo em <b>vendas por dia</b> do mês. Fevereiro, dezembro e ago/2017 ficam comparáveis aos outros meses.</div>""",
        "Pipeline")
    add("Pipeline · Meses sem registro não são venda zero", f"""
      <div class="duas larga-esq"><div>{codigo('''
F = vendas por dia de cada família x mês
med = mediana móvel de 13 meses
buraco = F < 0.5 * med            # LIMITE_BURACO
M[produtos da família, mês do buraco] = NaN   # "sem dado"
# NaN sai das médias e defasagens e não vira alvo de treino''')}
        <p class="arquivo">pipeline.py · Dados._marcar_buracos()</p></div>
        <div><h3 class="ruim">O que achamos (depois da 1ª rodada)</h3><ul>
          <li>PRODUCE, PET SUPPLIES, CELEBRATION e outras: <b>vazias de jan a mai/2015</b> e em jun/2014</li>
          <li>BEVERAGES alternava ~70 mil e ~140 mil por dia em 2014</li>
          <li>Lidos como zero, estragaram defasagens e alvos. A "média de 3 meses" ganhou de todos os modelos.</li></ul>
          <p class="nota">Limitação: em famílias muito sazonais ou pequenas (material escolar, eletrodomésticos), um vale real às vezes é marcado como buraco.</p></div></div>
      <div class="faixa">A mesma lição do Instacart, de novo: <b>olhar o volume por mês antes de modelar.</b></div>""", "Pipeline")

    # 8-10. exploração
    ano = ""
    if (AGG / "familia_mes.csv").exists():
        f = pd.read_csv(AGG / "familia_mes.csv")
        c = f[(f.family == CERVEJA) & (f.mes < "2017")].assign(ano=lambda x: x.mes.str[:4]).groupby("ano").vendas_liquidas.sum()
        ano = " · ".join(f"{a}: {num(v)}" for a, v in c.items())
    add("Exploração · A cerveja tem época: dezembro", f"""
      <div class="img-larga">{img(EXP / "cerveja_mensal_por_ano.png", "cerveja por mês e ano")}</div>
      <p class="nota">Dezembro ≈ <b>2×</b> a média do ano, em todos os anos. Crescimento anual +13%, +17% e +4%. Total por ano: {ano}.</p>""",
        "Exploração")
    top = ""
    if (EXP / "indice_sazonal_familias.csv").exists():
        idx = pd.read_csv(EXP / "indice_sazonal_familias.csv", index_col=0)
        forca = (idx.max(axis=1) / idx.min(axis=1)).sort_values(ascending=False).head(5)
        top = "".join(f"<li><b>{html.escape(fm)}</b>: pico em {MESES[int(idx.loc[fm].idxmax()) - 1]} "
                      f"({idx.loc[fm].max():.1f}×)</li>".replace(".", ",", 1) for fm in forca.index)
    add("Exploração · Cada família tem sua época", f"""
      <div class="duas larga-esq"><div>{img(EXP / "sazonalidade_familias.png", "mapa de sazonalidade")}</div>
      <div><h3>Índice do mês</h3><p>Vendas por dia do mês ÷ média do ano. 1,0 = mês normal.</p>
      <h3>Mais sazonais</h3><ul>{top}</ul>
      <p>Carnes, ovos, pães e limpeza quase não variam. Para eles, o calendário ajuda pouco.</p></div></div>""", "Exploração")
    add("Exploração · O pico de julho/2016", f"""
      <div class="img-larga">{img(EXP / "cerveja_julho_2016_diario.png", "cerveja diária 2016")}</div>
      <ul class="compacto"><li>Não é um dia isolado: o nível sobe em <b>18/jun</b> (recorde de 14,7 mil unidades) e fica alto até meados de agosto.</li>
      <li>Concentrado em poucas lojas? Em parte: a loja 18 vendeu 3,6× agosto, mas as 3 maiores lojas somam só 14,7%.</li>
      <li>Nenhum feriado nacional explica. Causa <b>não confirmada</b> pelos dados → o modelo trata como ruído.</li></ul>""", "Exploração")

    # 11-13. metodologia
    add("Metodologia · Três períodos, sempre em ordem no tempo", """
      <div class="linha-tempo">
        <div class="lt-linha"><span class="lt treino" style="flex:20">treino escolha 1<br>→ 2014-08</span><span class="lt valid" style="flex:12">VALIDAÇÃO 1</span><span class="lt vazio" style="flex:36"></span></div>
        <div class="lt-linha"><span class="lt treino" style="flex:32">treino escolha 2<br>2013-01 → 2015-08</span><span class="lt valid" style="flex:12">VALIDAÇÃO 2<br>escolhe o modelo</span><span class="lt vazio" style="flex:24"></span></div>
        <div class="lt-linha"><span class="lt treino" style="flex:44">treino da checagem<br>2013-01 → 2016-08</span><span class="lt check" style="flex:12">CHECAGEM<br>previu certo?</span><span class="lt vazio" style="flex:12"></span></div>
        <div class="lt-linha"><span class="lt treino" style="flex:56">treino final · 2013-01 → 2017-08</span><span class="lt futuro" style="flex:12">PREVISÃO<br>set/17 → ago/18</span></div>
      </div>
      <div class="duas"><div><h3>Sem embaralhar datas</h3><p>O modelo só vê o passado. A escolha usa <b>dois anos</b> de validação (um ano atípico não decide sozinho). A checagem é um ano que <b>nem o modelo nem a escolha</b> viram.</p></div>
      <div><h3>Previsão direta</h3><p>Um modelo por distância (1 a 12 meses). O modelo de h = 3 aprende "daqui a 3 meses"; os erros não se acumulam.</p></div></div>""",
        "Metodologia")
    add("Metodologia · O que o modelo sabe na origem", f"""
      <div class="duas larga-esq"><div>{codigo('''
X = pd.DataFrame({
  # passado recente do produto
  "lag1": col(o), "m3": media(o-2, o), "m12": m12,
  "meses_sem_venda": ...,                  # parado há quanto tempo?
  # a ÉPOCA: o mesmo mês 1 e 2 anos antes
  "mesmo_mes_1a": col(t-12), "mesmo_mes_2a": col(t-24),
  "crescimento": m12 / ano_anterior,       # tendência
  "mes_alvo": mes(t), "h": h,
  "promo_mesmo_mes_1a": P[:, t-12],         # plano futuro ≈ ano anterior
  "feriados_alvo": ..., "eventos_alvo": ...,
  "familia": ..., "classe": ..., "perecivel": ...})''')}
      <p class="arquivo">pipeline.py · montar(d, o, h)</p></div>
      <div><h3>Regra de ouro</h3><p>Tudo é calculado <b>só com dados até a origem</b> <code>o</code>. Nada do futuro entra (seria cola).</p>
      <h3>Promoção e feriados no futuro</h3><p>Promoção: a do mesmo mês do ano anterior. Feriados de 2018: média do mesmo mês em 2014–2016.</p></div></div>""",
        "Metodologia")
    add("Metodologia · Candidatos e baselines", """
      <div class="duas"><div><h3>Baselines (regras simples)</h3><ul>
        <li><b>Mesmo mês do ano anterior</b> (sazonal ingênuo)</li><li><b>Média dos últimos 3 meses</b></li><li><b>Média dos últimos 12 meses</b></li>
        <li><b>Nível de 3 meses × época da família</b> (índice sazonal do ano anterior)</li>
        <li><b>Média das duas melhores</b>: mesmo mês do ano anterior + média de 12 meses (3ª rodada)</li></ul>
        <p>O modelo só vale a pena se ganhar delas.</p></div>
      <div><h3>Modelos</h3><ul>
        <li><b>Gradient boosting, perda Poisson</b>: vendas são contagens ≥ 0</li>
        <li><b>Floresta aleatória</b>, com <code>min_samples_leaf=50</code> (lição da fase 1)</li>
        <li><b>Floresta em proporção</b>: aprende "quantas vezes o normal" (ex.: dezembro = 1,9×), não o volume</li>
        <li><b>Ridge em log</b>: uma "reta" com freio</li>
        <li><b>Média boosting + floresta</b>: os erros se compensam</li></ul></div></div>
      <div class="faixa">Métricas: <b>WAPE</b> = erro absoluto ÷ volume ("quanto do volume eu errei") · <b>viés</b> = previsto ÷ real − 1 (sobra ou falta de estoque)</div>""",
        "Metodologia")

    # 14. decisão
    dec = ler_json("decisao_modelo.json")
    regras = codigo('''
melhor_base = baselines com menor WAPE família × mês        # R1
ok      = [m for m in modelos if abs(viés) <= 10%]          # R2
ganham  = [m for m in ok if WAPE < WAPE(melhor_base)]       # R3
escolhido = melhor_base if not ganham else \\
            o mais simples entre os que ficam a < 0,5 ponto do menor WAPE  # R4''')
    if dec:
        t = pd.DataFrame(dec["metricas_validacao"]).T
        t = t[["wape_familia_mes", "vies"]].map(lambda v: pct(v))
        t.columns = ["WAPE fam×mês", "viés"]
        curto = {k: v.replace("Baseline: ", "").replace("média dos últimos", "média").replace(" do ano anterior", " ano anterior")
                 for k, v in NOMES.items()}
        t.index = [curto.get(i, i) for i in t.index]
        unica = dec["escolha_unica_1a_versao"]["escolhido"]
        grupos = {}
        for h, n in dec["escolha_por_h"].items():
            grupos.setdefault(curto.get(n, n), []).append(h)
        por_h = "".join(f"<li><b>h = {', '.join(hs)}</b>: {html.escape(n)}</li>" for n, hs in grupos.items())
        corpo = f"""<div class="duas"><div class="tab-compacta">{tabela(t, curto.get(unica))}
          <p class="nota">Validação: {" e ".join(f"{a} a {b}" for a, b in dec['periodos_validacao'])} (juntas).
          Destacada: a escolha única da 1ª versão, <b>reprovada</b> na checagem.</p></div>
          <div>{regras}<p class="arquivo">treinamento.py · aplicar_regras()</p>
          <h3>Mesmas regras, por distância h (meses à frente)</h3><ul class="compacto">{por_h}</ul>
          <div class="escolhido">Escolhido: <b>o vencedor de cada distância</b></div></div></div>"""
    else:
        corpo = f'<div class="duas"><div>{regras}<p class="arquivo">treinamento.py · escolher_modelo()</p></div><div>{pendente("escolha do modelo")}</div></div>'
    add("Decisão · Como o modelo foi escolhido (regras no código)", corpo, "Resultados")

    GRA = MOD / "graficos"
    add("Decisão · Por que este modelo", f"""
      <div class="img-larga">{img(GRA / "escolha_por_h.png", "validação por distância")}</div>
      <div class="duas"><div><h3>Como ler</h3><p>Para cada distância h (meses à frente), a melhor <b>regra simples</b> (azul) e o melhor
        <b>modelo de ML</b> que passa na R2 (laranja), nas validações 2014 e 2015. O círculo marca quem as regras R1–R4 escolheram.</p></div>
      <div><h3>Por que ficou assim</h3><p>As regras simples erram menos em 11 de 12 distâncias; o ML só ganha em h = 8. Com ~4 anos de
        base, cada produto tem 3–4 dezembros para aprender: pouco para um modelo, suficiente para "repetir o ano passado".
        Se a regra simples ganha, ela é escolhida — e isso é resultado, não falha.</p></div></div>""", "Resultados")

    # 15. checagem
    chk = ler_json("checagem.json")
    if chk and (MOD / "checagem_real_x_previsto_cerveja.csv").exists():
        m = chk["metricas"]
        mod, base = chk["modelo"], chk["rival"]
        def linha(g):
            return (f"<tr><th>{g}</th><td>{pct(m[g][mod]['wape_familia_mes'])}</td><td>{pct(m[g][mod]['wape_produto_mes'])}</td>"
                    f"<td>{pct(m[g][mod]['vies'])}</td><td>{pct(m[g][base]['wape_familia_mes'])}</td></tr>")
        tab = ('<table class="tab"><thead><tr><th></th><th>WAPE fam×mês</th><th>WAPE prod×mês</th><th>viés</th>'
               '<th>rival (fam×mês)</th></tr></thead><tbody>' +
               "".join(linha(g) for g in ["todos", "frequentes", "raros", "cerveja"]) + "</tbody></table>")
        selo = ('<div class="selo ok">APROVADO</div>' if chk["aprovado"] else '<div class="selo nok">REPROVADO</div>')
        corpo = f"""<div class="duas larga-esq"><div>{img(MOD / "checagem_real_x_previsto.png", "checagem")}</div>
          <div>{selo}<p>{html.escape(NOMES.get(mod, mod))}, treinado até {chk['fim_treino']}, comparado com o real dos 12 meses seguintes.</p>
          {tab}<p class="nota">Rival = o melhor baseline na checagem: {html.escape(NOMES.get(base, base))}.
          Aprovado se a diferença for menor que 0,5 ponto (R4). Produtos lançados depois da origem (sem previsão): {pct(chk['frac_volume_lancamentos'])} do volume.</p></div></div>"""
    else:
        corpo = pendente("checagem (real × previsto em set/2016 a ago/2017)")
    add("Checagem · O modelo previu certo?", corpo, "Resultados")

    add("Checagem · Contra cada regra simples", f"""
      <div class="img-larga">{img(GRA / "checagem_rivais.png", "checagem contra os rivais")}</div>
      <div><h3>Leitura honesta</h3><p>No ano que ninguém viu, o escolhido ficou em <b>empate técnico</b> com as melhores regras
        (diferença &lt; 0,5 ponto → aprovado pela R4). A "média ano anterior + 12 meses" foi a melhor na checagem, mas
        <b>perdeu na validação</b>; trocar agora seria escolher olhando a prova.</p>
        <p class="nota">Arquivo: graficos_modelo.py · checagem_rivais.png</p></div>""", "Resultados")

    add("Margem de erro · Dá para usar no estoque?", f"""
      <div class="duas"><div>{img(GRA / "erro_por_produto.png", "erro por produto")}
        <p class="nota">Produto a produto, no ano: 45% do volume com erro de até 10% e 71% com até 20%.
        Os produtos com erro &gt; 50% são, em geral, pequenos ou saindo de linha (8% do volume).</p></div>
      <div>{img(GRA / "erro_por_familia.png", "erro por família")}
        <p class="nota">Família inteira (inclui produtos lançados depois da origem, que o modelo não conhece): quase todas
        dentro de ±10%. A falta (azul) vem sobretudo desses lançamentos: 5% do volume.</p></div></div>
      <div class="faixa"><b>Uso recomendado:</b> planejar por <b>família × mês</b> (erro de 6,6%) com estoque de segurança de ~10%;
        por produto, usar como ponto de partida e revisar os de erro alto.</div>""", "Resultados")

    # 16. checagem cerveja mês a mês
    if (MOD / "checagem_real_x_previsto_cerveja.csv").exists():
        c = pd.read_csv(MOD / "checagem_real_x_previsto_cerveja.csv", index_col=0)
        c = pd.DataFrame({"real": c.real.map(num), "previsto": c.previsto.map(num),
                          "erro": c["erro_%"].map(lambda v: f"{v:+.1f}%".replace(".", ","))}, index=c.index)
        corpo = f'<div class="duas"><div>{tabela(c)}</div><div><h3>Leitura</h3><p>Erro de cada mês da família {CERVEJA}. ' \
                f'O que importa para o estoque é acertar <b>dezembro</b> (o pico) e o <b>total do ano</b>.</p></div></div>'
    else:
        corpo = pendente("tabela real × previsto da cerveja")
    add("Checagem · Cerveja mês a mês", corpo, "Resultados")

    # 17. previsão
    if (MOD / "previsao_familias_12m.csv").exists():
        p = pd.read_csv(MOD / "previsao_familias_12m.csv")
        cv = p[p.family == CERVEJA].set_index("mes").previsao_mes
        total = p.groupby("family").previsao_mes.sum().sort_values(ascending=False).head(5)
        corpo = f"""<div class="img-larga">{img(MOD / "previsao_cerveja_12m.png", "previsão cerveja")}</div>
          <p class="nota">Cerveja: {num(cv.sum())} unidades previstas de {cv.index[0]} a {cv.index[-1]}; mês de maior venda: <b>{cv.idxmax()}</b> ({num(cv.max())}).
          Maiores famílias no período: {", ".join(f"{html.escape(k)} ({num(v)})" for k, v in total.items())}.</p>"""
    else:
        corpo = pendente("previsão de set/2017 a ago/2018")
    add("Previsão · Os próximos 12 meses", corpo, "Resultados")

    add("Verificação, métricas e interface", f"""
      <div class="duas"><div><h3>Verificação em notebook</h3><p><code>notebooks/verificacao_modelo.ipynb</code> confere o escolhido no ano
        que ninguém viu: real × previsto por mês, por família, produto a produto e por distância (h).</p>
        <h3>Todos os produtos</h3><p>O treino usa <b>todos</b> os produtos que já existiam em cada origem (~3,7 mil na checagem,
        ~4 mil na previsão). A cerveja é só o destaque.</p></div>
      <div><h3>Por que não PR-AUC aqui</h3><p>Precision-recall avalia modelos de <b>Sim/Não</b>: foi o caso do modelo A do Instacart
        (coluna Sim/Não com limiar na curva PR). Na fase 2 o modelo prevê <b>quantas unidades</b> vão vender → erro em volume (WAPE e viés).</p>
        <h3>Dashboard</h3><p><code>python3 app.py</code> → filtre por família ou produto (ou clique na tabela) e veja a previsão de
        12 meses, o real × previsto na checagem, erro do ano, erro mês a mês, pico, erro por distância e o modelo usado em cada mês.</p></div></div>""", "Resultados")

    # 18. erros e correções
    add("O que deu errado na fase 2 — e como corrigimos", """
      <table class="tab"><thead><tr><th>Problema</th><th>Causa</th><th>Correção</th></tr></thead><tbody>
      <tr><td>1ª rodada: a "média de 3 meses" ganhou de tudo; dezembro da cerveja <b>−48%</b></td><td>Meses sem registro (jan–mai/2015, jun/2014) lidos como venda zero</td><td>Buracos viram NaN; baseline sazonal da família; validação em 2 anos</td></tr>
      <tr><td>2ª rodada: de novo a "média de 3 meses", <b>reprovada</b> na checagem</td><td>Uma escolha só para todas as distâncias: ela é ótima a 1–3 meses, péssima para dezembro a 4 meses</td><td><b>Escolha por distância h</b>: as mesmas regras, um vencedor por h</td></tr>
      <tr><td>Floresta de h=8 previa venda de produtos parados (abril/2018 da cerveja inflado)</td><td>Nenhuma característica dizia há quanto tempo o produto não vendia</td><td>Nova característica <b>meses sem venda</b> (3ª rodada): 205k → 202k, ajudou pouco</td></tr>
      <tr><td>Teste rápido: "média ano anterior + 12 meses" parecia ganhar sempre</td><td>Comparada só com 2 regras, sem a média de 3 meses</td><td>Entrou como candidata nas regras: <b>não foi escolhida</b> (melhor só na checagem, que não pode decidir)</td></tr>
      <tr><td>Modelos de ML perdiam para regras simples em quase todo h</td><td>Aprendiam o volume (0,1 a 5.000/dia): a árvore gasta os cortes separando a escala</td><td><b>Floresta em proporção</b> (y ÷ média 12m) entrou como candidata: <b>não foi escolhida</b> em nenhum h. Um modelo só para todos os h também não ganhou</td></tr>
      <tr><td>Treinar ou escolher <b>por família</b></td><td>Com 2 anos de validação, 72 escolhas por família viram sorte (sobreajuste)</td><td>Testado: regra por família 7,3%, floresta por família 6,8% — piores que a escolha geral (6,6%). Mantida a escolha geral</td></tr>
      <tr><td>Experimento dizia que a floresta em proporção ganhava em h=8 (8,1%)</td><td>O script de teste usava o <b>real</b> para converter "por dia" em "total do mês": zerava a previsão onde o produto não vendeu (vazamento)</td><td>Rodada oficial pelo <code>main.py</code> (sem o erro): 9,9%, não escolhida. Teste rápido nunca substitui a rodada oficial</td></tr>
      <tr><td>Ridge com viés de <b>+169%</b></td><td>% de promoção é quase sempre 0; padronizada, 100% virava 36 desvios-padrão → em log, ×milhares</td><td>Promoção fica na escala 0–1</td></tr>
      <tr><td>Ridge ainda com ~+57%</td><td>Em log a reta prevê a mediana; voltar do log infla a soma (Jensen). Peso por volume piorou (+108%)</td><td>Mantida como candidata; a regra R2 elimina</td></tr>
      <tr><td>"Crescimento" de 1.000×</td><td>Produto que quase não vendia e passou a vender</td><td>Limitado a 0–5</td></tr>
      <tr><td>Teste rápido escolheu "média de 3 meses"</td><td>Com só 3 horizontes (set, fev, ago), a validação não tinha <b>dezembro</b></td><td>Decisão só com os 12 meses</td></tr>
      <tr><td>Escolher o modelo pelo teste</td><td>1ª versão escolhia olhando o ano de teste (vazamento)</td><td>Validação separada + checagem só do escolhido</td></tr>
      </tbody></table>""", "Lições")

    # 19. conclusões
    add("Conclusões e próximos passos", """
      <div class="duas"><div><h3 class="bom">O que deu certo</h3><ul>
        <li>Trocar de base: com datas reais, a <b>época</b> aparece</li>
        <li>Pipeline em partes: 125 mi de linhas numa máquina comum</li>
        <li>Escolha por regras escritas, validação temporal e checagem honesta</li>
        <li>Vendas por dia: meses curtos não enganam o modelo</li></ul></div>
      <div><h3>Próximos passos</h3><ul>
        <li>Previsão por loja ou cidade (estoque regional)</li>
        <li>Calendário de feriados de 2018 conferido pelo time</li>
        <li>Investigar a causa do pico de jun–ago/2016</li>
        <li>Faixa de incerteza (mínimo/máximo) para o estoque de segurança</li></ul></div></div>""", "Conclusão")

    # 20. como rodar
    add("Como rodar", codigo('''
python3 baixar_favorita.py            # baixa a base (token do Kaggle em ~/.kaggle/)
python3 main.py --etapas preparar     # train.csv -> produto × mês (uma vez, ~2 min)
python3 analisar_favorita.py          # gráficos de sazonalidade
python3 main.py                       # escolher + checar + prever (~5-7 min)
python3 slides/gerar_slides.py        # estes slides, com os números da última rodada''') +
        '<p class="nota">Arquivos: <code>main.py</code> (etapas) · <code>pipeline.py</code> (dados) · '
        '<code>treinamento.py</code> (modelos, regras, checagem, previsão).</p>', "Conclusão")
    return s


# ---------------------------------------------------------------- HTML
CSS = """
:root{--azul:#1f3a5f;--azul2:#2e5c8a;--acento:#e8a33d;--fundo:#e9ecf1;--papel:#fff;--texto:#1d2330;--suave:#5b6577;
--borda:#d8dde6;--verde:#2e8b57;--vermelho:#c0392b;--codigo:#f5f7fa}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--fundo);color:var(--texto);
font-family:"Segoe UI",Calibri,system-ui,-apple-system,sans-serif}
.deck{height:100vh;display:flex;align-items:center;justify-content:center;padding:16px}
.slide{display:none;position:relative;width:min(100%,calc((100vh - 72px)*16/9));aspect-ratio:16/9;background:var(--papel);
box-shadow:0 8px 30px rgba(20,30,50,.18);border-radius:6px;overflow:hidden;font-size:clamp(9px,1.45vw,19px)}
.slide.ativo{display:flex;flex-direction:column}
.topo{background:var(--azul);color:#fff;padding:.9em 2em .7em;display:flex;align-items:baseline;justify-content:space-between}
.topo h2{margin:0;font-size:1.55em;font-weight:600}.topo .secao{font-size:.7em;opacity:.75;text-transform:uppercase;letter-spacing:.08em}
.topo::after{content:"";position:absolute;left:0;top:calc(2.95em);height:.25em;width:100%;background:var(--acento)}
.corpo{flex:1;padding:1.3em 2em 2.2em;overflow:hidden;display:flex;flex-direction:column;gap:.7em}
.rodape{position:absolute;bottom:.5em;left:2em;right:2em;display:flex;justify-content:space-between;font-size:.6em;color:var(--suave)}
h3{margin:.2em 0 .35em;color:var(--azul2);font-size:1.05em}p{margin:.25em 0 .5em;line-height:1.35}ul,ol{margin:.2em 0;padding-left:1.2em}
li{margin:.25em 0;line-height:1.3}.compacto li{margin:.1em 0}
code{background:var(--codigo);padding:.05em .3em;border-radius:3px;font-size:.88em;font-family:Consolas,Menlo,monospace}
.duas{display:grid;grid-template-columns:1fr 1fr;gap:1.6em;align-items:start}.larga-esq{grid-template-columns:1.35fr 1fr}
.grade4{display:grid;grid-template-columns:repeat(4,1fr);gap:.8em}
.cartao{background:#f6f8fb;border:1px solid var(--borda);border-left:.3em solid var(--azul2);padding:.7em .9em;border-radius:4px}
.destaque-cartao{border-left-color:var(--acento);text-align:center}.grande{font-size:3em}
.faixa{margin-top:auto;background:#fdf4e6;border-left:.3em solid var(--acento);padding:.6em 1em;border-radius:3px}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:.8em}.kpi{background:var(--azul);color:#fff;padding:.7em;border-radius:4px;text-align:center}
.kpi .v{font-size:1.7em;font-weight:700;color:var(--acento)}.kpi .r{font-size:.8em;opacity:.9}
.tab{border-collapse:collapse;width:100%;font-size:.78em}.tab th,.tab td{border:1px solid var(--borda);padding:.35em .55em;text-align:left;vertical-align:top}
.tab thead th{background:var(--azul);color:#fff;font-weight:600}.tab tbody th{background:#f2f4f8;font-weight:600}
.tab tr.destaque td,.tab tr.destaque th{background:#fdf0d9;font-weight:700}
.tab-compacta .tab{font-size:.68em}.tab-compacta .tab th,.tab-compacta .tab td{padding:.22em .45em}
.codigo{background:#1e2533;color:#e6e9ef;padding:.8em 1em;border-radius:5px;font-size:.74em;line-height:1.45;margin:0;white-space:pre;overflow:hidden}
.codigo code{background:none;padding:0;color:inherit;font-size:1em}.arquivo{font-size:.65em;color:var(--suave);margin-top:.3em}
img{max-width:100%;max-height:100%;object-fit:contain;display:block}.img-larga{flex:1;min-height:0;display:flex;justify-content:center}
.img-larga img{max-height:100%}.nota{font-size:.8em;color:var(--suave)}
.ruim{color:var(--vermelho)}.bom{color:var(--verde)}
.pendente{background:#fff6e5;border:1px dashed var(--acento);padding:1em;border-radius:4px;font-size:.85em}
.passos{font-size:.7em;color:var(--suave)}.escolhido{background:var(--azul);color:#fff;padding:.5em .8em;border-radius:4px;margin-top:.4em}
.escolhido b{color:var(--acento)}
.selo{display:inline-block;padding:.3em 1em;border-radius:3px;font-weight:700;color:#fff;margin-bottom:.4em}.selo.ok{background:var(--verde)}.selo.nok{background:var(--vermelho)}
.linha-tempo{display:flex;flex-direction:column;gap:.45em;margin:.4em 0 .8em}.lt-linha{display:flex;gap:2px}
.lt{padding:.45em .6em;font-size:.72em;border-radius:3px;color:#fff;line-height:1.25}.lt.treino{background:#7d8ba1}.lt.valid{background:var(--azul2)}
.lt.check{background:var(--verde)}.lt.futuro{background:var(--acento);color:#1d2330}.lt.vazio{background:transparent}
.slide-capa{background:linear-gradient(135deg,#1f3a5f 0%,#2e5c8a 100%);color:#fff}
.capa{margin:auto 3em;}.capa h1{font-size:3.3em;margin:.1em 0}.capa-tag{color:var(--acento);text-transform:uppercase;letter-spacing:.15em;font-weight:600}
.capa-sub{font-size:1.4em;margin:0 0 1em}.capa-desc{opacity:.85;border-left:.25em solid var(--acento);padding-left:.8em}
.barra{position:fixed;bottom:8px;left:50%;transform:translateX(-50%);display:flex;gap:8px;align-items:center;font-size:13px;color:var(--suave);white-space:nowrap}
@media (max-width:900px){.barra .dica{display:none}}
.barra button{border:1px solid var(--borda);background:#fff;border-radius:4px;padding:4px 12px;cursor:pointer;font-size:14px}
@media (max-width:700px){.slide{font-size:8px}}
@media print{@page{size:13.333in 7.5in;margin:0}body{background:#fff}.deck{display:block;padding:0;height:auto}
.slide{display:flex!important;flex-direction:column;width:13.333in;height:7.5in;aspect-ratio:auto;box-shadow:none;border-radius:0;page-break-after:always;font-size:19px}.barra{display:none}}
"""

JS = """
const sl=[...document.querySelectorAll('.slide')];let i=0;
const ir=n=>{i=Math.max(0,Math.min(sl.length-1,n));sl.forEach((s,k)=>s.classList.toggle('ativo',k===i));
document.getElementById('cont').textContent=(i+1)+' / '+sl.length;try{history.replaceState(null,'','#'+(i+1))}catch(e){}};
document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();ir(i+1)}
else if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();ir(i-1)}else if(e.key==='Home')ir(0);else if(e.key==='End')ir(sl.length-1);
else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
document.getElementById('ant').onclick=()=>ir(i-1);document.getElementById('prox').onclick=()=>ir(i+1);
ir((parseInt(location.hash.slice(1))||1)-1);
"""


def montar_html():
    lista = slides()
    n = len(lista)
    partes = []
    for k, (titulo, corpo, secao, classe) in enumerate(lista, 1):
        topo = (f'<div class="topo"><h2>{html.escape(titulo)}</h2><span class="secao">{html.escape(secao)}</span></div>'
                if titulo else "")
        rodape = (f'<div class="rodape"><span>PI-6 · Mercado, lembra?</span><span>{k} / {n}</span></div>' if titulo else "")
        partes.append(f'<section class="slide {classe}">{topo}<div class="corpo">{corpo}</div>{rodape}</section>')
    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mercado, lembra?</title><style>{CSS}</style></head>
<body><main class="deck">{''.join(partes)}</main>
<div class="barra"><button id="ant" aria-label="anterior">◀</button><span id="cont"></span><button id="prox" aria-label="próximo">▶</button>
<span class="dica">setas · F tela cheia · Ctrl+P = PDF</span></div>
<script>{JS}</script></body></html>"""


if __name__ == "__main__":
    SAIDA.write_text(montar_html(), encoding="utf-8")
    faltando = [n for n in ["decisao_modelo.json", "checagem.json", "previsao_familias_12m.csv"] if not (MOD / n).exists()]
    print(f"slides em {SAIDA}")
    if faltando:
        print("pendente (rode python3 main.py e gere de novo):", ", ".join(faltando))
