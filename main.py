"""MAIN: roda o projeto inteiro (Favorita) — preparo dos dados, escolha do modelo, checagem e previsão.

Etapas (na ordem):
    preparar   train.csv -> tabelas produto x mês (pipeline.py; ~2 min, só precisa rodar uma vez)
    otimizar   busca os hiperparâmetros do boosting em proporção com Optuna (otimizacao.py; ~10 min)
    escolher   treina todos os candidatos até --fim-treino-escolha e escolhe pelas regras (treinamento.py)
    checar     treina o escolhido até --fim-treino-checagem e compara com o real do ano seguinte
    prever     treina o escolhido com tudo e prevê os 12 meses depois de ago/2017

Exemplos:
    python3 main.py                                    # tudo (otimizar+escolher+checar+prever ~25-40 min)
    python3 main.py --etapas escolher checar prever    # reaproveita hiperparametros.json da última busca
    python3 main.py --etapas preparar                  # só o preparo dos dados
    python3 main.py --etapas checar prever --modelo floresta_aleatoria   # pula a escolha
    python3 main.py --horizontes 1 6 12 --arvores 30   # teste rápido

Rode um treino por vez: a floresta usa todos os núcleos da máquina.
"""
import argparse
import json
import time
from pathlib import Path

import pipeline
import treinamento

ETAPAS = ["preparar", "otimizar", "escolher", "checar", "prever"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapas", nargs="+", choices=ETAPAS, default=["otimizar", "escolher", "checar", "prever"],
                    help="o preparo fica de fora por padrão (rode uma vez com --etapas preparar)")
    ap.add_argument("--origem", type=Path, default=pipeline.ORIGEM)
    ap.add_argument("--saida", type=Path, default=Path("modelos_favorita"))
    ap.add_argument("--fim-treino-escolha", nargs="+", default=["2014-08", "2015-08"],
                    help="fim de cada treino da escolha; cada um valida nos 12 meses seguintes (dois anos juntos)")
    ap.add_argument("--fim-treino-checagem", default="2016-08",
                    help="último mês do treino da checagem; a checagem são os 12 meses seguintes")
    ap.add_argument("--modelo", choices=treinamento.SIMPLICIDADE,
                    help="usa este modelo sem rodar a escolha (senão lê decisao_modelo.json)")
    ap.add_argument("--horizontes", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--arvores", type=int, default=100, help="árvores da floresta aleatória")
    ap.add_argument("--tentativas", type=int, default=40, help="tentativas do Optuna na etapa otimizar")
    ap.add_argument("--fim-treino-otimizacao", default="2015-08",
                    help="a busca treina até aqui e mede nos 12 meses seguintes")
    args = ap.parse_args()
    args.saida.mkdir(exist_ok=True)
    t0 = time.time()

    if "preparar" in args.etapas:
        print("=== 0. PREPARO DOS DADOS ===")
        pipeline.preparar(args.origem)
    if not set(args.etapas) - {"preparar"}:
        return

    d = pipeline.Dados(args.origem)
    print(f"{len(d.itens):,} produtos x {len(d.lista)} meses ({d.lista[0]} a {d.lista[-1]})")

    if "otimizar" in args.etapas:
        import otimizacao                           # só aqui: o Optuna não é necessário para as outras etapas
        otimizacao.otimizar(d, args.saida, args.fim_treino_otimizacao, args.tentativas)
    treinamento.carregar_hiperparametros(args.saida)

    # escolha = {distância h: modelo}. --modelo força o mesmo modelo para todos os h.
    escolha = {h: args.modelo for h in args.horizontes} if args.modelo else None
    if "escolher" in args.etapas and not escolha:
        escolha = treinamento.escolher_modelo(d, args.fim_treino_escolha, args.horizontes, args.arvores, args.saida)
    if not escolha:
        decisao = args.saida / "decisao_modelo.json"
        if not decisao.exists():
            raise SystemExit("nenhum modelo escolhido: rode a etapa 'escolher' ou passe --modelo")
        lida = json.loads(decisao.read_text(encoding="utf-8"))["escolha_por_h"]
        escolha = {int(h): n for h, n in lida.items() if int(h) in args.horizontes}
        print(f"escolha lida de {decisao}: {escolha}")

    if "checar" in args.etapas:
        treinamento.checar(d, escolha, args.fim_treino_checagem, args.horizontes, args.arvores, args.saida)
    if "prever" in args.etapas:
        treinamento.prever_futuro(d, escolha, args.horizontes, args.arvores, args.saida)
    print(f"\nsaídas em {args.saida.resolve()} | tempo total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
