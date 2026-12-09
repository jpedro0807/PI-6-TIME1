"""OTIMIZAÇÃO DE HIPERPARÂMETROS (Optuna) do boosting em proporção — o candidato de ML mais forte.

Como funciona:
    - Busca bayesiana (TPE): cada tentativa sugere uma combinação a partir das anteriores, em vez de testar uma
      grade inteira. Tentativas ruins são cortadas no meio (MedianPruner).
    - Validação TEMPORAL: treina com alvos até `fim_treino` e mede nos 12 meses seguintes, nunca embaralhando.
    - Critério: o mesmo da escolha do modelo (R1), WAPE família x mês, em TOTAL do mês.
    - UM conjunto de hiperparâmetros para todas as distâncias, medido em h = 1, 4, 8 e 12 (perto, dezembro,
      meio e longe). Ajustar 12 conjuntos com 2 anos de dados viraria sorte (sobreajuste), como na escolha por
      família.

Período usado: treino até 2015-08, medido em set/2015-ago/2016 (o 2º ano da validação). O 1º ano da validação
não serve para ajustar: todo mundo (modelos e regras simples) erra ~20% para baixo nele (crescimento atípico).
Como a busca olha a validação, a prova sem vazamento continua sendo a CHECAGEM (set/2016-ago/2017), que nem
a busca nem a escolha veem.

Resultado em modelos_favorita/hiperparametros.json; treinamento.candidatos() passa a usá-lo.
"""
import json
import time

import numpy as np
import optuna
import pandas as pd

import treinamento
from pipeline import montar, nome_mes, tabela_treino

HORIZONTES_BUSCA = (1, 4, 8, 12)


def _dados_h(d, o, h):
    """Treino e validação de uma distância h, montados uma vez só (todas as tentativas reaproveitam)."""
    Xtr, ytr = tabela_treino(d, h, o)
    X, y = montar(d, o, h)
    mes = nome_mes(o + h)
    ok = ~np.isnan(y)
    fam = d.itens.family.reindex(X.index).to_numpy()
    return {"Xtr": Xtr, "ytr": ytr, "X": X[ok], "y": y[ok] * d.dias_com_dados[mes], "fam": fam[ok],
            "mes": mes, "dias": d.dias_com_dados[mes]}


def _metricas(partes):
    df = pd.concat(partes, ignore_index=True)
    fm = df.groupby(["family", "mes"])[["y", "p"]].sum()
    return treinamento.wape(fm.y, fm.p), treinamento.vies(df.y, df.p)


def otimizar(d, saida, fim_treino="2015-08", tentativas=40, horizontes=HORIZONTES_BUSCA):
    o = d.indice(fim_treino)
    horizontes = [h for h in horizontes if o + h < d.M.shape[1]]
    print(f"\n=== 0. OTIMIZAÇÃO (Optuna): boosting em proporção, treino até {fim_treino}, "
          f"medido nos meses seguintes em h={horizontes}, {tentativas} tentativas ===")
    t0 = time.time()
    dados = {h: _dados_h(d, o, h) for h in horizontes}

    def avaliar(params, trial=None):
        partes = []
        for passo, h in enumerate(horizontes):
            v = dados[h]
            m = treinamento.Proporcao("boosting", params=params).fit(v["Xtr"], v["ytr"])
            p = np.clip(m.predict(v["X"]), 0, None) * v["dias"]
            partes.append(pd.DataFrame({"family": v["fam"], "mes": v["mes"], "y": v["y"], "p": p}))
            if trial is not None:                      # corta cedo a tentativa que já está pior que a mediana
                trial.report(_metricas(partes)[0], passo)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return _metricas(partes)

    def objetivo(trial):
        params = {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                  "max_iter": trial.suggest_int("max_iter", 100, 600, step=50),
                  "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
                  "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 200, log=True),
                  "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
                  "max_features": trial.suggest_float("max_features", 0.5, 1.0)}
        w, v = avaliar(params, trial)
        trial.set_user_attr("vies", v)
        return w

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudo = optuna.create_study(direction="minimize",
                                 sampler=optuna.samplers.TPESampler(seed=treinamento.SEMENTE),
                                 pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    # 1ª tentativa = os valores fixados à mão antes da busca: a busca só troca se achar algo melhor
    # (L2 = 0 vira 0,001: a escala log não aceita zero e a diferença é desprezível)
    estudo.enqueue_trial({**treinamento.HIPER_PADRAO, "l2_regularization": 1e-3})

    def mostrar(estudo, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            print(f"  tentativa {trial.number:>2}: WAPE {trial.value:.4f} (viés {trial.user_attrs['vies']:+.1%}) | "
                  f"melhor até agora {estudo.best_value:.4f}", flush=True)
        else:
            print(f"  tentativa {trial.number:>2}: cortada ({trial.state.name.lower()})", flush=True)

    estudo.optimize(objetivo, n_trials=tentativas, callbacks=[mostrar])
    padrao = estudo.trials[0]
    melhor = estudo.best_trial
    print(f"\nvalores fixados à mão: WAPE {padrao.value:.4f} | melhor da busca: WAPE {melhor.value:.4f} "
          f"(viés {melhor.user_attrs['vies']:+.1%})")
    print(f">>> HIPERPARÂMETROS: {melhor.params} | {(time.time() - t0) / 60:.1f} min")

    resultado = {"modelo": "boosting_proporcao", "metodo": "Optuna TPE + MedianPruner",
                 "fim_treino": fim_treino, "medido_em": [nome_mes(o + 1), nome_mes(o + max(horizontes))],
                 "horizontes": list(horizontes), "criterio": "wape_familia_mes", "tentativas": tentativas,
                 "cortadas": sum(t.state == optuna.trial.TrialState.PRUNED for t in estudo.trials),
                 "padrao": {"params": treinamento.HIPER_PADRAO, "wape_familia_mes": round(padrao.value, 4),
                            "vies": round(padrao.user_attrs["vies"], 4)},
                 "melhor": {"params": melhor.params, "wape_familia_mes": round(melhor.value, 4),
                            "vies": round(melhor.user_attrs["vies"], 4)},
                 "historico": [{"tentativa": t.number, "wape_familia_mes": None if t.value is None else round(t.value, 4),
                                "estado": t.state.name.lower(), **t.params} for t in estudo.trials]}
    (saida / "hiperparametros.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return melhor.params
