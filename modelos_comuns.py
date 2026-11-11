"""Construção dos modelos testados nas predições e utilidades de avaliação.

Cada tarefa (classificação e regressão) testa alguns modelos de famílias diferentes:
    - gradient boosting (HistGradientBoosting*) — trata categóricas nativamente e aceita NaN;
    - um modelo linear (LogisticRegression / Ridge) — com padronização e one-hot;
    - floresta aleatória (RandomForest*) — com codificação ordinal.
As categóricas (department_id, aisle_id, cluster) entram como `category`; as numéricas podem ter NaN.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from comum import SEMENTE


def montar_X(df, features, categoricas):
    """DataFrame só com as features, categóricas como `category` e numéricas como float32."""
    X = df[features].copy()
    for c in categoricas:
        X[c] = X[c].astype("category")
    for c in [f for f in features if f not in categoricas]:
        X[c] = X[c].astype("float32")
    return X


def _linear(numericas, categoricas, modelo):
    num = Pipeline([("imput", SimpleImputer(strategy="median")), ("escala", StandardScaler())])
    pre = ColumnTransformer([("num", num, numericas),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01), categoricas)])
    return Pipeline([("pre", pre), ("modelo", modelo)])


def _floresta(numericas, categoricas, modelo):
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), numericas),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categoricas)])
    return Pipeline([("pre", pre), ("modelo", modelo)])


def modelos_classificacao(features, categoricas, n_arvores=100):
    numericas = [f for f in features if f not in categoricas]
    return {
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=SEMENTE,
            categorical_features="from_dtype"),
        "regressao_logistica": _linear(numericas, categoricas,
            LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
        "floresta_aleatoria": _floresta(numericas, categoricas,
            RandomForestClassifier(n_estimators=n_arvores, n_jobs=-1, random_state=SEMENTE, class_weight="balanced")),
    }


def modelos_regressao(features, categoricas, n_arvores=100):
    numericas = [f for f in features if f not in categoricas]
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=SEMENTE,
            categorical_features="from_dtype"),
        "ridge": _linear(numericas, categoricas, Ridge(alpha=1.0)),
        "floresta_aleatoria": _floresta(numericas, categoricas,
            RandomForestRegressor(n_estimators=n_arvores, n_jobs=-1, random_state=SEMENTE)),
    }
