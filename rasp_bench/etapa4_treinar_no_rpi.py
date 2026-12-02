#!/usr/bin/env python3
"""Etapa 4 (parte 1, no Raspberry): treina os modelos do cenario B (so julho) NO PROPRIO Raspberry.

Por que treinar aqui: um .joblib so abre com a mesma versao das bibliotecas com que foi gerado.
Os hiperparametros sao os escolhidos pela busca no PC (hiperparametros_B.json), entao os modelos
sao equivalentes aos do PC; a precisao ja foi medida no PC, aqui so interessa tempo e memoria.

Uso:  python3 etapa4_treinar_no_rpi.py      (depois: python3 etapa4_benchmark_rpi.py)
Requer scikit-learn >= 1.0 para o GAM (SplineTransformer). Em Python 3.7 a ultima versao e a 1.0.2.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, time
import numpy as np
import joblib

PASTA = "para_raspberry"
SEED = 42
FEATURES = ["pm1", "pm2_5", "pm4", "pm10", "co2", "umidade", "temperatura"]

with open(f"{PASTA}/treino_B_julho.csv") as f:
    linhas = list(csv.DictReader(f))
X = np.array([[float(l[c]) for c in FEATURES] for l in linhas])
y = np.array([float(l["AQI_US"]) for l in linhas])
params = json.load(open(f"{PASTA}/hiperparametros_B.json"))
print(f"treino (julho): {X.shape[0]} amostras x {X.shape[1]} features")

def construir(nome):
    if nome == "Regressao_linear":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()
    if nome == "GAM":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer      # exige scikit-learn >= 1.0
        return make_pipeline(SplineTransformer(n_knots=6, degree=3), Ridge(alpha=1.0))
    if nome == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=SEED, n_jobs=1, **params[nome])
    if nome == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=SEED, n_jobs=1, verbosity=0, **params[nome])
    if nome == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1, subsample_freq=1, **params[nome])
    raise ValueError(nome)

for nome in ["Regressao_linear", "GAM", "RandomForest", "XGBoost", "LightGBM"]:
    try:
        mod = construir(nome)
    except ImportError as e:
        print(f"[PULADO] {nome}: {e}  -> instale/atualize a biblioteca (GAM: pip3 install scikit-learn==1.0.2)")
        continue
    t0 = time.perf_counter()
    mod.fit(X, y)
    seg = time.perf_counter() - t0
    caminho = f"{PASTA}/{nome}.joblib"
    joblib.dump(mod, caminho)
    print(f"{nome:18s} treinado em {seg:7.1f} s | {os.path.getsize(caminho)/1e6:7.2f} MB", flush=True)
print("Pronto. Agora rode: python3 etapa4_benchmark_rpi.py")
