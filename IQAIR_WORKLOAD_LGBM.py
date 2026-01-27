import os
import time
import joblib
import psutil
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('Dados IQAIR_Julho_25.csv')
df_outubro = pd.read_csv('Dados IQAIR_outubro.csv')

df_unificado = pd.concat(
    [
        df,
        df_outubro
    ],
    ignore_index=True
)

df_unificado['datetime_formatado'] = pd.to_datetime(
    df_unificado['Datetime_start(UTC)'],
    format='%m/%d/%Y %H:%M'
)

# Mantém apenas as colunas desejadas
colunas_desejadas = [
    'datetime_formatado',
    'AQI US',
    'Temperature (Celsius)',
    'Humidity (%)',
    'slot.1.pm1',
    'slot.1.pm10',
    'slot.1.pm25',
    'slot.1.pc'
]

df_formatado = df_unificado[colunas_desejadas]

df_baixo_custo = pd.read_csv('df_sensor_baixo_custo_pos_join.csv')

df_baixo_custo = df_baixo_custo.dropna()

df_baixo_custo = df_baixo_custo[['minute']]

df_baixo_custo["minute"] = pd.to_datetime(df_baixo_custo["minute"])

# Deixando apenas linhas equivalentes ao sensor de baixo custo
df_tratado = df_baixo_custo.merge(
    df_formatado[
        [
            "datetime_formatado",
            "AQI US",
            "Temperature (Celsius)",
            "Humidity (%)",
            "slot.1.pm1",
            "slot.1.pm10",
            "slot.1.pm25",
            "slot.1.pc"
        ]
    ],
    how='left',
    left_on='minute',
    right_on='datetime_formatado'
)

df_tratado = df_tratado.drop(columns=["minute"])

df_tratado = df_tratado.dropna()  # NOVO: garante alinhamento entre features e target

df_tratado['datetime_formatado'] = df_tratado['datetime_formatado'].astype('int64') // 10**9

# Features
X = df_tratado.drop('AQI US', axis=1)

# Ajuste específico para LightGBM
X = X.astype(np.float32)

# Target
y = df_tratado['AQI US']


os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

print("Carregando modelo treinado...")
best_model = joblib.load("LGBM_model_treinado_sensor_robusto.joblib")
print("Modelo carregado com sucesso")

try:
    best_model.set_params(n_jobs=1)
except Exception:
    pass

def benchmark_inference(
    model,
    X_test,
    y_test,
    workload,
    duration_seconds=300,
    random_state=42
):
    print(f"\nIniciando benchmark | Workload = {workload}")

    np.random.seed(random_state)

    n_samples = max(1, int(len(X_test) * workload))
    idx = np.random.choice(len(X_test), n_samples, replace=False)

    X_benchmark = X_test.iloc[idx]  # NOVO: garante indexação correta em DataFrame
    y_benchmark = y_test.iloc[idx]  # NOVO: garante alinhamento com X_benchmark

    _ = model.predict(X_benchmark)

    inference_times = []
    memory_usages = []

    process = psutil.Process()
    start_time = time.time()

    while time.time() - start_time < duration_seconds:
        t0 = time.perf_counter()
        _ = model.predict(X_benchmark)
        t1 = time.perf_counter()

        inference_times.append(t1 - t0)
        memory_usages.append(process.memory_info().rss / 1024**2)

    y_pred = model.predict(X_benchmark)

    mae = mean_absolute_error(y_benchmark, y_pred)
    rmse = np.sqrt(np.mean((y_benchmark - y_pred) ** 2))
    r2 = r2_score(y_benchmark, y_pred)

    print("Benchmark concluído")
    print(f"Amostras usadas: {n_samples}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"Tempo médio de inferência: {np.mean(inference_times) * 1000:.2f} ms")
    print(f"Uso médio de memória: {np.mean(memory_usages):.2f} MB")
    print(f"Número de inferências em {duration_seconds}s: {len(inference_times)}")

    return {
        "workload": workload,
        "n_samples": n_samples,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mean_inference_ms": np.mean(inference_times) * 1000,
        "mean_memory_mb": np.mean(memory_usages),
        "n_inferences": len(inference_times),
    }

results = []

for workload in [1.0, 0.5, 0.1]:
    res = benchmark_inference(
        model=best_model,
        X_test=X,  # NOVO: uso correto do dataset preparado
        y_test=y,  # NOVO: uso correto do target preparado
        workload=workload,
        duration_seconds=300
    )
    results.append(res)

print("\nBenchmark finalizado para todos os workloads")

results_df = pd.DataFrame(results)  # NOVO: estrutura correta para análise posterior

print("\nResultados resumidos:")
print(results_df)
