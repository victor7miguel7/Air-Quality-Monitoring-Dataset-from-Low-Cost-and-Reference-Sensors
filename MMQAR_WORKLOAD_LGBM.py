# =========================================================
# 1. IMPORTS 
# =========================================================

import os
import time
import joblib
import psutil
import ast

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, r2_score


# =========================================================
# 2. LEITURA E PRÉ-PROCESSAMENTO – JULHO
# =========================================================

# Leitura dos dados de julho (sensor de baixo custo)
df2 = pd.read_excel('Dados_MMQAR_Julho_25.xlsx')

# Garantir que a coluna de tempo esteja em formato datetime
df2['time'] = pd.to_datetime(df2['time'])

# Filtrar apenas dados de julho a partir do dia 5
df2 = df2[
    (df2['time'].dt.month == 7) &
    (df2['time'].dt.day >= 5)
]

# Criar coluna de tempo arredondada para minuto
df2['minute'] = df2['time'].dt.floor('T')


# =========================================================
# 3. PROCESSAMENTO DA LOCALIZAÇÃO (LAT/LON) – JULHO
# =========================================================

# Selecionar apenas registros de localização
location_data = df2[df2['variable'] == 'location'].copy()

# Converter string "[lat, lon]" em objeto Python
location_data['location_parsed'] = location_data['location'].apply(
    lambda x: ast.literal_eval(x) if pd.notna(x) else None
)

# Separar latitude e longitude
location_data['latitude'] = location_data['location_parsed'].apply(
    lambda x: x[0] if x else None
)

location_data['longitude'] = location_data['location_parsed'].apply(
    lambda x: x[1] if x else None
)

# Manter apenas colunas relevantes
location_data = location_data[['group', 'minute', 'latitude', 'longitude']]

# Reamostragem por minuto + forward fill por grupo
location_data = (
    location_data
    .sort_values(['group', 'minute'])
    .groupby('group')
    .apply(lambda x: x.set_index('minute').resample('1T').ffill())
    .reset_index(level=0, drop=True)
    .reset_index()
)


# =========================================================
# 4. PROCESSAMENTO DAS VARIÁVEIS AMBIENTAIS – JULHO
# =========================================================

# Excluir localização (já tratada separadamente)
variables_data = df2[df2['variable'] != 'location'].copy()

# Agregar valores por minuto (média)
env_minute = (
    variables_data
    .groupby(['group', 'minute', 'variable'], as_index=False)
    .agg({'value': 'mean'})
)

# Converter variável em colunas (pivot)
pivot_df = env_minute.pivot(
    index=['group', 'minute'],
    columns='variable',
    values='value'
).reset_index()


# =========================================================
# 5. MERGE FINAL – JULHO
# =========================================================

FINAL_DF2 = pd.merge(
    pivot_df,
    location_data,
    on=['group', 'minute'],
    how='left'
)

# Ordenação e seleção final das colunas
column_order = [
    'group', 'minute',
    'latitude', 'longitude',
    'pm1', 'pm2_5', 'pm4', 'pm10',
    'co2', 'umidade', 'temperatura'
]

FINAL_DF2 = (
    FINAL_DF2
    .reindex(columns=column_order)
    .sort_values(['group', 'minute'])
    .reset_index(drop=True)
)

print(f"Julho | Linhas: {len(FINAL_DF2)} | Grupos: {FINAL_DF2['group'].nunique()}")


# =========================================================
# 6. LEITURA E PRÉ-PROCESSAMENTO – OUTUBRO
# =========================================================

df3 = pd.read_excel('Dados_MMQAR_Outubro_25.xlsx')

df3['time'] = pd.to_datetime(df3['time'])

# Filtrar período específico de outubro
df3 = df3[
    (df3['time'].dt.month == 10) &
    (df3['time'].dt.day.between(6, 22))
]

df3['minute'] = df3['time'].dt.floor('T')


# =========================================================
# 7. PROCESSAMENTO DA LOCALIZAÇÃO – OUTUBRO
# (Suporta dois formatos: lista e GeoJSON)
# =========================================================

location_data = df3[df3['variable'] == 'location'].copy()

def parse_lat_lon(x):
    """Extrai latitude e longitude de diferentes formatos"""
    if not x or pd.isna(x):
        return None, None

    obj = ast.literal_eval(x)

    # Formato antigo: [lat, lon]
    if isinstance(obj, list) and len(obj) == 2:
        return obj[0], obj[1]

    # Formato GeoJSON
    if isinstance(obj, dict) and 'coordinates' in obj:
        lon, lat = obj['coordinates']
        return lat, lon

    return None, None

location_data[['latitude', 'longitude']] = (
    location_data['location']
    .apply(parse_lat_lon)
    .apply(pd.Series)
)

location_data = location_data[['group', 'minute', 'latitude', 'longitude']]

location_data = (
    location_data
    .sort_values(['group', 'minute'])
    .groupby('group')
    .apply(lambda x: x.set_index('minute').resample('1T').ffill())
    .reset_index(level=0, drop=True)
    .reset_index()
)


# =========================================================
# 8. PROCESSAMENTO DAS VARIÁVEIS AMBIENTAIS – OUTUBRO
# =========================================================

variables_data = df3[df3['variable'] != 'location'].copy()

env_minute = (
    variables_data
    .groupby(['group', 'minute', 'variable'], as_index=False)
    .agg({'value': 'mean'})
)

pivot_df = env_minute.pivot(
    index=['group', 'minute'],
    columns='variable',
    values='value'
).reset_index()

final_df = pd.merge(
    pivot_df,
    location_data,
    on=['group', 'minute'],
    how='left'
)

final_df = (
    final_df
    .reindex(columns=column_order)
    .sort_values(['group', 'minute'])
    .reset_index(drop=True)
)

print(f"Outubro | Linhas: {len(final_df)} | Grupos: {final_df['group'].nunique()}")


# =========================================================
# 9. UNIFICAÇÃO JULHO + OUTUBRO
# =========================================================

df_unificado = pd.concat(
    [FINAL_DF2, final_df],
    ignore_index=True
)


# =========================================================
# 10. MERGE COM AQI US (SENSOR ROBUSTO)
# =========================================================

df_AQIUS_Sensor_Robusto = pd.read_excel("df_sensor_robusto_com_AQIUS.xlsx")

df_baixocusto_com_AQIUS = df_unificado.merge(
    df_AQIUS_Sensor_Robusto[['datetime_formatado', 'AQI US']],
    left_on='minute',
    right_on='datetime_formatado',
    how='left'
)

# Limpeza final
df_baixocusto_com_AQIUS = (
    df_baixocusto_com_AQIUS
    .drop(columns=['datetime_formatado', 'group'])
    .dropna()
)

# Converter datetime para timestamp (segundos UNIX)
df_baixocusto_com_AQIUS['minute'] = (
    df_baixocusto_com_AQIUS['minute'].astype('int64') // 10**9
)


# =========================================================
# 11. FEATURES (X) E TARGET (y)
# =========================================================

# Features
X = df_baixocusto_com_AQIUS.drop('AQI US', axis=1)

# Ajuste específico para LightGBM
X = X.astype(np.float32)

# Target
y = df_baixocusto_com_AQIUS['AQI US']


# =========================================================
# 12. CONTROLE DE THREADS (BENCHMARK JUSTO)
# =========================================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


# =========================================================
# 13. CARREGAMENTO DO MODELO TREINADO
# =========================================================

print("Carregando modelo treinado...")
best_model = joblib.load("LGBM_model_treinado_sensor_MMQAR.joblib")
print("Modelo carregado com sucesso")

try:
    best_model.set_params(n_jobs=1)
except Exception:
    pass


# =========================================================
# 14. FUNÇÃO DE BENCHMARK DE INFERÊNCIA
# =========================================================

def benchmark_inference(
    model,
    X_test,
    y_test,
    workload,
    duration_seconds=300,
    random_state=42
):
    """
    Avalia desempenho do modelo sob diferentes cargas:
    - Tempo de inferência
    - Uso de memória
    - Métricas de erro
    """

    print(f"\nIniciando benchmark | Workload = {workload}")

    np.random.seed(random_state)

    # Seleciona subconjunto proporcional ao workload
    n_samples = max(1, int(len(X_test) * workload))
    idx = np.random.choice(len(X_test), n_samples, replace=False)

    X_benchmark = X_test.iloc[idx]
    y_benchmark = y_test.iloc[idx]

    # Warm-up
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

    # Avaliação de desempenho
    y_pred = model.predict(X_benchmark)

    mae = mean_absolute_error(y_benchmark, y_pred)
    rmse = np.sqrt(np.mean((y_benchmark - y_pred) ** 2))
    r2 = r2_score(y_benchmark, y_pred)

    print("Benchmark concluído")
    print(f"Amostras: {n_samples}")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")
    print(f"Tempo médio: {np.mean(inference_times) * 1000:.2f} ms")
    print(f"Memória média: {np.mean(memory_usages):.2f} MB")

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


# =========================================================
# 15. EXECUÇÃO DO BENCHMARK
# =========================================================

results = []

for workload in [1.0, 0.5, 0.1]:
    results.append(
        benchmark_inference(
            model=best_model,
            X_test=X,
            y_test=y,
            workload=workload
        )
    )

results_df = pd.DataFrame(results)

print("\nBenchmark finalizado")
print(results_df)
