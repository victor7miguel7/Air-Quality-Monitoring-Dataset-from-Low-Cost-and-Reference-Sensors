#!/usr/bin/env python3
"""Etapa 4 - Benchmark no Raspberry Pi (so tempo e memoria; a precisao ja foi medida no PC).

Rodar a partir da pasta que contem:  para_raspberry/  e este script.
    python3 etapa4_benchmark_rpi.py

Saidas em ./resultados_rpi/ :
    ambiente_rpi.txt           ambiente (inicio e fim do benchmark)
    benchmark_latencia.csv     uma amostra, lote de 1000 e ponta a ponta, por modelo
    benchmark_memoria.csv      tamanho do .joblib, memoria (RSS) antes/depois de carregar o modelo (bibliotecas ja importadas), pico, temperatura
Cada modelo roda em um processo separado (memoria limpa), com 1 thread.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                                   # 1 thread, como no experimento original
import csv, gc, json, platform, subprocess, time
import numpy as np

PASTA = "para_raspberry"
OUT = "resultados_rpi"
REPS_UMA, REPS_LOTE, REPS_E2E, WARMUP = 1000, 30, 1000, 10
FEATURES = ["pm1", "pm2_5", "pm4", "pm10", "co2", "umidade", "temperatura"]
MODELOS = ["Conversao_direta", "Regressao_linear", "GAM", "RandomForest", "XGBoost", "LightGBM"]
FAIXAS = {"pm1": (0, 1000), "pm2_5": (0, 1000), "pm4": (0, 1000), "pm10": (0, 1000),
          "umidade": (0, 100), "temperatura": (15, 45)}   # mesmas regras de limpeza da Etapa 1.4


# ---------------------------------------------------------------- utilitarios
def sh(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        return (r.stdout + r.stderr).strip() or "(vazio)"
    except Exception as e:
        return f"(indisponivel: {e})"

def vcgencmd(arg):
    return sh(f"vcgencmd {arg}")

def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        with open("/proc/self/status") as f:                # alternativa sem psutil
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 1e3
    return float("nan")

def pico_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3   # KB -> MB (Linux)

def estat(tempos_ms):
    t = np.asarray(tempos_ms, float)
    return dict(media_ms=t.mean(), mediana_ms=float(np.median(t)), desvio_ms=t.std(),
                p95_ms=float(np.percentile(t, 95)), p99_ms=float(np.percentile(t, 99)), max_ms=t.max())

def medir(modelo, X_amostra, repeticoes):
    for _ in range(WARMUP):                                 # aquecimento, descartado
        modelo.predict(X_amostra)
    tempos = []
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        modelo.predict(X_amostra)
        tempos.append((time.perf_counter() - t0) * 1000)
    return estat(tempos)


# ---------------------------------------------------------------- baseline sem treino
BP = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
      (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]

class ConversaoDireta:
    def predict(self, X):
        pm = np.floor(np.asarray(X)[:, 1] * 10) / 10        # coluna 1 = pm2_5
        aqi = np.full(pm.shape, np.nan)
        for lo, hi, a_lo, a_hi in BP:
            m = (pm >= lo) & (pm <= hi + 0.0999)
            aqi[m] = (a_hi - a_lo) / (hi - lo) * (pm[m] - lo) + a_lo
        aqi[pm > 325.4] = 500
        return np.rint(aqi)


# ---------------------------------------------------------------- dados de teste
def carregar_amostra():
    with open(f"{PASTA}/amostra_teste_B.csv") as f:
        r = csv.DictReader(f)
        return np.array([[float(l[c]) for c in FEATURES] for l in r])

def carregar_mensagens():
    """Linhas brutas do MMQAR (formato longo: uma linha por variavel), agrupadas por mensagem (group)."""
    msgs, ordem = {}, []
    with open(f"{PASTA}/leituras_brutas_amostra.csv", encoding="utf-8") as f:
        next(f)                                             # cabecalho
        for ln in f:
            g = ln.rstrip("\n").split(",")[2]
            if g not in msgs:
                msgs[g] = []; ordem.append(g)
            msgs[g].append(ln)
    return [msgs[g] for g in ordem]                         # lista de mensagens (lista de linhas de texto)

def pre_processar(linhas):
    """Linhas brutas de uma leitura -> vetor de features (valida faixas)."""
    vals = {}
    for ln in linhas:
        p = ln.split(",")
        vals[p[0]] = float(p[1])
    x = [vals[c] for c in FEATURES]                         # KeyError se faltar variavel
    for c, v in zip(FEATURES, x):
        if c in FAIXAS and not (FAIXAS[c][0] <= v <= FAIXAS[c][1]):
            raise ValueError(f"{c} fora da faixa: {v}")
    return np.array([x])


# ---------------------------------------------------------------- processo de um modelo
def worker(nome):
    import joblib
    X = carregar_amostra()
    msgs = carregar_mensagens()
    for _lib in ("sklearn", "xgboost", "lightgbm"):          # importa antes, para o delta medir so o modelo
        try:
            __import__(_lib)
        except Exception:
            pass
    gc.collect()
    rss_antes = rss_mb()
    if nome == "Conversao_direta":
        modelo, tam_mb = ConversaoDireta(), None
    else:
        caminho = f"{PASTA}/{nome}.joblib"
        tam_mb = os.path.getsize(caminho) / 1e6
        modelo = joblib.load(caminho)
        if hasattr(modelo, "set_params") and "n_jobs" in modelo.get_params():
            modelo.set_params(n_jobs=1)
    gc.collect()
    rss_depois = rss_mb()

    # confere que as previsoes batem com as do PC (mesmas versoes de biblioteca)
    dif = None
    try:
        with open(f"{PASTA}/amostra_predicoes_pc.csv") as f:
            r = csv.DictReader(f)
            ref = np.array([float(l[nome]) for l in r]) if nome in r.fieldnames else None
        if ref is not None:
            dif = float(np.max(np.abs(np.asarray(modelo.predict(X)).ravel() - ref)))
    except Exception:
        pass

    res = []
    uma = medir(modelo, X[0:1], REPS_UMA);   res.append(dict(tipo="uma_amostra", repeticoes=REPS_UMA, **uma))
    lote = medir(modelo, X[:1000], REPS_LOTE); res.append(dict(tipo="lote_1000", repeticoes=REPS_LOTE, **lote))

    # ponta a ponta: parse das linhas brutas -> features -> predict
    for i in range(WARMUP):
        modelo.predict(pre_processar(msgs[i % len(msgs)]))
    tempos = []
    for i in range(REPS_E2E):
        t0 = time.perf_counter()
        modelo.predict(pre_processar(msgs[i % len(msgs)]))
        tempos.append((time.perf_counter() - t0) * 1000)
    e2e = estat(tempos); e2e["pct_do_intervalo_60s_p99"] = e2e["p99_ms"] / 60000 * 100
    res.append(dict(tipo="ponta_a_ponta", repeticoes=REPS_E2E, **e2e))

    temp = vcgencmd("measure_temp"); thr = vcgencmd("get_throttled")
    print(json.dumps(dict(modelo=nome, tamanho_joblib_MB=tam_mb, rss_antes_MB=rss_antes, rss_depois_MB=rss_depois,
                          delta_MB=rss_depois - rss_antes, pico_rss_MB=pico_mb(), dif_max_vs_PC=dif,
                          temp_fim=temp, throttled_fim=thr, latencias=res)))


# ---------------------------------------------------------------- orquestrador
def ambiente(titulo):
    linhas = [f"===== {titulo} ({time.strftime('%Y-%m-%d %H:%M:%S')}) =====",
              "modelo do aparelho : " + sh("cat /proc/device-tree/model; echo"),
              "memoria            :\n" + sh("free -h"),
              "sistema            : " + sh("cat /etc/os-release | head -2").replace("\n", " | "),
              "nucleos (nproc)    : " + sh("nproc"),
              "governor           : " + sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
              "clock da CPU       : " + vcgencmd("measure_clock arm"),
              "temperatura        : " + vcgencmd("measure_temp"),
              "get_throttled      : " + vcgencmd("get_throttled"),
              "threads (env)      : OMP_NUM_THREADS=" + os.environ.get("OMP_NUM_THREADS", "?"),
              "python             : " + sys.version.replace("\n", " ")]
    for pacote in ("numpy", "sklearn", "xgboost", "lightgbm", "joblib", "psutil"):
        try:
            m = __import__(pacote); linhas.append(f"{pacote:19s}: {m.__version__}")
        except Exception as e:
            linhas.append(f"{pacote:19s}: nao instalado ({type(e).__name__})")
    linhas.append("processos em segundo plano (top 5 por CPU):\n" + sh("ps -eo pcpu,pmem,comm --sort=-pcpu | head -6"))
    return "\n".join(linhas) + "\n"

def main():
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/ambiente_rpi.txt", "w") as f:
        f.write(ambiente("INICIO"))
        if os.path.exists(f"{PASTA}/versoes_pc.txt"):
            f.write("\nversoes no PC (devem ser iguais as daqui):\n" + open(f"{PASTA}/versoes_pc.txt").read())
    print(open(f"{OUT}/ambiente_rpi.txt").read())

    lat, mem = [], []
    for nome in MODELOS:
        if nome != "Conversao_direta" and not os.path.exists(f"{PASTA}/{nome}.joblib"):
            print(f"[aviso] {nome}.joblib nao encontrado; pulando"); continue
        print(f"--- {nome} ...", flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--modelo", nome], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[erro] {nome}:\n{r.stderr[-1500:]}"); continue
        d = json.loads(r.stdout.strip().splitlines()[-1])
        for x in d.pop("latencias"):
            lat.append(dict(modelo=nome, **x))
        mem.append(d)
        e = [x for x in lat if x["modelo"] == nome and x["tipo"] == "ponta_a_ponta"][-1]
        print(f"    ponta a ponta: mediana {e['mediana_ms']:.2f} ms | p99 {e['p99_ms']:.2f} ms "
              f"({e['pct_do_intervalo_60s_p99']:.4f}% de 60 s)", flush=True)

    cols_l = ["modelo", "tipo", "repeticoes", "media_ms", "mediana_ms", "desvio_ms", "p95_ms", "p99_ms", "max_ms", "pct_do_intervalo_60s_p99"]
    with open(f"{OUT}/benchmark_latencia.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_l); w.writeheader()
        for x in lat: w.writerow({k: x.get(k, "") for k in cols_l})
    cols_m = ["modelo", "tamanho_joblib_MB", "rss_antes_MB", "rss_depois_MB", "delta_MB", "pico_rss_MB", "dif_max_vs_PC", "temp_fim", "throttled_fim"]
    with open(f"{OUT}/benchmark_memoria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_m); w.writeheader()
        for x in mem: w.writerow({k: x.get(k, "") for k in cols_m})
    with open(f"{OUT}/ambiente_rpi.txt", "a") as f:
        f.write("\n" + ambiente("FIM (confira se get_throttled e 0x0)"))
    print("\nFim. Resultados em ./%s/  (confira get_throttled no fim de ambiente_rpi.txt)" % OUT)

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--modelo":
        worker(sys.argv[2])
    else:
        main()
