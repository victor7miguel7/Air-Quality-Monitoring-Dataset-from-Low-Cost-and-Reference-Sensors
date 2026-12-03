[![DOI](https://zenodo.org/badge/github/1143318778.svg)](https://doi.org/10.5281/zenodo.24764020)
# Machine Learning Calibration of Low-Cost Sensors for Urban Air Quality Monitoring in a Data-Scarce Tropical City  — Data and code

Co-located measurements of a low-cost particulate-matter monitoring station (**MMQAR**) and an **IQAir AirVisual Outdoor** station in Recife, Brazil (July and October 2025), together with the code used to build the dataset, train and validate the AQI-estimation models, and benchmark them on a Raspberry Pi 3 Model B.

---

## 1. Repository structure

```
Projeto-TCC/
├── README.md
├── Dados IQAIR_Julho_25.csv                                   raw IQAir, July 2025
├── Dados IQAIR_outubro.csv                                    raw IQAir, October 2025
├── Dados MMQAR_sensirion_externo-F21_IFPE -2025-08-0513_4413_44_22.csv   raw MMQAR, July 2025 (corrected export)
├── Dados_Sensor MMQAR_IFPE_F21_Externo.csv                    raw MMQAR, Sep 22 - Oct 23, 2025 (corrected export)
├── dataset_limpo.csv                                          final dataset used in all experiments
├── contagem_amostras.csv                                      number of rows after each processing step
├── etapa1_4_limpeza.ipynb                                     builds dataset_limpo.csv and contagem_amostras.csv
├── etapa3_precisao.ipynb                                      accuracy experiments (scenarios A-D), ablation, plots; exports para_raspberry/
├── resultados/                                                outputs of etapa3_precisao.ipynb
├── para_raspberry/                                            files exported for the Raspberry Pi benchmark (see section 6)
└── rasp_bench/                                                folder that was copied to and run on the Raspberry Pi
    ├── etapa4_treinar_no_rpi.py                               retrains the scenario-B models on the Raspberry Pi
    ├── etapa4_benchmark_rpi.py                                latency / memory benchmark
    ├── para_raspberry/                                        copy of the exported inputs
    └── resultados_rpi/                                        benchmark outputs (latency, memory, environment)
```

Note: `para_raspberry/` at the root is the output of `etapa3_precisao.ipynb` (section 12); `rasp_bench/para_raspberry/` is the same content, copied to the Raspberry Pi together with the two scripts. Trained model files (`*.joblib`) are **not** included: they are regenerated on the device by `etapa4_treinar_no_rpi.py`, because serialized scikit-learn models are not portable across library versions.

---

## 2. Time zone, units and conventions (read this first)

- **All timestamps are in UTC.** Recife local time is UTC−3.
- MMQAR files provided here are the **corrected exports**: values are already in physical units (µg/m³, %, °C, ppm) and timestamps are in UTC.
- IQAir exports are in UTC (column `Datetime_start(UTC)`, format `MM/DD/YYYY HH:MM`), one row per minute.
- A *reading* is one MMQAR message (all variables of the same message share the same `group`). The MMQAR sampling interval is about 60 s; IQAir records one value per minute.
- **AQI definition.** `AQI US` is the value exported by the IQAir station (it was **not** computed by the authors). It corresponds to the 1-minute PM2.5 concentration converted with the 2024 EPA breakpoint table (concentration truncated to 1 decimal, AQI rounded to an integer), **without NowCast**. This is an adaptation of the official definition, which uses a 24-hour average.

| PM2.5 (µg/m³) | AQI |
|---|---|
| 0.0 – 9.0 | 0 – 50 |
| 9.1 – 35.4 | 51 – 100 |
| 35.5 – 55.4 | 101 – 150 |
| 55.5 – 125.4 | 151 – 200 |
| 125.5 – 225.4 | 201 – 300 |
| 225.5 – 325.4 | 301 – 500 |

Within each band: AQI = (AQI_high − AQI_low) / (PM_high − PM_low) × (PM − PM_low) + AQI_low.

- **AQI categories** used in the per-category results: Good (≤ 50), Moderate (51–100), USG – unhealthy for sensitive groups (101–150), Unhealthy (151–200), Very unhealthy+ (> 200).
- The IQAir station is used as a **reference/comparator sensor**; it is not a regulatory reference method.

---

## 3. Final dataset: `dataset_limpo.csv`

One row per minute (UTC): the MMQAR readings inside each minute are averaged and joined with the IQAir record of the same minute. **51,543 rows**: July 2025 (28,371 minutes, 2025-07-05 to 2025-07-31) and October 2025 (23,172 minutes, 2025-10-05 to 2025-10-23).

| Column | Unit | Description |
|---|---|---|
| `minute` | UTC | Minute of the observation. Used only to split the data (by month and by day); **not** a model feature. |
| `pm1` | µg/m³ | Particulate matter ≤ 1 µm (MMQAR). |
| `pm2_5` | µg/m³ | Particulate matter ≤ 2.5 µm (MMQAR). |
| `pm4` | µg/m³ | Particulate matter ≤ 4 µm (MMQAR). |
| `pm10` | µg/m³ | Particulate matter ≤ 10 µm (MMQAR). |
| `co2` | ppm | CO2 concentration (MMQAR). |
| `umidade` | % | Relative humidity (MMQAR). |
| `temperatura` | °C | Air temperature (MMQAR). |
| `AQI_US` | – | US AQI reported by the IQAir station for the same minute. **Prediction target.** |
| `iq_pm25` | µg/m³ | PM2.5 reported by the IQAir station. Used only to check that the EPA table reproduces the IQAir AQI; **not** a model feature. |
| `periodo` | – | `julho` or `outubro`. Used to define the temporal validation scenarios. |

Model features: `pm1, pm2_5, pm4, pm10, co2, umidade, temperatura` (7 features). Latitude, longitude and time are not used.

---

## 4. Raw files

| File | Content |
|---|---|
| `Dados MMQAR_sensirion_externo-F21_IFPE -2025-08-0513_4413_44_22.csv` | MMQAR, 2025-07-05 00:01 to 2025-08-05 16:43 (UTC). 35,035 readings. |
| `Dados_Sensor MMQAR_IFPE_F21_Externo.csv` | MMQAR, 2025-09-22 00:00 to 2025-10-23 19:28 (UTC). 30,505 readings. **There is no MMQAR data between 2025-09-27 (09:25) and 2025-10-05.** |
| `Dados IQAIR_Julho_25.csv` | IQAir, 2025-07-01 03:00 to 2025-08-01 02:59 (UTC, column `Datetime_start(UTC)`). |
| `Dados IQAIR_outubro.csv` | IQAir, 2025-10-01 03:00 to 2025-11-01 02:59 (UTC, column `Datetime_start(UTC)`). |

**MMQAR raw format.** Long format: one row per variable per message. Relevant columns: `variable` (`pm1`, `pm2_5`, `pm4`, `pm10`, `co2`, `umidade`, `temperatura`), `value`, `group` (message identifier shared by all variables of a reading) and `time` (UTC, ISO 8601). The September/October file has each line wrapped in quotes with doubled inner quotes; `etapa1_4_limpeza.ipynb` contains the parser used to read it. Some rows (variable `location`) carry the station coordinates, stored as `[longitude, latitude]`. The station is located at approximately 8.058551° S, 34.951200° W (latitude −8.058551, longitude −34.951200; Recife, Brazil).

**IQAir raw format.** One row per minute with, among others: `Datetime_start(UTC)`, `AQI US`, `PM2.5 (ug/m3)`, `PM10 (ug/m3)`, `PM1 (ug/m3)`, `CO2 (ppm)`, `Temperature (Celsius)`, `Humidity (%)`. The CO, O3 and NO2 columns are empty. The July file contains one duplicated minute (averaged during processing).

---

## 5. Processing and sample counts

Run `etapa1_4_limpeza.ipynb` (reads the four raw files; writes `dataset_limpo.csv` and `contagem_amostras.csv`).

1. Each MMQAR reading (one `group`) becomes one row with the 7 variables.
2. **Date filter:** readings are kept only if they fall in July or October 2025 (UTC). This removes 2025-08-01 to 2025-08-05 and 2025-09-22 to 2025-09-27.
3. **Aggregation:** readings are averaged per minute.
4. **Join** with IQAir by minute (inner join); rows with any missing value are dropped.
5. **Cleaning rules:** PM1–PM10 in [0, 1000] µg/m³ (SPS30 limit), humidity in [0, 100] %, temperature in [15, 45] °C, CO2 in [0, 5000] ppm, and PM1 ≤ PM2.5 ≤ PM4 ≤ PM10. No row was removed by these rules.

| Step | Rows |
|---|---|
| Raw MMQAR file lines (July + Sep/Oct files) | 524,004 |
| Raw MMQAR readings (one per `group`) | 65,540 (35,035 July file + 30,505 Sep/Oct file) |
| After date filter (July and October, UTC) | 51,790 (July 28,552; October 23,238) |
| After aggregation per minute | 51,784 |
| After join with IQAir | 51,638 (146 minutes without an IQAir record) |
| After removing missing values | 51,543 (95 minutes with a missing variable) |
| After cleaning rules | 51,543 (0 removed) |

Overall, 241 of the 51,784 minutes (0.47%) were removed after aggregation.

---

## 6. Experiments (`etapa3_precisao.ipynb`) and results (`resultados/`)

Run `etapa3_precisao.ipynb` with `dataset_limpo.csv` in the same folder. It needs scikit-learn, XGBoost and LightGBM.

**Validation scenarios**

| Scenario | Training | Test |
|---|---|---|
| A (random) | 80% of the minutes, random split | 20% of the minutes |
| B (July → October) | all July | all October |
| C (October → July) | all October | all July |
| D (random days) | 75% of the days (both months), whole days | 25% of the days (both months), whole days |

All random choices use `random_state = 42`.

**Models:** direct conversion of the MMQAR PM2.5 with the EPA table (no training); linear regression; GAM (`SplineTransformer` + `Ridge`, fixed settings); Random Forest; XGBoost; LightGBM. For the last three, hyperparameters were searched with `RandomizedSearchCV` using **only the training data of each scenario**, with a cross-validation that groups by day (`GroupKFold`), scored by MAE.

**Outputs in `resultados/`**

| File | Content |
|---|---|
| `metricas_gerais.csv` | MAE, RMSE, R², bias (`vies` = mean of predicted − observed) per scenario and model, with `n_treino` and `n_teste`. |
| `metricas_por_categoria.csv` | MAE, RMSE and bias per AQI category (`categoria`) with the number of samples `n`. R² is not reported per category. |
| `hiperparametros.csv` | Search space (`espaco`), chosen values (`escolhido`), number of draws (`n_iter`) and cross-validation MAE (`MAE_cv`) per scenario and model. |
| `episodio_15jul.png` | Real vs. predicted AQI around the 2025-07-15 episode (AQI 334), scenarios A and C. |
| `cenarioC_sem_15jul.csv` | Scenario C metrics with and without 2025-07-15 (`_com` / `_sem`). |
| `ablacao_xgboost_A.csv` | XGBoost, scenario A: (a) 7 features, (b) PM only, (c) 7 features + `minute`. |
| `importancia_features.csv` / `.png` | `feature_importances_` and permutation importance of the best tree-based model, trained on the training set only. |
| `dispersao_pm25.png` / `dispersao_pm25_retas.csv` | Scatter plot of MMQAR PM2.5 vs. IQAir PM2.5 by month, with the regression line of each month. |
| `predicoes.pkl` | Python pickle: dictionary `(scenario, model)` → predictions (pandas Series indexed by the row position in `dataset_limpo.csv` sorted by `minute`). Load only in a trusted environment. |

---

## 7. Raspberry Pi benchmark (`rasp_bench/`)

Only time and memory are measured; accuracy is evaluated on the computer (section 6). The models of **scenario B** (trained on July) are used.

1. `etapa3_precisao.ipynb` (section 12) writes `para_raspberry/`: `hiperparametros_B.json` (chosen hyperparameters), `treino_B_julho.csv` (training data), `amostra_teste_B.csv` (1000 October minutes, 7 features), `amostra_predicoes_pc.csv` (predictions made on the computer, for a sanity check), `leituras_brutas_amostra.csv` (1000 raw MMQAR readings in long format, for the end-to-end measurement) and `versoes_pc.txt`.
2. On the Raspberry Pi, from the folder that contains `para_raspberry/` and the scripts:
   ```
   python3 etapa4_treinar_no_rpi.py     # retrains the models on the device with the same hyperparameters and seed
   python3 etapa4_benchmark_rpi.py      # measures latency and memory
   ```
3. Outputs in `rasp_bench/resultados_rpi/`:

| File | Content |
|---|---|
| `benchmark_latencia.csv` | Per model: one sample (1000 repetitions), batch of 1000 samples (30 repetitions) and end-to-end (parse raw lines → features → prediction; 1000 repetitions). Mean, median, standard deviation, p95, p99 and maximum in ms, and p99 as a percentage of the 60 s acquisition interval. 10 warm-up runs are discarded. |
| `benchmark_memoria.csv` | Size of the `.joblib` file, process memory (RSS) before/after loading the model, peak RSS, maximum difference between the Raspberry and computer predictions (`dif_max_vs_PC`), temperature and `get_throttled` after each model. |
| `ambiente_rpi.txt` | Device, memory, OS, CPU governor and clock, temperature, throttling status, library versions and background processes, at the start and at the end. |

Each model runs in a separate process, single thread (`OMP_NUM_THREADS=1`).

---

## 8. Software environment

| | Computer (accuracy experiments) | Raspberry Pi (benchmark) |
|---|---|---|
| Device | Intel Core i5-10210U @ 1.60 GHz, 12 GB DDR4 RAM, Windows 11 | Raspberry Pi 3 Model B Rev 1.2, ~1 GB RAM, Debian 10 (buster) |
| Python | 3.11.9 | 3.7.3 |
| NumPy | 1.26.3 | 1.21.6 |
| scikit-learn | 1.5.1 | 1.0.2 |
| XGBoost | 1.6.2 | 1.6.2 |
| LightGBM | 4.6.0 | 4.6.0 |
| joblib | 1.4.2 | 1.0.1 |

The two environments differ because the Raspberry Pi runs an older Python, which limits the versions of NumPy, scikit-learn and joblib that can be installed. For that reason the models were retrained on the device with the same hyperparameters and seed, instead of copying serialized models.

---
