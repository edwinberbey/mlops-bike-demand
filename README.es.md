# mlops-bike-demand

[English](README.md) · **Español**

[![CI](https://github.com/edwinberbey/mlops-bike-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/edwinberbey/mlops-bike-demand/actions/workflows/ci.yml)

Pipeline MLOps local de punta a punta: un modelo de demanda horaria de bicicletas se sirve
con FastAPI, se monitorea semana a semana y Airflow lo reentrena con un gate
champion/challenger. Todo corre en Docker Compose (MLflow, Airflow 3, Postgres, API).

| | |
|---|---|
| **−68% de error fuera de muestra** | MAE 2012: **56.2** bicis/hora con la política de retrain vs **174.6** del modelo sin reentrenar. La política se eligió con 2011 y se reporta con 2012. |
| **DAG = simulación offline** | `python -m bike.audit`: **100 de 100** semanas con decisiones idénticas (MAE, disparo y promoción) entre el DAG de Airflow y la simulación offline que eligió la política. |
| **El gate importa** | 13 retrains en 2012, 12 promovidos y 1 rechazado. Con un disparador ingenuo, **40 de 96 challengers eran peores** que el modelo en producción y el gate los bloqueó. |

![MAE semanal](docs/img/offline_mae.png)

## Arquitectura

```mermaid
flowchart TB
    subgraph Airflow["Airflow 3.3.1 — DAG semanal"]
        S[simulate] --> M[monitor] --> D[decide] --> B{branch}
        B -- retrain --> T[train_challenger] --> P[evaluate_and_promote]
        B -- no --> K[skip_retrain]
    end
    S -- "POST /predict" --> API[FastAPI<br/>sirve @champion]
    S -- "predicción + real" --> PG[(Postgres<br/>predictions, retrain_log)]
    M -- "MAE, WAPE, drift" --> ML[(MLflow<br/>tracking + registry)]
    M -.-> EV[Evidently<br/>reporte HTML]
    T -- "registra versión" --> ML
    P -- "mueve @champion" --> ML
    P -- "POST /reload" --> API
    API -- "carga models:/bike-demand/N" --> ML
```

| Servicio | Versión | Rol |
|---|---|---|
| MLflow | 3.18.0 | Tracking, Model Registry con alias `@champion`, artifacts servidos por el server |
| Airflow | 3.3.1 (LocalExecutor) | DAG semanal con `catchup`, branch y TaskGroup de retrain |
| FastAPI | 0.136.3 | `/predict`, `/health`, `/model-info`, `/reload` (con token) |
| Evidently | 0.7.23 | Data drift de clima, como diagnóstico |
| Postgres | 16 | Backend de MLflow y Airflow, log de predicciones y decisiones |
| scikit-learn | 1.9.0 | RandomForest; modelos guardados con **skops** (no pickle) |

Todas las imágenes (la que entrena, la que sirve y el CI) instalan el mismo
`requirements/ml.lock` (135 paquetes), resuelto contra las constraints oficiales de Airflow.

## Cómo funciona

**Datos.** [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
horario (Washington D.C., 2011-2012, 17,379 filas). Producción se simula semana a semana:
el modelo v1 se entrena con las 3 primeras semanas de enero de 2011 y desde ahí cada semana
nueva llega a la API.

**Cada sábado el DAG procesa la semana que acaba de terminar (W):**

1. `simulate`: manda las horas de W a la API y guarda predicción + valor real.
2. `monitor`: calcula MAE y WAPE de W, más el drift de clima contra la ventana con la que se entrenó el modelo que sirvió esa semana. Todo queda en MLflow.
3. `decide`: retrain si pasaron **5 semanas** desde el último intento (promovido o no: un challenger rechazado también reinicia el conteo) o si el **WAPE > 35%**.
4. `train_challenger`: entrena con [W−3, W−1] y lo evalúa en W (ningún modelo vio W).
5. `evaluate_and_promote`: si el challenger mejora el MAE del champion en W por **≥ 5%**, mueve `@champion`, llama a `/reload` y verifica en `/health` que la API sirve la versión nueva.

**Garantías operativas.**

- **Idempotencia.** Re-ejecutar una semana no re-predice con un modelo que ya vio esa semana, no duplica runs de MLflow ni registra versiones nuevas del challenger.
- **Rollback.** Si `/reload` falla, el alias y la API vuelven a la versión anterior y la tarea falla de forma visible.
- **Invariante de serving.** Antes de predecir, `simulate` verifica que la API sirve exactamente el `@champion` del registry.
- **Contrato de entrada único.** `features.to_model_input()` lo usan el entrenamiento y la API. Mandar `"hr": 8` (entero) en JSON no rompe la firma `double` del modelo.
- **Auditoría.** `bike.audit` recalcula la política offline y la compara semana a semana con lo que hizo el DAG.

## Resultados

La política se eligió con **2011** (semanas 4-51) y se reporta con **2012** (semanas 52-103).
La regla de selección se fijó antes de ver los números.

| Política (gate 5%) | Retrains 2011 | MAE 2011 | Retrains 2012 | MAE 2012 |
|---|---|---|---|---|
| Modelo estático (v1) | 0 | 91.6 | 0 | 174.6 |
| Retrain siempre | 48 | 34.5 | 52 | 51.1 |
| Solo WAPE > 30% | 12 | 39.5 | 9 | 56.9 |
| Cada 5 semanas | 9 | 37.7 | 11 | 56.2 |
| **Cada 5 semanas o WAPE > 35%** | **13** | **35.3** | **13** | **56.2** |

**Lectura honesta.** La política híbrida ganó en 2011, pero en 2012 **empata** con un
calendario simple de cada 5 semanas. Lo que reduce el error es **reentrenar periódicamente
con un gate champion/challenger**. El disparador por error funciona como red de seguridad,
sin una mejora medible en este dataset.

## Decisiones y trade-offs

- **WAPE en vez de MAE absoluto para disparar.** La demanda crece ~5x de enero a verano. Un umbral en bicis/hora se disparaba en 96 de 101 semanas. El WAPE (MAE / demanda media) es estable: ~26%, el mismo con el que nació v1.
- **Drift como diagnóstico, no como alarma.** Con una referencia de 3 semanas, el drift de clima superó el 50% en 5 de 5 semanas, incluida la de **menor** error. No predice la degradación, así que se reporta pero no dispara nada.
- **Baseline contra el que se compara.** v1 en su holdout: MAE 13.9 contra 16.0 de una media por hora y día laboral (13% mejor). El MAE en train (4.9) es optimista por construcción; el OOB (9.7) es la estimación honesta.
- **La API no escribe en la base de datos.** El log de predicciones lo guarda quien llama, así una caída de Postgres no tumba el serving.
- **Carga por versión, no por alias.** La API resuelve `@champion` → `vN` y carga esa versión exacta, para que lo que reporta coincida con lo que sirve.
- **skops en vez de pickle.** MLflow 3.18 lo usa por defecto. Cargar un modelo no ejecuta código arbitrario, y los tipos confiables se declaran explícitamente.
- **v1 y v3 son el mismo modelo.** v3 se re-registró con las métricas de baseline y OOB, y `@champion` se movió a v3 con el motivo registrado en la versión.

## Limitaciones

- **Clima observado, no pronosticado.** En producción real el modelo recibiría pronósticos, así que las métricas son optimistas.
- **Feriados.** Una ventana de 3 semanas no aprende estacionalidad anual. En Navidad el WAPE pasa de 90% (208% en diciembre de 2012).
- **Etiquetas inmediatas.** El MAE de la semana se conoce al terminarla. Con etiquetas atrasadas, el drift tendría que hacer de proxy.
- **Una sola trayectoria.** Las diferencias chicas entre políticas están dentro del ruido.
- El dataset tiene horas faltantes: las semanas tienen entre 158 y 165 filas, no 168.

## Cómo correrlo

Requisitos: Docker con Compose v2.14 o mayor y ~8 GB de RAM para Docker. En Windows, el repo
va **dentro de WSL2**, no en `C:\`.

```bash
cp .env.example .env
# Generar secretos: POSTGRES_PASSWORD, AIRFLOW_JWT_SECRET, RELOAD_TOKEN
sed -i "s/^AIRFLOW_UID=.*/AIRFLOW_UID=$(id -u)/" .env

# MLflow :5000, Airflow :8080, API :8000
docker compose up -d --build

# Modelo inicial (v1 -> @champion) y la API lo carga
docker compose exec airflow-scheduler python -m bike.train
curl -X POST localhost:8000/reload \
  -H "X-Reload-Token: $(grep ^RELOAD_TOKEN= .env | cut -d= -f2-)"

# Producción simulada: el DAG procesa las semanas 4..BIKE_LAST_WEEK
# (.env.example trae 12 para una prueba rápida; 103 = dic 2012, ~1 h)
docker compose exec airflow-scheduler airflow dags unpause bike_weekly_pipeline

# Al terminar: ¿el DAG decidió lo mismo que la simulación offline?
docker compose exec airflow-scheduler python -m bike.audit
```

Otros comandos útiles:

```bash
# Comparar políticas
docker compose exec airflow-scheduler python -m bike.offline --grid
docker compose exec airflow-scheduler \
  bash -c "cd /opt/airflow && python -m pytest -q"
```

## Estructura

```
src/bike/      config, data, features, train, evaluate, registry,
               store (Postgres), simulate, monitor (Evidently), offline, pipeline, audit
api/           FastAPI que sirve @champion
airflow/dags/  weekly_pipeline.py (orquesta bike.pipeline)
tests/         36 tests: sqlite + datos sintéticos, sin servicios externos
infra/         Dockerfile de MLflow, init de Postgres
requirements/  ml.lock (todas las imágenes), constraints de Airflow, dev.txt
```

## Siguientes pasos

- **Azure ML.** Registry compatible con MLflow, Managed Online Endpoint en lugar de la API y Azure ML pipelines o Data Factory en lugar de Airflow.
- **Kubeflow Pipelines** como alternativa a Airflow sobre Kubernetes.
- Features de calendario anual y feriados, o una ventana de entrenamiento más larga.
- Rollout con varias réplicas: polling del alias con un readiness gate, en lugar de `/reload` push.

## Preguntas que este proyecto responde

- **¿Qué pasa si el valor real llega con 2 semanas de atraso?** El disparador por error se atrasa igual. Queda el calendario, y el drift (que aquí no predijo el error) habría que validarlo como proxy antes de confiar en él.
- **¿La comparación champion vs challenger es justa?** Ambos se evalúan en la misma semana W, que ninguno vio. El challenger solo usa [W−3, W−1].
- **¿Cómo se reproduce la versión N en 6 meses?** Cada run guarda `git_sha`, `data_sha256`, la ventana de entrenamiento y la semilla, y todas las imágenes comparten `ml.lock`.

---

Dataset: Fanaee-T, Hadi (2013). *Bike Sharing*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894 (CC BY 4.0)
