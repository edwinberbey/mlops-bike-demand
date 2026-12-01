# mlops-bike-demand

Pipeline MLOps local: entrena un modelo de demanda horaria de bicicletas, lo sirve con FastAPI,
detecta degradación con Evidently y reentrena/promueve con Airflow solo si el nuevo modelo es mejor.

> Estado: en construcción (Fase 0).

## Arquitectura
_(diagrama — Fase 6)_

## Cómo correrlo
_(make up — Fase 6)_

## Resultados
_(gráfico de MAE semanal antes y después del retrain — Fases 4 y 5)_

## Decisiones y trade-offs
_(Fase 6)_

## Siguientes pasos
- Kubeflow Pipelines en lugar de Airflow
- Deploy del mismo modelo en Azure ML (Managed Online Endpoint)

## Dataset
Fanaee-T, Hadi. (2013). Bike Sharing. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894 (CC BY 4.0)
