# Detección de URLs de Phishing Mediante Machine Learning (Random Forest y LightGBM)

Actividad de Investigación Formativa — Inteligencia Artificial (SIS070), 2026-II, Universidad Andina del Cusco.

Proyecto **independiente** del repositorio de la tesis (`Modelo_ML`): no comparte código ni carpetas con él, aunque aborda el mismo problema (detección de phishing) con el mismo dataset.

Informe completo: [`Informe_Proyecto_Final_IF.docx`](Informe_Proyecto_Final_IF.docx).

---

## Resultados reales (resumen)

Tras una búsqueda aleatoria de hiperparámetros (`RandomizedSearchCV`, 30 iteraciones, validación cruzada estratificada de 5 pliegues) y la fijación del umbral de decisión en el punto que produce una tasa de falsos positivos (FPR) cercana a **1.36 %** (criterio fijado por el docente, con respaldo en el antecedente nacional de Villegas Cubas, 2021), se comparó Random Forest contra LightGBM:

| Métrica (validación, al FPR objetivo) | Random Forest | LightGBM |
|---|---|---|
| Umbral de decisión | 0.8260 | 0.9353 |
| Precisión | 97.50% | 97.37% |
| Recall | 50.41% | 52.17% |
| ROC-AUC | 0.9372 | **0.9440** |
| FPR | 1.18% | 1.29% |

**LightGBM** fue seleccionado como modelo final (mayor ROC-AUC y recall, con precisión prácticamente empatada). Evaluado una única vez sobre el conjunto de prueba independiente (1,761 URLs, nunca antes vistas):

| Métrica | Validación | Prueba (nunca antes vista) |
|---|---|---|
| Precisión | 97.37% | **98.86%** |
| Recall (phishing) | 52.17% | 49.37% |
| Accuracy | 76.50% | 74.45% |
| F1-score | 67.94% | 65.86% |
| ROC-AUC | 0.9440 | 0.9369 |
| FPR | 1.29% | **0.57%** |
| Matriz de confusión (VN/FP/FN/VP) | 920/12/407/444 | 877/5/445/434 |

De las 882 URLs legítimas del conjunto de prueba, el modelo bloqueó erróneamente solo **5**.

**Explicabilidad (SHAP / TreeSHAP):** las características con mayor influencia en las decisiones del modelo fueron, en orden: `nb_www`, `phish_hints`, `domain_in_brand`, `length_hostname`, `nb_hyphens` — consistentes con patrones conocidos de ingeniería social en URLs de phishing (ausencia de subdominio estándar, palabras clave sospechosas, imitación de marcas).

![Curvas de aprendizaje](reports/figures/fig_curvas_aprendizaje.png)
![Matriz de confusión y curva ROC en prueba](reports/figures/fig_evaluacion_test.png)
![Explicabilidad SHAP](reports/figures/fig_shap_global.png)

Resultados completos y trazables en [`reports/metrics/evaluacion_test.json`](reports/metrics/evaluacion_test.json), [`reports/metrics/busqueda_lightgbm.csv`](reports/metrics/busqueda_lightgbm.csv) / [`busqueda_random_forest.csv`](reports/metrics/busqueda_random_forest.csv), y capturas reales en [`reports/capturas/`](reports/capturas).

---

## Qué pide la guía del curso, y dónde se resuelve aquí

| Punto de la guía | Unidad | Dónde se resuelve |
|---|---|---|
| 1. Título del proyecto | 2 | Informe |
| 2. Planteamiento del problema y objetivos | 2 | Informe, apartado 1 |
| 3. Análisis Exploratorio de Datos (EDA) | 2 | `notebooks/01_eda.ipynb` |
| 4. Preprocesamiento y partición de datos | 2 | `notebooks/02_preprocesamiento.ipynb` |
| 5. Diseño preliminar o selección del modelo | 2 | `notebooks/03_diseno_modelo.ipynb` |
| 6. Implementación y configuración del entrenamiento | 3 | `notebooks/04_entrenamiento.ipynb` |
| 7. Resultados y evaluación del modelo | 3 | `notebooks/05_evaluacion.ipynb` |
| 8. Discusión y conclusiones | 3 | Informe, apartados 4-5 |
| 9. Referencias bibliográficas | 3 | Informe, apartado 7 |

## Dataset

*Web page phishing detection* (Hannousse y Yahiouche, 2021), Mendeley Data, DOI [10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3). 11,430 URLs balanceadas (50/50), 87 características. Este proyecto usa únicamente las 56 columnas de estructura y sintaxis de la URL (ver `config/config.yaml`); las 31 restantes (contenido de página y servicios externos) no se usan, porque exigirían descargar cada sitio o consultar servicios de terceros.

El CSV no se versiona en este repositorio (ver `.gitignore`); descárgalo desde Mendeley Data y colócalo en `data/raw/dataset_phishing.csv`.

## Interfaz funcional mínima

```powershell
cd src
python -m ia_project.demo --n 5 --seed 7
```

Carga el modelo final ya entrenado (`models/modelo_final.joblib`) y su umbral (`models/modelo_final_umbral.json`), clasifica URLs de prueba ya caracterizadas y explica cada decisión con SHAP. No extrae características de una URL en bruto (ver limitaciones en el informe, apartado 1.3).

## Estructura

```
IF/
├── Informe_Proyecto_Final_IF.docx
├── config/config.yaml          # rutas, columnas, semilla
├── data/{raw,processed}/       # no versionado (ver .gitignore)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocesamiento.ipynb
│   ├── 03_diseno_modelo.ipynb      # Unidad 2: solo diseño, no entrena
│   ├── 04_entrenamiento.ipynb      # Unidad 3: búsqueda de hiperparámetros
│   └── 05_evaluacion.ipynb         # Unidad 3: umbral, evaluación final, SHAP
├── src/ia_project/
│   ├── data.py            # carga del CSV y config.yaml
│   ├── preprocessing.py   # limpieza, partición por dominio, reportes
│   ├── models.py          # búsqueda de hiperparámetros, umbral por FPR, evaluación
│   └── demo.py            # interfaz funcional mínima (línea de comandos)
├── models/                 # modelo final (.joblib, no versionado) + umbral (.json)
├── reports/{figures,metrics,capturas}/
└── tests/
```

## Cómo instalar y correr

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q
```

Corre los notebooks en orden (01 → 05). El 03 no entrena nada: es la entrega de diseño de la Unidad 2. El 04 y el 05 sí entrenan y evalúan, y son la entrega de la Unidad 3.

## Referencias principales

Hannousse y Yahiouche (2021); Villegas Cubas (2021); Araujo et al. (2023); Duarte et al. (2025); Moncada Vargas (2020); Sahingoz et al. (2024); Wilk-Jakubowski et al. (2025); Albán Toapanta et al. (2022); Marchand-Niño y Vargas-Malca (2023). Lista completa en formato APA 7.ª edición en el informe, apartado 7.
