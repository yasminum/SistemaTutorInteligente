# Sistema de Tutoría Inteligente Adaptativa (DRL) — Versión Congelada `v1.4-final` (Semana 14)

**Grupo 2 · Maestría en Inteligencia Artificial · UNI (FIIS)**  
*Proyecto de Investigación II — Docente: Dr. Glen Dario Rodríguez Rafael · Asesora: Mg. Ing. María Fernanda Tejada Begazo*  
*Rama de cierre experimental: `feat/semana14-resultados-finales-y-tarjetas` (resultados congelados, slicing univariado, latencia/SLO, Model Card y Data Card)*

[![Demo en Vivo (Vercel)](https://img.shields.io/badge/Demo_en_Vivo-tutor--lector--pe.vercel.app-4F46E5)](https://tutor-lector-pe.vercel.app)
[![Open In Colab (Semana 14)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yasminum/SistemaTutorInteligente/blob/feat/semana14-resultados-finales-y-tarjetas/notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb)
![Pruebas de fuga y contrato](https://img.shields.io/badge/tests_unitarios-7%2F7_PASS-00B3A4)
![Sin oráculo](https://img.shields.io/badge/Final_S14_sin_%CE%B8*-100.4%25_Or%C3%A1culo_(%2B0.0413)-EA580C)
![Con oráculo](https://img.shields.io/badge/Final_S14_con_%CE%B8*-132.5%25_Or%C3%A1culo_(%2B0.0545)-16A34A)
![SLO](https://img.shields.io/badge/SLO_675_alumnos-p95_33.2ms_%3C_150ms-2B7BBA)

---

## 1. Resumen cuantitativo congelado (`v1.4-final`, confirmatoria en 30 particiones vírgenes y BKT externo)

Todos los modelos comparten el mismo protocolo de comparación justa: banco versionado de `30` textos × `10` ítems IRT-3PL (`bank_seed = 2026`, SHA-256 `07ed76f0…d4706`), validación `GroupKFold(n_splits=5)` con `5/5` pruebas anti-fuga (`L1–L5 PASS`), selección exclusiva en desarrollo (`fold_seed = 2026`) y evaluación confirmatoria de un solo uso sobre **`n = 30` particiones vírgenes** (`fold_seed = 2027, 2028, 2029`) y sobre un simulador externo **Bayesian Knowledge Tracing (BKT)** sin reentrenar.

| Política / Versión | Usa $\theta^*$ | $\mathrm{LG}_{\mathrm{sim}}$ ($n=30$ vírgenes) | % Oráculo ZPD (`+0.0411`) | Cohorte institucional ($675 \times 5$ folds $= 3\,375$ ep.) | BKT externo | Estado |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `BAU: Currículo fijo` | No | `−0.0299` (estándar) | `−72.7 %` | `−0.0530 [−0.0583, −0.0480]` | `+0.0528` | Referencia escolar |
| `FS0_raw13` (PPO crudo) | Sí | `−0.0062 ± 0.0194` | `−15.2 %` | — | — | Baseline inicial |
| `FS1_zpd4` (17 rasgos) | Sí | `+0.0082 ± 0.0194` | `20.0 %` | — | — | Sprint 2 |
| `D2_base` (Semana 10) | Sí | `+0.0162 ± 0.0170` | `39.5 %` | — | `+0.1131` | Confirmatoria S10 |
| `Poly2_NoZPD` (sin regla ZPD) | Sí | `+0.0084 ± 0.0124` | `20.4 %` | — | `+0.1007` | Control circularidad |
| `S12_BayesianIRT_Pretest9` | No | `+0.0377 ± 0.0169` | `91.7 %` | — | `+0.1409` | Cierra HE3/HE4 |
| `S12_D2_L2_Opt` (`L2 = 0.90`) | Sí | `+0.0493 ± 0.0201` | `120.0 %` | `+0.0293 [+0.0239, +0.0345]` | `+0.1409` | Baseline estable S12 |
| **`Final_S14_SinOraculo`** | **No** | **`+0.0413 ± 0.0174`** | **`100.4 %`** | **`+0.0189 [+0.0135, +0.0241]`** | **`+0.1409`** | **Candidato final de aula** |
| **`Final_S14_ConOraculo`** | **Sí** | **`+0.0545 ± 0.0185`** | **`132.5 %`** | **`+0.0353 [+0.0299, +0.0405]`** | **`+0.1409`** | **Techo superior** |

* **Slicing univariado y puente institucional (`675` alumnos × `5` folds = `3 375` episodios, 7 variables):** el `98.5 %` de los `675` estudiantes supera al currículo fijo BAU ($d_{\mathrm{ANCOVA}} = 0.61$); la regresión múltiple (`R²_LG = 0.788`, `R²_err = 0.179`) confirma que el olvido ($\beta = -0.523$, $\Delta R^2 = 0.271$) y la plasticidad ($\beta = +0.409$, $\Delta R^2 = 0.166$) gobiernan la ganancia `LG`, la baja lectura crítica ($\beta_{\mathrm{err}} = -0.316$, $\Delta R^2 = 0.099$) concentra los errores y el escudo CMDP neutraliza la fatiga ($\beta_{\mathrm{LG}} = -0.010$, $\Delta R^2 = 0.000$). La simulación Monte Carlo ANCOVA (`ICC = 0.03`) respalda declarar **`N = 675` como población institucional** y **`n = 120`–`180` (4–6 aulas intactas)** como muestra mínima con potencia $\ge 80\,\%$.
* **Latencia operativa y capacidad institucional (CPU local, sin GPU):** `542` parámetros congelados, `36.54 KB` de pico RAM en inferencia, `p50 / p95 = 0.077 / 0.142 ms` individual (`1 056×` bajo SLO `150 ms`), `p95 = 5.20 ms` para `100` alumnos, **`p95 = 33.19 ms`** para los `675` alumnos simultáneos en 1 hilo CPU y **`p95 = 0.38 ms`** vectorizado (`batch = 32`, `0.0 %` errores).

---

## 2. Trazabilidad semanal de ramas y entregables

| Semana / Etapa | Rama en GitHub | Artefactos principales en el repositorio | Resultado clave |
| :--- | :--- | :--- | :--- |
| **Sem. 4 — EDA** | `eda` | [`notebooks/01_EDA.ipynb`](notebooks/01_EDA.ipynb) · [`figures/eda/`](figures/eda/) | Caracterización de `300` ítems IRT-3PL y auditoría inicial de datos |
| **Sem. 5 — FE** | `feature-engineering` | [`src/feature_engineering.py`](src/feature_engineering.py) · [`src/leakage_checks.py`](src/leakage_checks.py) | Señales relacionales ZPD y `5/5 PASS` anti-fuga (`L1–L5`) |
| **Sem. 6 — Poda** | `data-centric-audit-and-pruning` | [`notebooks/02_Feature_Engineering.ipynb`](notebooks/02_Feature_Engineering.ipynb) | Eliminación de `8` columnas sin varianza y reducción de colinealidad |
| **Sem. 7 — Diagnósticos** | `feat/variable-importance-and-consistency-matrix` | [`notebooks/03_Importancia_Variables_y_Matriz_Consistencia.ipynb`](notebooks/03_Importancia_Variables_y_Matriz_Consistencia.ipynb) · [`docs/matriz_consistencia.md`](docs/matriz_consistencia.md) | `ΔAUC`, `\|SHAP\|`, `VIF <= 2.125` y matriz de consistencia |
| **Sem. 8–9 — Saneamiento e Informe** | `feat/hyperparameter-optimization` | [`docs/Informe_Parcial_PI2_UNI_Grupo2_Academica_FINAL.pdf`](docs/Informe_Parcial_PI2_UNI_Grupo2_Academica_FINAL.pdf) · [`docs/informe_parcial_uni_grupo2.tex`](docs/informe_parcial_uni_grupo2.tex) | Errata formalizada y consolidación de evidencia reproducible |
| **Sem. 10 — Confirmatoria** | `feat/confirmatory-eval` | [`run_confirmatory_virgen.py`](run_confirmatory_virgen.py) · [`data/results/runs_virgen.json`](data/results/runs_virgen.json) | `30` corridas en particiones vírgenes (`D2 - FS1 = +0.0080`, `p = 0.00229`) |
| **Sem. 11 — Mejora y BKT** | `feat/semana11-model-improvement-and-robustness` | [`notebooks/04_Mejora_Modelos_Slicing_y_Validacion_BKT.ipynb`](notebooks/04_Mejora_Modelos_Slicing_y_Validacion_BKT.ipynb) · [`src/semana11.py`](src/semana11.py) | Regularización `L2`, estimador Bayesiano IRT y transferencia a BKT |
| **Sem. 12 — Último Sprint y Matriz** | `feat/semana12-final-sprint` | [`notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb`](notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb) · [`docs/matriz_consistencia.md`](docs/matriz_consistencia.md) | `S12_D2_L2_Opt` (`+0.0493`), `S12_BayesianIRT_Pretest9` (`+0.0377`) y matriz depurada |
| **Sem. 12+ — Prototipo Interfaz** | `feat/student-ui-prototype` / `gh-pages` | [`app/tutor_lector_pe.html`](app/tutor_lector_pe.html) · [Demo en vivo](https://tutor-lector-pe.vercel.app) | Interfaz web adaptativa desplegada en `https://tutor-lector-pe.vercel.app` sobre `policy_s12_frozen.json` |
| **Sem. 13 — Consolidación Sprint 4** | `feat/semana13-sprint4-consolidacion` | [`notebooks/06_Cierre_S13_Ablacion_ErrorSlicing_y_Matriz.ipynb`](notebooks/06_Cierre_S13_Ablacion_ErrorSlicing_y_Matriz.ipynb) · [`docs/sprint4_semana13_experimentos.md`](docs/sprint4_semana13_experimentos.md) · [`src/semana13.py`](src/semana13.py) | Ablación de recompensa (`-0.0756`), error slicing, robustez y mitigación confirmada (`+0.0413` sin $\theta^*$) |
| **Sem. 14 — Cierre y Tarjetas** | `feat/semana14-resultados-finales-y-tarjetas` | [`notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb`](notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) · [`docs/semana14_reporte_final_y_stakeholder.md`](docs/semana14_reporte_final_y_stakeholder.md) | Slicing univariado (`N = 675` alumnos / `3 375` ep., 7 rasgos), puente ANCOVA Fase A→B, latencia `675` alumnos (`p95 = 33.2 ms` / `0.38 ms` vec.) y tarjetas finales |

---

## 3. Reproducción y pruebas automatizadas

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.semana14 --workers 12
```

* **Tarjetas y reportes finales:** [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) · [`docs/DATA_CARD.md`](docs/DATA_CARD.md) · [`docs/semana14_reporte_final_y_stakeholder.md`](docs/semana14_reporte_final_y_stakeholder.md) · [`docs/matriz_consistencia.md`](docs/matriz_consistencia.md).
* **Próxima etapa (Semanas 15–16):** ensamblado del Borrador de Tesis v1/v2 en LaTeX con toda la evidencia congelada (`v1.4-final`), simulación de defensa (12–15 min) y publicación del *release* final en GitHub.
