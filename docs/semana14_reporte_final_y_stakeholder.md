# Reporte Final Semana 14: Slicing Univariado por Perfil Pedagógico, Latencia Operativa y Prueba con Stakeholder

**Tesis:** Sistema de Tutoría Inteligente Adaptativa para Comprensión Lectora mediante Deep Reinforcement Learning Integrado con MSKT y NeuralCD: Un Enfoque Basado en Literatura Peruana.  
**Grupo 2:** Flores Rivera, Amit Roy; Urrego Montoya, Yasmin · **Docente:** Dr. Glen Dario Rodríguez Rafael · **Rama:** `feat/semana14-resultados-finales-y-tarjetas`  
**Artefactos:** [`src/semana14.py`](../src/semana14.py), [`data/results/runs_semana14.json`](../data/results/runs_semana14.json), [`docs/MODEL_CARD.md`](MODEL_CARD.md), [`docs/DATA_CARD.md`](DATA_CARD.md), [`notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb`](../notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb)

---

## 1. Comparativo consolidado: BAU y Baseline estable frente al modelo final congelado

Siguiendo el protocolo de evaluación frente al *stakeholder* y al *baseline* estable del sprint anterior (y no frente al *baseline* crudo inicial), comparamos tres referencias contra nuestra política final congelada de despliegue (`Final_S14_SinOraculo`, sin acceso a $\theta^*$):

| Política / Versión | Rol de comparación | $\mathrm{LG}_{\mathrm{sim}}$ ($n=30$ vírgenes) | % Oráculo ZPD (`+0.0411`) | Cohorte pedagógica ($N=180$, $540$ ep.) | BKT externo | Latencia `p50 / p95` (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BAU: Currículo fijo` | Práctica escolar habitual | $-0.0299$ (estándar) | $-72.7\%$ | $-0.0567$ $[-0.0714, -0.0423]$ | $+0.0528$ | $< 0.01$ ms |
| `Baseline S12 (con θ*)` | Mejor estable Sprint 3/4 | $+0.0493 \pm 0.0201$ | $120.0\%$ | $+0.0342$ $[+0.0188, +0.0490]$ | $+0.1409$ | $0.207$ ms |
| `S12_BayesianIRT_Pretest9` | Baseline sin oráculo S12 | $+0.0377 \pm 0.0169$ | $91.7\%$ | — | $+0.1409$ | $0.196$ ms |
| **`Final_S14_SinOraculo`** | **Candidato final de aula** | **`+0.0413 ± 0.0174`** | **`100.4 %`** | **`+0.0186` `[+0.0039, +0.0334]`** | **`+0.1409`** | **`0.084 / 0.102 ms`** |
| **`Final_S14_ConOraculo`** | **Techo superior con θ*** | **`+0.0545 ± 0.0185`** | **`132.5 %`** | **`+0.0367` `[+0.0218, +0.0513]`** | **`+0.1409`** | **`0.095 / 0.115 ms`** |

* **Conclusión técnica:** sobre las 30 particiones vírgenes, la versión final sin oráculo (`Final_S14_SinOraculo`) mejora a su propio baseline de la Semana 12 en `25/30` corridas ($\Delta = +0.0036$, $p = 0.00010$, $d_z = 0.87$), alcanza el `100.4 %` del oráculo ZPD miope y, en la cohorte pedagógica ampliada de `180` alumnos heterogéneos, supera al currículo fijo escolar (BAU) por **`+0.0753`** puntos de ganancia normalizada (`+0.0186` frente a `-0.0567`).

---

## 2. Slicing univariado por características pedagógicas del estudiante virtual (una variable a la vez)

Para responder con rigor si el tutor funciona por igual para todos los estudiantes o en qué perfiles falla, construimos una cohorte virtual de `180` estudiantes (`540` episodios por política) caracterizada por **7 variables pedagógicas fundamentadas en la literatura educativa**: dominio inicial en cada competencia por separado (`θ₀,literal`, `θ₀,inferencial`, `θ₀,crítica`; PISA/CNEB), asimetría entre competencias (Gough & Tunmer, 1986), plasticidad o tasa de aprendizaje $u$ (Vygotsky, 1978), tasa de olvido individual $\delta$ (Ebbinghaus, 1885) y sensibilidad a la fatiga ante el error $\alpha_f$ (Sweller, 1988).

Además de estratificar la cohorte por terciles independientes para cada variable, ejecutamos un barrido ***ceteris paribus* estricto** variando una sola variable a la vez mientras las otras seis se mantienen fijas en su mediana.

![Slicing univariado ceteris paribus](../figures/semana14/fig_S14_01_slicing_univariado_pedagogico.png)

### ¿Qué característica del estudiante explica más los errores y la pérdida de aprendizaje?

La regresión lineal múltiple estandarizada sobre los `540` episodios del modelo sin oráculo (`R² = 0.808` para ganancia `LG` y `R² = 0.238` para tasa de error) identifica con precisión el orden causal de los factores:

| Característica pedagógica del alumno | Fundamento educativo | $\beta_{\mathrm{LG}}$ (impacto en ganancia) | $\Delta R^2_{\mathrm{LG}}$ | $\beta_{\mathrm{err}}$ (impacto en errores) | $\Delta R^2_{\mathrm{err}}$ | Interpretación pedagógica |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Tasa de olvido ($\delta$)** | Curva de olvido (Ebbinghaus, 1885) | `−0.510` | `0.252` | `+0.070` | `0.005` | **Factor #1 en pérdida `LG`:** explica el `25.2 %` de la varianza; obliga a espaciar sesiones a $\le 3$ días. |
| **Plasticidad ($u$)** | ZPD / asimilación (Vygotsky, 1978) | `+0.385` | `0.138` | `−0.025` | `0.001` | **Factor #2 en ganancia:** los alumnos de asimilación rápida aprovechan al máximo la secuenciación adaptativa. |
| **Habilidad inicial Inferencial ($\theta_{0,2}$)** | CNEB / PISA lectura | `−0.358` | `0.126` | `−0.100` | `0.010` | Mayor nivel inicial reduce el margen $(1-\theta_0)$ y acerca al efecto techo del banco. |
| **Habilidad inicial Literal ($\theta_{0,1}$)** | CNEB / PISA lectura | `−0.300` | `0.084` | `−0.246` | `0.057` | Segundo predictor de errores de respuesta cuando su nivel inicial es bajo. |
| **Habilidad inicial Crítica ($\theta_{0,3}$)** | CNEB / PISA lectura | `−0.281` | `0.078` | **`−0.370`** | **`0.135`** | **Factor #1 en errores de respuesta:** los alumnos con baja lectura crítica concentran la mayor tasa de fallos. |
| **Asimetría ($\max - \min$)** | Simple View of Reading (Perfetti, 2007) | `+0.064` | `0.004` | `−0.030` | `0.001` | La mitigación S13 aprovecha el margen de la competencia rezagada (ver trayectoria del alumno `#68`). |
| **Sensibilidad a fatiga ($\alpha_f$)** | Carga cognitiva (Sweller, 1988) | **`+0.000`** | **`0.000`** | `+0.104` | `0.010` | Aunque eleva los errores inmediatos, **el escudo CMDP neutraliza su daño sobre la ganancia final**. |

![Drivers de error y trayectoria alumno 68](../figures/semana14/fig_S14_02_drivers_error_y_trayectoria.png)

---

## 3. Perfilado operativo de latencia, micro-batching y cumplimiento de SLO

Medimos la latencia en CPU local (sin GPU, `N = 1 500` decisiones tras calentamiento de 50 pasos) desglosada por etapa del *pipeline*, así como la optimización por micro-batching y una prueba de carga concurrente simulando un laboratorio escolar de `10` a `100` estudiantes simultáneos frente al objetivo de servicio (**SLO: `p95 < 150 ms`, tasa de errores `< 0.5 %`**):

| Etapa / Escenario de carga | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (req/s) | Cumple SLO (`< 150 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Etapa 1: Actualización Bayesiana IRT-3PL | $0.008$ | $0.011$ | $0.020$ | — | Sí |
| Etapa 2: Construcción de rasgos $\Phi(s,a)$ | $0.048$ | $0.057$ | $0.098$ | — | Sí |
| Etapa 3: Inferencia PPO (logits sobre 90 acciones) | $0.005$ | $0.006$ | $0.014$ | — | Sí |
| Etapa 4: Post-proceso S13 + Escudo CMDP | $0.024$ | $0.028$ | $0.046$ | — | Sí |
| **Total por estudiante (pipeline completo, batch = 1)** | **`0.084`** | **`0.102`** | **`0.189`** | **`11 494`** | **Sí (`1 468×` bajo SLO)** |
| Micro-batch = 8 (inferencia PPO vectorizada) | $0.008$ | $0.008$ | $0.010$ | `1 025 641` | Sí |
| Micro-batch = 16 (inferencia PPO vectorizada) | $0.010$ | $0.011$ | $0.034$ | `1 568 628` | Sí |
| Micro-batch = 32 (inferencia PPO vectorizada) | $0.014$ | $0.015$ | $0.019$ | `2 269 504` | Sí |
| **Carga escolar: 30 alumnos en ráfaga (1 aula)** | $1.500$ | $1.737$ | $1.898$ | `19 706` | **Sí (`86×` bajo SLO)** |
| **Carga escolar: 100 alumnos en ráfaga (3 aulas)** | $5.576$ | **`8.820`** | $10.227$ | `16 557` | **Sí (`17×` bajo SLO, `0 %` errores)** |

![Perfilado de latencia y SLO](../figures/semana14/fig_S14_03_latencia_perfilado_y_slo.png)

---

## 4. Protocolo de prueba con stakeholder (docentes de Comunicación) y despliegue mínimo

Para validar la utilidad percibida en el contexto real del aula con el menor riesgo operativo (modo **Usabilidad guiada en laboratorio + *think-aloud***, antes de intervenir con menores), se ha desplegado el prototipo web autocontenido sobre los pesos congelados (`app/tutor_lector_pe.html`, rama `gh-pages` lista para despliegue gratuito en Vercel / GitHub Pages):

1. **Guion de validación con 3 docentes de Comunicación (20 min por sesión):**
   * *Contexto (2 min):* presentación del objetivo pedagógico y del flujo pretest (9 ítems) $\to$ práctica adaptativa.
   * *Demo guiada (5 min):* recorrido por un caso típico (alumno de nivel medio) y un caso límite (alumno con racha de 4 errores donde se activa el escudo CMDP y aparece la pista de apoyo del nivel 0).
   * *Tareas prácticas (8 min):* el docente actúa como estudiante en la interfaz, activa el `Modo Investigador (PPO + IRT)` para auditar por qué el tutor eligió cada texto y exporta la bitácora CSV.
   * *Instrumento estructurado de feedback (5 min):* escalas de 1 a 5 en **utilidad pedagógica**, **claridad de retroalimentación** y **confianza en la recomendación**, más registro de casos en los que el docente preferiría anular la recomendación (*fallback* manual).
2. **Recomendación de despliegue mínimo (Fase B):** operar en modo web cliente estático (HTML/JS sin servidor backend, `0` dependencias externas y funcionamiento 100 % *offline* para laboratorios escolares con conectividad intermitente), con *fallback* automático al currículo fijo ante cualquier fallo y exportación directa de bitácoras CSV para el análisis ANCOVA.

![Consolidación final y perfiles](../figures/semana14/fig_S14_04_consolidacion_final_y_perfiles.png)
