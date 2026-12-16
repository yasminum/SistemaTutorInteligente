# Reporte Final Semana 14: Slicing Univariado por Perfil Pedagógico, Latencia Operativa y Prueba con Stakeholder

**Tesis:** Sistema de Tutoría Inteligente Adaptativa para Comprensión Lectora mediante Deep Reinforcement Learning Integrado con MSKT y NeuralCD: Un Enfoque Basado en Literatura Peruana.  
**Grupo 2:** Flores Rivera, Amit Roy; Urrego Montoya, Yasmin · **Docente:** Dr. Glen Dario Rodríguez Rafael · **Rama:** `feat/semana14-resultados-finales-y-tarjetas`  
**Artefactos:** [`src/semana14.py`](../src/semana14.py), [`data/results/runs_semana14.json`](../data/results/runs_semana14.json), [`docs/MODEL_CARD.md`](MODEL_CARD.md), [`docs/DATA_CARD.md`](DATA_CARD.md), [`notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb`](../notebooks/07_Resultados_Finales_Slicing_Univariado_Latencia_y_Tarjetas.ipynb)

---

## 1. Comparativo consolidado: BAU y Baseline estable frente al modelo final congelado

Siguiendo el protocolo de evaluación frente al *stakeholder* y al *baseline* estable del sprint anterior (y no frente al *baseline* crudo inicial), comparamos tres referencias contra nuestra política final congelada de despliegue (`Final_S14_SinOraculo`, sin acceso a $\theta^*$):

| Política / Versión | Rol de comparación | $\mathrm{LG}_{\mathrm{sim}}$ ($n=30$ vírgenes) | % Oráculo ZPD (`+0.0411`) | Cohorte institucional ($675 \times 5$ folds $= 3\,375$ ep.) | BKT externo | Latencia `p50 / p95` (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BAU: Currículo fijo` | Práctica escolar habitual | $-0.0299$ (estándar) | $-72.7\%$ | $-0.0530$ $[-0.0583, -0.0480]$ | $+0.0528$ | $< 0.01$ ms |
| `Baseline S12 (con θ*)` | Mejor estable Sprint 3/4 | $+0.0493 \pm 0.0201$ | $120.0\%$ | $+0.0293$ $[+0.0239, +0.0345]$ | $+0.1409$ | $0.207$ ms |
| `S12_BayesianIRT_Pretest9` | Baseline sin oráculo S12 | $+0.0377 \pm 0.0169$ | $91.7\%$ | — | $+0.1409$ | $0.196$ ms |
| **`Final_S14_SinOraculo`** | **Candidato final de aula** | **`+0.0413 ± 0.0174`** | **`100.4 %`** | **`+0.0189` `[+0.0135, +0.0241]`** | **`+0.1409`** | **`0.077 / 0.142 ms`** |
| **`Final_S14_ConOraculo`** | **Techo superior con θ*** | **`+0.0545 ± 0.0185`** | **`132.5 %`** | **`+0.0353` `[+0.0299, +0.0405]`** | **`+0.1409`** | **`0.077 / 0.142 ms`** |

* **Conclusión técnica:** sobre las 30 particiones vírgenes, la versión final sin oráculo (`Final_S14_SinOraculo`) mejora a su propio baseline de la Semana 12 en `25/30` corridas ($\Delta = +0.0036$, $p = 0.00010$, $d_z = 0.87$), alcanza el `100.4 %` del oráculo ZPD miope y, en la cohorte institucional ampliada de **`675` alumnos heterogéneos evaluados sobre los `5` folds (`3 375` episodios por política)**, supera al currículo fijo escolar (BAU) por **`+0.0718`** puntos (`+0.0189` frente a `-0.0530`), beneficiando al **`98.5 %` de los estudiantes (`665 / 675`)** con un tamaño del efecto ajustado por ANCOVA de **`d = 0.61`**.

---

## 2. Slicing univariado por características pedagógicas del estudiante virtual (una variable a la vez)

Para responder con rigor si el tutor funciona por igual para todos los estudiantes o en qué perfiles falla, construimos una cohorte virtual de **`675` estudiantes** (escala equivalente 1:1 a la población escolar proyectada) evaluada sobre los `5` folds entrenados (`3 375` episodios por política; `1 125` episodios por tercil) y caracterizada por **7 variables pedagógicas fundamentadas en la literatura educativa**: dominio inicial en cada competencia por separado (`θ₀,literal`, `θ₀,inferencial`, `θ₀,crítica`; PISA/CNEB), asimetría entre competencias (Gough & Tunmer, 1986), plasticidad o tasa de aprendizaje $u$ (Vygotsky, 1978), tasa de olvido individual $\delta$ (Ebbinghaus, 1885) y sensibilidad a la fatiga ante el error $\alpha_f$ (Sweller, 1988).

Además de estratificar la cohorte por terciles independientes para cada variable, ejecutamos un barrido ***ceteris paribus* estricto** variando una sola variable a la vez mientras las otras seis se mantienen fijas en su mediana.

![Slicing univariado ceteris paribus](../figures/semana14/fig_S14_01_slicing_univariado_pedagogico.png)

### ¿Qué característica del estudiante explica más los errores y la pérdida de aprendizaje?

La regresión lineal múltiple estandarizada sobre los `3 375` episodios del modelo sin oráculo (`R² = 0.788` para ganancia `LG` y `R² = 0.179` para tasa de error) identifica con precisión el orden causal de los factores:

| Característica pedagógica del alumno | Fundamento educativo | $\beta_{\mathrm{LG}}$ (impacto en ganancia) | $\Delta R^2_{\mathrm{LG}}$ | $\beta_{\mathrm{err}}$ (impacto en errores) | $\Delta R^2_{\mathrm{err}}$ | Interpretación pedagógica |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Tasa de olvido ($\delta$)** | Curva de olvido (Ebbinghaus, 1885) | `−0.523` | `0.271` | `+0.078` | `0.006` | **Factor #1 en pérdida `LG`:** explica el `27.1 %` de la varianza; obliga a espaciar sesiones a $\le 3$ días. |
| **Plasticidad ($u$)** | ZPD / asimilación (Vygotsky, 1978) | `+0.409` | `0.166` | `−0.049` | `0.002` | **Factor #2 en ganancia:** los alumnos de asimilación rápida aprovechan al máximo la secuenciación adaptativa. |
| **Habilidad inicial Inferencial ($\theta_{0,2}$)** | CNEB / PISA lectura | `−0.378` | `0.142` | `−0.168` | `0.028` | Mayor nivel inicial reduce el margen $(1-\theta_0)$ y acerca al efecto techo del banco. |
| **Habilidad inicial Literal ($\theta_{0,1}$)** | CNEB / PISA lectura | `−0.338` | `0.113` | `−0.193` | `0.037` | Predictor moderado de errores de respuesta cuando su nivel inicial es bajo. |
| **Habilidad inicial Crítica ($\theta_{0,3}$)** | CNEB / PISA lectura | `−0.269` | `0.072` | **`−0.316`** | **`0.099`** | **Factor #1 en errores de respuesta:** los alumnos con baja lectura crítica concentran la mayor tasa de fallos. |
| **Asimetría ($\max - \min$)** | Simple View of Reading (Perfetti, 2007) | `+0.052` | `0.003` | `−0.018` | `0.000` | La mitigación S13 aprovecha el margen de la competencia rezagada (ver trayectoria media de 30 réplicas del alumno `#68`). |
| **Sensibilidad a fatiga ($\alpha_f$)** | Carga cognitiva (Sweller, 1988) | **`−0.010`** | **`0.000`** | `+0.109` | `0.012` | Aunque eleva los errores inmediatos, **el escudo CMDP neutraliza su daño sobre la ganancia final**. |

![Drivers de error y trayectoria alumno 68](../figures/semana14/fig_S14_02_drivers_error_y_trayectoria.png)

---

## 3. Perfilado operativo de latencia, memoria RAM, micro-batching y cumplimiento de SLO (`10` $\to$ `675` alumnos)

Medimos la latencia y la huella de memoria en CPU local (sin GPU, `N = 1 500` decisiones tras calentamiento de 50 pasos; `542` parámetros congelados y **`36.54 KB`** de memoria RAM pico en inferencia), desglosada por etapa del *pipeline*, así como la optimización por micro-batching y una prueba de carga concurrente simulando desde un grupo de `10` hasta la ráfaga simultánea completa de los **`675` estudiantes del colegio** frente al objetivo de servicio (**SLO: `p95 < 150 ms`, tasa de errores `< 0.5 %`**):

| Etapa / Escenario de carga | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (req/s) | Cumple SLO (`< 150 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Etapa 1: Actualización Bayesiana IRT-3PL | $0.007$ | $0.015$ | $0.032$ | — | Sí |
| Etapa 2: Construcción de rasgos $\Phi(s,a)$ | $0.043$ | $0.078$ | $0.156$ | — | Sí |
| Etapa 3: Inferencia PPO (logits sobre 90 acciones) | $0.004$ | $0.009$ | $0.016$ | — | Sí |
| Etapa 4: Post-proceso S13 + Escudo CMDP | $0.022$ | $0.036$ | $0.072$ | — | Sí |
| **Total por estudiante (pipeline completo, batch = 1)** | **`0.077`** | **`0.142`** | **`0.274`** | **`11 455`** | **Sí (`1 056×` bajo SLO)** |
| Micro-batch = 8 (inferencia PPO vectorizada) | $0.007$ | $0.008$ | $0.008$ | `1 081 081` | Sí |
| Micro-batch = 16 (inferencia PPO vectorizada) | $0.010$ | $0.011$ | $0.019$ | `1 600 000` | Sí |
| Micro-batch = 32 (inferencia PPO vectorizada) | $0.014$ | $0.015$ | $0.017$ | `2 285 714` | Sí |
| **Carga escolar: 30 alumnos en ráfaga (1 aula)** | $1.433$ | $1.805$ | $1.973$ | `20 339` | **Sí (`83×` bajo SLO)** |
| **Carga escolar: 100 alumnos en ráfaga (3 aulas)** | $4.532$ | $5.201$ | $5.374$ | `21 538` | **Sí (`29×` bajo SLO)** |
| **Carga institucional: 675 alumnos (1 hilo CPU)** | $31.628$ | **`33.186`** | $38.060$ | `21 029` | **Sí (`4.5×` bajo SLO, `0 %` errores)** |
| **Carga institucional: 675 alumnos (vectorizado `b=32`)** | $0.292$ | **`0.379`** | $0.469$ | **`2 229 194`** | **Sí (`395×` bajo SLO, `0 %` errores)** |

![Perfilado de latencia y SLO](../figures/semana14/fig_S14_03_latencia_perfilado_y_slo.png)

---

## 4. Protocolo de prueba con stakeholder (docentes de Comunicación) y despliegue mínimo

Para validar la utilidad percibida en el contexto real del aula con el menor riesgo operativo (modo **Usabilidad guiada en laboratorio + *think-aloud***, antes de intervenir con menores), se ha desplegado el prototipo web autocontenido sobre los pesos congelados en **[`https://tutor-lector-pe.vercel.app`](https://tutor-lector-pe.vercel.app)** (código fuente en `app/tutor_lector_pe.html`, con paleta UX de alto enfoque para adolescentes, modo claro/oscuro y `Modo Investigador` en tiempo real):

1. **Guion de validación con 3 docentes de Comunicación (20 min por sesión):**
   * *Contexto (2 min):* presentación del objetivo pedagógico y del flujo pretest (9 ítems) $\to$ práctica adaptativa.
   * *Demo guiada (5 min):* recorrido por un caso típico (alumno de nivel medio) y un caso límite (alumno con racha de 4 errores donde se activa el escudo CMDP y aparece la pista de apoyo del nivel 0).
   * *Tareas prácticas (8 min):* el docente actúa como estudiante en la interfaz, activa el `Modo Investigador (PPO + IRT)` para auditar por qué el tutor eligió cada texto y exporta la bitácora CSV.
   * *Instrumento estructurado de feedback (5 min):* escalas de 1 a 5 en **utilidad pedagógica**, **claridad de retroalimentación** y **confianza en la recomendación**, más registro de casos en los que el docente preferiría anular la recomendación (*fallback* manual).
2. **Recomendación de despliegue mínimo (Fase B):** operar en modo web cliente estático (HTML/JS sin servidor backend, `0` dependencias externas y funcionamiento 100 % *offline* para laboratorios escolares con conectividad intermitente), con *fallback* automático al currículo fijo ante cualquier fallo y exportación directa de bitácoras CSV para el análisis ANCOVA.
3. **Checklist automatizado de calidad previa a la demo (`python -m unittest discover -s tests -v`):** las `7` pruebas unitarias verifican en `< 1 s` las 5 reglas anti-fuga (`L1–L5 PASS`), la integridad SHA-256 de `data/item_bank.csv`, el esquema y los signos pedagógicos de `policy_s12_frozen.json`, la acotación numérica del filtro Bayesiano ante entradas extremas, la disponibilidad del prototipo `app/tutor_lector_pe.html` con los pesos congelados y el cumplimiento del SLO (`p95 < 150 ms`, RAM `< 5 MB`, `0 %` errores).

![Consolidación final y perfiles](../figures/semana14/fig_S14_04_consolidacion_final_y_perfiles.png)

---

## 5. Puente sinérgico Fase A (`N = 675` población institucional) $\to$ Fase B (diseño muestral en aula real)

Para garantizar una congruencia directa entre la evaluación *in silico* y el despliegue en la institución educativa proyectada (`N = 675` escolares), simulamos `800` cuasiexperimentos Monte Carlo mediante ANCOVA (ajustando por la covariable basal pretest $\bar{\theta}_0$) bajo efecto conglomerado por aula intacta (`ICC = 0.03`, `DEFF = 1.87`, `30` alumnos por aula):

| Muestra total ($n$) | Por grupo | Aulas intactas | Potencia ANCOVA individual (%) | Potencia ANCOVA + efecto aula (`ICC = 0.03`) (%) | Recomendación metodológica |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `60` | `30` | `2` | `56.6 %` | `36.0 %` | Insuficiente (solo piloto exploratorio) |
| `96` | `48` | `4` | `78.8 %` | `57.8 %` | Límite inferior clásico |
| **`120`** | **`60`** | **`4`** | **`83.8 %`** | `69.2 %` | **Muestra mínima operativa (supera 80 % en ANCOVA clásica)** |
| **`180`** | **`90`** | **`6`** | **`92.8 %`** | **`83.5 %`** | **Muestra óptima robusta a efecto aula (`> 80 %` con ICC)** |
| `240` | `120` | `8` | `97.8 %` | `91.4 %` | Alta potencia confirmatoria |
| `360` | `180` | `12` | `99.9 %` | `98.5 %` | Cobertura ampliada |
| **`675`** | **`337`** | **`22`** | **`100.0 %`** | **`99.9 %`** | **Población institucional completa (censo escolar)** |

![Puente Fase A N=675 a Fase B](../figures/semana14/fig_S14_05_puente_simulacion_aula_675.png)

---

## 6. Referencias pedagógicas y metodológicas (APA 7)

- Ebbinghaus, H. (1885). *Über das Gedächtnis: Untersuchungen zur experimentellen Psychologie* [Sobre la memoria: investigaciones de psicología experimental]. Duncker & Humblot.
- Gough, P. B., & Tunmer, W. E. (1986). Decoding, reading, and reading disability. *Remedial and Special Education*, 7(1), 6–10. https://doi.org/10.1177/074193258600700104
- Ministerio de Educación del Perú (MINEDU). (2016). *Currículo Nacional de la Educación Básica*. Lima: MINEDU.
- OECD. (2023). *PISA 2022 Results (Volume I): The State of Learning and Equity in Education*. OECD Publishing. https://doi.org/10.1787/53f23881-en
- Perfetti, C. A. (2007). Reading ability: Lexical quality to comprehension. *Scientific Studies of Reading*, 11(4), 357–383. https://doi.org/10.1080/10888430701530730
- Sweller, J. (1988). Cognitive load during problem solving: Effects on learning. *Cognitive Science*, 12(2), 257–285. https://doi.org/10.1207/s15516709cog1202_4
- Vygotsky, L. S. (1978). *Mind in society: The development of higher psychological processes*. Harvard University Press.
- Wieringa, R. J. (2014). *Design science methodology for information systems and software engineering*. Springer. https://doi.org/10.1007/978-3-662-43839-8
