# Model Card — Sistema de Tutoría Inteligente Adaptativa (`STIA-CorpusLectorPE`)

**Versión congelada:** `v1.4-final` (Semana 14, rama `feat/semana14-resultados-finales-y-tarjetas`)  
**Autores:** Flores Rivera, Amit Roy; Urrego Montoya, Yasmin (Maestría en Inteligencia Artificial, FIIS–UNI)  
**Artefacto de pesos congelados:** `data/results/policy_s12_frozen.json`  
**Código reproducible:** `src/agent_ppo_linear.py`, `src/semana12.py`, `src/semana13.py`, `src/semana14.py`  

---

## 1. Resumen del modelo y uso previsto

El modelo `Final_S14_SinOraculo` (`S12_BayesianIRT_Pretest9` + regla post-proceso S13) es una política de secuenciación adaptativa de lecturas de literatura peruana para estudiantes de 3.er grado de secundaria. Su propósito es seleccionar, en cada paso de la sesión, el par `(texto, nivel de dificultad)` que maximiza la ganancia de aprendizaje en las tres competencias lectoras del Currículo Nacional (literal, inferencial y crítica) sin acceder a la habilidad verdadera $\theta^*$.

* **Uso previsto:** apoyo a la práctica lectora en laboratorio escolar supervisado por un docente, bajo diseño cuasiexperimental con consentimiento parental y asentimiento informado del menor.
* **Usos fuera de alcance:** calificación sumativa o promoción escolar automática, diagnóstico clínico de trastornos del aprendizaje o despliegue autónomo sin supervisión docente.

---

## 2. Arquitectura y parámetros congelados

| Componente | Especificación técnica |
| :--- | :--- |
| Política principal | `LinearPPO` con decaimiento estructural $L_2$ sobre la matriz por acción $W_{90 \times 6}$ (`decay = 0.85` sin oráculo / `0.90` con oráculo), $\mathrm{lr}_\pi = 0.03$, $\mathrm{ent} = 0.005$, $\gamma = 0.99$, $\lambda = 0.95$, `clip = 0.20`. |
| Vector de estado-acción | `D2_clean5_zpd2`: 5 variables de estado limpias ($\hat{\theta}_1, \hat{\theta}_2, \hat{\theta}_3, t/50, b_{t-1}$) y 2 variables relacionales por acción (`abs_gap` y `zpd_hit`, $\mathrm{VIF}_{\max} = 2.125$). Total: `542` parámetros. |
| Pesos congelados aprendidos | $w_a[\texttt{abs\_gap}] = -1.5728$ (penaliza el desajuste) y $w_a[\texttt{zpd\_hit}] = +1.0297$ (premia la zona de desarrollo próximo). |
| Estimador cognitivo sin oráculo | `PretestBayesianIRTTracker`: filtro secuencial Bayesiano IRT-3PL por información de Fisher inicializado con un pretest diagnóstico causal de 9 ítems (3 por competencia en $b \in \{0.20, 0.50, 0.80\}$), operando únicamente sobre respuestas binarias $Y_t \in \{0, 1\}$. |
| Mitigación post-proceso (S13) | Suma a los logits la ganancia esperada de Hake $(1-\hat{\theta}_k) P_{\mathrm{3PL}} \mathbf{1}_{\mathrm{ZPD}}$, restringe el nivel 0 cuando $\bar{\hat{\theta}} > 0.55$ sin escudo activo y penaliza saltos bruscos de nivel ($\lvert\Delta\mathrm{nivel}\rvert > 1$). |
| Seguridad pedagógica (CMDP) | Escudo determinista ante frustración: si la racha de errores consecutivos llega a 4, fuerza el nivel 0 (apoyo guiado). |

---

## 3. Desempeño verificado (confirmatoria en 30 particiones vírgenes y BKT externo)

| Modelo | Usa $\theta^*$ | $\mathrm{LG}_{\mathrm{sim}}$ ($n=30$ vírgenes) | % Oráculo ZPD (`+0.0411`) | BKT externo (sin reentrenar) | Latencia `p50 / p95` (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BAU: Currículo fijo` | No | $-0.0299$ (ref. estándar) | $-72.7\%$ | $+0.0528$ | $< 0.01$ ms |
| `FS0_raw13` (PPO crudo) | Sí | $-0.0062 \pm 0.0194$ | $-15.2\%$ | — | $0.031$ ms |
| `D2_base` (Semana 10) | Sí | $+0.0162 \pm 0.0170$ | $39.5\%$ | $+0.1131$ | $0.118$ ms |
| `S12_BayesianIRT_Pretest9` | No | $+0.0377 \pm 0.0169$ | $91.7\%$ | $+0.1409$ | $0.196$ ms |
| `Final_S14_SinOraculo` (despliegue) | **No** | **`+0.0413 ± 0.0174`** | **`100.4 %`** | **`+0.1409`** | **`0.077 / 0.142 ms`** |
| `Final_S14_ConOraculo` (techo) | Sí | **`+0.0545 ± 0.0185`** | **`132.5 %`** | **`+0.1409`** | **`0.077 / 0.142 ms`** |

* **Capacidad y huella operativa a escala institucional (SLO objetivo `< 150 ms`, error `< 0.5 %`):** el modelo congelado tiene únicamente `542` parámetros y un pico de memoria RAM de inferencia de `36.54 KB`. En CPU local (sin GPU), responde en `p95 = 5.20 ms` para `100` estudiantes en ráfaga (`29×` bajo SLO), **`p95 = 33.19 ms`** para la ráfaga simultánea completa del colegio (`675` estudiantes en 1 hilo CPU, `4.5×` bajo SLO) y **`p95 = 0.38 ms`** en inferencia vectorizada (`batch = 32`, `2.23M req/s`) con `0.0 %` de errores.

---

## 4. Sesgos, análisis por perfiles pedagógicos y limitaciones

El análisis de *slicing* univariado sobre la cohorte institucional ampliada ($N = 675$ alumnos virtuales $\times 5$ folds $= 3\,375$ episodios por política, regresión múltiple con $R^2_{\mathrm{LG}} = 0.788$, `98.5 %` de los estudiantes superan al currículo fijo BAU con $d_{\mathrm{ANCOVA}} = 0.61$) reveló las condiciones exactas donde el rendimiento varía:

1. **Dependencia de la tasa de olvido individual ($\delta$, $\beta = -0.523$, $\Delta R^2 = 0.271$):** es el factor que más reduce la ganancia. Cuando el olvido se duplica (`2.0×`), ninguna secuenciación compensa la pérdida entre sesiones (`LG = -0.0947`), por lo que el despliegue escolar exige una cadencia mínima de dos sesiones semanales.
2. **Efecto techo en estudiantes de alto dominio inicial ($\bar{\theta}_0 > 0.58$):** los estudiantes muy avanzados (como el caso `student_id = 17`, $\bar{\theta}_0 = 0.813$) sufren pérdida neta por falta de textos suficientemente desafiantes en el banco paramétrico. El Corpus Lector PE definitivo debe incluir lecturas de nivel 2 calibradas en $b \ge 0.85$.
3. **Asimetría de errores por competencia ($R^2_{\mathrm{err}} = 0.179$):** los estudiantes con baja comprensión crítica inicial ($\theta_{0,\mathrm{cri}}$, $\beta_{\mathrm{err}} = -0.316$, $\Delta R^2 = 0.099$) cometen significativamente más errores que aquellos con baja comprensión literal ($\beta_{\mathrm{err}} = -0.193$) o inferencial ($\beta_{\mathrm{err}} = -0.168$).
4. **Resiliencia ante fatiga ($\alpha_f$, $\beta_{\mathrm{LG}} = -0.010$, $\Delta R^2 = 0.000$):** aunque los alumnos vulnerables a la fatiga cometen más errores ($\beta_{\mathrm{err}} = +0.109$), el escudo CMDP neutraliza su impacto sobre la ganancia final; desactivar el escudo incrementa la racha máxima media de errores en `+9.1 %`.
5. **Brecha *in silico* vs. aula real:** toda la evidencia cuantitativa actual corresponde a entornos simulados (IRT-3PL y BKT). La transferencia ecológica a la población escolar proyectada ($N = 675$; muestra mínima $n = 120$–$180$ en 4–6 aulas intactas) requiere completar la calibración por jueces expertos ($\kappa \ge 0.75$) y la Fase B cuasiexperimental.
