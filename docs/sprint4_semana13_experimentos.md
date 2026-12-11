# Consolidación experimental del Sprint 4 (Semana 13): ablación de recompensa, análisis de errores por subpoblaciones y pruebas de robustez

Tesis: Sistema de Tutoría Inteligente Adaptativa para Comprensión Lectora mediante Deep Reinforcement Learning Integrado con MSKT y NeuralCD: Un Enfoque Basado en Literatura Peruana.  
Grupo 2: Flores Rivera, Amit Roy; Urrego Montoya, Yasmin. Curso: Proyecto de Investigación II (FIIS, UNI), Dr. Glen Dario Rodríguez Rafael.  
Rama de entrega: `feat/semana13-sprint4-consolidacion`  
Código y evidencia: [`src/semana13.py`](../src/semana13.py), [`data/results/runs_semana13.json`](../data/results/runs_semana13.json), [`notebooks/06_Cierre_S13_Ablacion_ErrorSlicing_y_Matriz.ipynb`](../notebooks/06_Cierre_S13_Ablacion_ErrorSlicing_y_Matriz.ipynb)

---

## 1. Propósito y punto de comparación

El punto de comparación para los experimentos de este último sprint es la mejor configuración estable que obtuvimos al cierre de la Semana 12 (`S12_D2_L2_Opt` con oráculo y `S12_BayesianIRT_Pretest9` sin oráculo), y no la línea base inicial `FS0`. Sobre dicha configuración ejecutamos tres bloques de validación guiados por el catálogo experimental para aprendizaje por refuerzo y por el protocolo de análisis de errores por subpoblaciones (*error slicing*):

1. Ablación de los términos de la función de recompensa, evaluando todas las variantes con las mismas métricas externas.
2. Análisis de errores en cinco subpoblaciones con tamaño `n` e intervalo de confianza del 95 % por *bootstrap*, identificación de variables gatillo, tres casos representativos y experimento de mitigación post-proceso confirmado en las 30 particiones vírgenes (`fold_seed = 2027, 2028, 2029`).
3. Pruebas de robustez y seguridad sobre las políticas congeladas (sin reentrenar) frente a perturbaciones en la tasa de olvido, el ancho de la ventana ZPD, el horizonte de sesión y el retiro del escudo antifrustración CMDP.

![Resultados Sprint 4 Semana 13](semana13_avance/fig_semana13_sprint4.png)

---

## 2. Experimento 1 (obligatorio): ablación de la función de recompensa

La recompensa del entorno integra cuatro componentes: el incremento por acierto ($\Delta\mathrm{KS}$), el término de compromiso ($\hat{E}$), el flujo en la zona de desarrollo próximo ($\hat{F}$) y la penalización por costo de transición (repetición de ítem o salto brusco de nivel). Retiramos los términos de manera controlada manteniendo el mismo presupuesto (1 500 episodios, 5 folds $\times$ 2 semillas = 10 corridas pareadas) y evaluamos las políticas resultantes exclusivamente con las mismas métricas externas (`LG_sim`, acierto, tasa de aprendizaje, costo de transición y tasa del escudo).

| Configuración de recompensa | $\Delta\mathrm{KS}$ y $\hat{E}$ | Flujo $\hat{F}$ | Penalización de costo | $\mathrm{LG}_{\mathrm{sim}}$ (media $\pm$ DE) | Acierto | Tasa de aprendizaje | Costo/paso | Escudo/paso | $\Delta \mathrm{LG}$ vs. completa | $p_{\mathrm{perm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Completa (Ref. `S12_D2_L2_Opt`) | Sí | Sí | Sí | $+0.0511 \pm 0.0237$ | $0.705$ | $0.399$ | $0.131$ | $0.020$ | $0.0000$ | $1.0000$ |
| Sin flujo ZPD (sin $\hat{F}$) | Sí | No | Sí | $-0.0245 \pm 0.0277$ | $0.705$ | $0.273$ | $0.086$ | $0.021$ | $-0.0756$ | $0.0020$ |
| Sin penalización de costo | Sí | Sí | No | $+0.0509 \pm 0.0152$ | $0.698$ | $0.396$ | $0.139$ | $0.019$ | $-0.0001$ | $0.9766$ |
| Solo flujo y costo (sin $\Delta\mathrm{KS}, \hat{E}$) | No | Sí | Sí | $+0.0503 \pm 0.0186$ | $0.712$ | $0.398$ | $0.129$ | $0.018$ | $-0.0008$ | $0.7695$ |

**Interpretación de los resultados:**
* El retiro del término de flujo $\hat{F}$ provoca un desplome severo en la ganancia de aprendizaje (`+0.0511` a `-0.0245`, diferencia pareada de `-0.0756` con $p = 0.0020$ y $0/10$ victorias), a pesar de que el porcentaje de acierto inmediato permanece idéntico (`0.705`). Ello demuestra que, sin la señal de flujo ZPD, el agente aprende a asignar lecturas fáciles que preservan el acierto pero bloquean el aprendizaje efectivo.
* Retirar la penalización de costo no altera significativamente la ganancia (`+0.0509`, $p = 0.9766$), pero eleva los costos de transición por paso de `0.131` a `0.139` (`+6.1 %`).
* La variante simplificada con solo flujo y costo iguala el desempeño de la recompensa completa (`+0.0503`, $p = 0.7695$) con menor desviación estándar (`±0.0186` frente a `±0.0237`), lo que confirma que $\hat{F}$ es el núcleo causal del aprendizaje y que los términos de acierto inmediato resultan redundantes cuando el flujo está presente.

---

## 3. Experimento 2: análisis de errores por subpoblaciones (error slicing) y mitigación

### 3.1. Diagnóstico en cinco subpoblaciones (con tamaño `n` e IC 95 % por bootstrap)

Evaluamos los 600 episodios de validación del protocolo estándar (`fold_seed = 2026`, 10 corridas $\times$ 20 alumnos $\times$ 3 repeticiones) divididos en cinco subpoblaciones relevantes para el dominio educativo: el tercil alto ($\bar{\theta}_0 > 0.58$, donde aparece el efecto techo), los perfiles asimétricos ($\max\theta_0 - \min\theta_0 > 0.25$), el tercil medio ($0.40 \le \bar{\theta}_0 \le 0.58$), el tercil bajo ($\bar{\theta}_0 < 0.40$) y los episodios que sufrieron rachas de al menos 3 errores consecutivos.

| Subpoblación (slice) | `n` | Antes (`S12_D2_L2_Opt`) [IC 95 %] | Después (Mitigación S13) [IC 95 %] | $\Delta \mathrm{LG}$ | % $\mathrm{LG} < 0$ (antes $\to$ después) | Latencia mediana (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Global (todos los alumnos) | 600 | $+0.0511$ $[+0.0424, +0.0596]$ | $+0.0564$ $[+0.0477, +0.0644]$ | $+0.0053$ | $20.5\% \to 19.8\%$ | $0.207 \to 0.334$ |
| Slice 1: Tercil alto ($\bar{\theta}_0 > 0.58$) | 144 | $-0.0695$ $[-0.0912, -0.0488]$ | $-0.0614$ $[-0.0828, -0.0405]$ | $+0.0081$ | $70.8\% \to 68.1\%$ | $0.207 \to 0.344$ |
| Slice 2: Perfil asimétrico (brecha $> 0.25$) | 480 | $+0.0568$ $[+0.0487, +0.0642]$ | $+0.0633$ $[+0.0554, +0.0707]$ | $+0.0065$ | $19.4\% \to 18.5\%$ | $0.207 \to 0.333$ |
| Slice 3: Tercil medio ($0.40\text{–}0.58$) | 276 | $+0.0754$ $[+0.0689, +0.0818]$ | $+0.0788$ $[+0.0722, +0.0854]$ | $+0.0034$ | $7.6\% \to 7.6\%$ | $0.206 \to 0.331$ |
| Slice 4: Tercil bajo ($\bar{\theta}_0 < 0.40$) | 180 | $+0.1103$ $[+0.1041, +0.1168]$ | $+0.1162$ $[+0.1102, +0.1224]$ | $+0.0059$ | $0.0\% \to 0.0\%$ | $0.209 \to 0.329$ |
| Slice 5: Racha $\ge 3$ errores | 428 / 419 | $+0.0440$ $[+0.0336, +0.0531]$ | $+0.0504$ $[+0.0405, +0.0600]$ | $+0.0064$ | $21.0\% \to 20.5\%$ | $0.207 \to 0.333$ |

### 3.2. Variables gatillo y tres casos representativos del slice problemático

En el slice problemático (tercil alto, `n = 144`), la brecha promedio `mean_abs_gap` sube a `0.5846` frente a `0.5024` en el tercil bajo y la proporción de uso del nivel 2 desciende de `95.0 %` en el tercil medio a `76.4 %`. Al analizar las trayectorias individuales distinguimos dos mecanismos concretos:

1. **Caso 1 — Perfil asimétrico con alto promedio (`student_id = 68`, $\theta_0 = [0.686, 0.974, 0.139]$, media `0.599`):** la política anterior asignaba lecturas según el promedio alto y descuidaba la competencia crítica rezagada ($C_3 = 0.139$), obteniendo $\mathrm{LG} = -0.0939$. Con la regla post-proceso que pondera el margen de ganancia esperada $(1-\theta_k)P_{\mathrm{3PL}}\mathbf{1}_{\mathrm{ZPD}}$, el mismo estudiante pasa a $\mathrm{LG} = +0.0809$ ($\Delta = +0.1748$).
2. **Caso 2 — Asimetría superior moderada (`student_id = 69`, $\theta_0 = [0.945, 0.676, 0.680]$, media `0.767`):** el modelo base asignaba el `2.0 %` de los pasos al nivel 0 pese a su alto dominio; la mitigación elimina las asignaciones triviales (`0.0 %` en nivel 0) y mejora la ganancia de `-0.3389` a `-0.3173` ($\Delta = +0.0216$).
3. **Caso 3 — Límite físico del banco en el extremo superior (`student_id = 17`, $\theta_0 = [0.963, 0.749, 0.727]$, media `0.813`):** la mitigación atenúa la pérdida (`-0.4786` a `-0.4551`, $\Delta = +0.0235$), pero el resultado permanece negativo porque el denominador de Hake ($1 - \bar{\theta}_0 = 0.187$) amplifica más de cinco veces el olvido multiplicativo cuando casi todos los ítems del banco caen debajo de $\theta_1 = 0.963$. Este hallazgo establece un requisito operativo claro para el Corpus Lector PE: incluir lecturas de nivel 2 con dificultad $b \ge 0.85$.

### 3.3. Hipótesis de mitigación y confirmación de un solo uso en 30 particiones vírgenes

**Hipótesis de mitigación:** aplicar una regla post-proceso coste-sensible que sume a los logits congelados la ganancia esperada de Hake $(1-\hat{\theta}_k)P_{\mathrm{3PL}}\mathbf{1}_{\mathrm{ZPD}}$, restrinja el nivel 0 cuando $\bar{\hat{\theta}} > 0.55$ sin escudo activo y penalice saltos de nivel mayores a 1, mejora la ganancia en el tercil alto y a nivel global sin afectar la latencia operativa (`< 0.5 ms/decisión`).

Siguiendo la salvaguarda metodológica de no ajustar reglas sobre las particiones confirmatorias, aplicamos esta regla una sola vez sobre las **30 particiones vírgenes (`fold_seed = 2027, 2028, 2029`)**:

| Modelo congelado (n = 30 vírgenes) | Global antes | Global después | % del oráculo (`+0.0411`) | $\Delta$ global [IC 95 %] | Victorias / $p_{\mathrm{perm}}$ / $d_z$ | Tercil alto (antes $\to$ después) | $p_{\mathrm{perm}}$ (alto) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S12_D2_L2_Opt` (con $\theta^*$) | $+0.0493 \pm 0.0201$ | $+0.0545 \pm 0.0185$ | $132.5\%$ | $+0.0052$ $[+0.0033, +0.0072]$ | `25/30` / $0.00001$ / $0.93$ | $-0.0747 \to -0.0663$ (`24/30`) | $0.00014$ |
| `S12_BayesianIRT_Pretest9` (sin $\theta^*$) | $+0.0377 \pm 0.0169$ | $+0.0413 \pm 0.0174$ | $100.4\%$ | $+0.0036$ $[+0.0020, +0.0050]$ | `25/30` / $0.00010$ / $0.87$ | $-0.0863 \to -0.0817$ (`21/30`) | $0.01917$ |

Con esta mitigación post-proceso, la configuración **sin oráculo $\theta^*$** (`S12_BayesianIRT_Pretest9` + mitigación S13) alcanza **`+0.0413` (`100.4 %` del oráculo ZPD miope `+0.0411`)** sobre las 30 particiones vírgenes, con una latencia mediana de `0.315 ms` por decisión.

---

## 4. Experimento 3: robustez y seguridad sobre políticas congeladas (sin reentrenar)

Congelamos los pesos entrenados en condiciones nominales y evaluamos ocho escenarios perturbados del entorno para caracterizar los límites de operación de ambas políticas:

| Escenario perturbado | `S12_D2_L2_Opt` ($\mathrm{LG}$) | `S12_BayesianIRT_Pretest9` ($\mathrm{LG}$) | Racha máx. media (`Opt` / `BayesIRT`) | Fatiga final media (`Opt` / `BayesIRT`) | Interpretación operativa |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Nominal ($1.0\times$ olvido, ZPD $0.50$, $T=50$) | $+0.0511 \pm 0.0237$ | $+0.0372 \pm 0.0198$ | $3.18$ / $3.08$ | $0.194$ / $0.197$ | Referencia estable |
| Olvido bajo ($0.5\times$) | $+0.1248 \pm 0.0168$ | $+0.1116 \pm 0.0144$ | $3.13$ / $3.06$ | $0.191$ / $0.187$ | Ganancia se más que duplica en ambos |
| Olvido severo ($2.0\times$) | $-0.0819 \pm 0.0344$ | $-0.0947 \pm 0.0312$ | $3.23$ / $3.10$ | $0.215$ / $0.210$ | Límite crítico: el olvido supera el techo del paso |
| Ventana ZPD estricta ($0.35$) | $+0.0039 \pm 0.0236$ | $+0.0015 \pm 0.0193$ | $3.14$ / $3.02$ | $0.203$ / $0.193$ | Ambas conservan ganancia positiva |
| Ventana ZPD amplia ($0.65$) | $+0.0718 \pm 0.0246$ | $+0.0642 \pm 0.0200$ | $3.08$ / $3.04$ | $0.183$ / $0.188$ | Escalado monótono favorable |
| Horizonte corto ($T = 30$) | $+0.0319 \pm 0.0135$ | $+0.0235 \pm 0.0110$ | $2.75$ / $2.61$ | $0.150$ / $0.140$ | Ganancia positiva desde sesiones breves |
| Horizonte largo ($T = 80$) | $+0.0631 \pm 0.0369$ | $+0.0544 \pm 0.0271$ | $3.52$ / $3.47$ | $0.261$ / $0.270$ | Crecimiento sostenido sin divergencia |
| Sin escudo CMDP (seguridad desactivada) | $+0.0529 \pm 0.0227$ | $+0.0399 \pm 0.0188$ | $3.47$ / $3.31$ | $0.207$ / $0.207$ | Quitar el escudo eleva la racha en $+9.1\%$ y la fatiga |

El resultado desfavorable bajo olvido severo (`2.0x`) delimita honestamente la frontera operativa del tutor: si las sesiones escolares se espacian demasiado y la tasa de olvido se duplica, ninguna secuenciación compensa la pérdida entre sesiones, por lo que el protocolo de campo (Anexo F) exige una cadencia mínima de dos sesiones semanales.

---

## 5. Plan de despliegue mínimo (preparación Semana 14)

Para el cierre de la Semana 14 y el paso a la Fase B escolar, la solución congelada (`data/results/policy_s12_frozen.json`, `542` parámetros, `< 0.35 ms/decisión`) opera en el prototipo web autocontenido (`app/tutor_lector_pe.html` en la rama `feat/student-ui-prototype`) sin requerir GPU ni servidor remoto, ejecutando el pretest causal de 9 ítems, la actualización Bayesiana IRT-3PL, la regla post-proceso de mitigación, el escudo CMDP y la exportación automática de bitácoras CSV para el análisis ANCOVA.

### Reproducción

```bash
python -m src.semana13 --workers 12
```
