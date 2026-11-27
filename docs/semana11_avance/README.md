# Avance Semana 11: Mejora de Modelos, Analisis de Errores (Slicing) y Validacion Externa

**Curso:** MIA-403 Proyecto de Investigacion II (FIIS - UNI)  
**Docente:** Dr. Glen Dario Rodriguez Rafael  
**Grupo 2:** Flores Rivera, Amit Roy / Urrego Montoya, Yasmin  
**Rama:** `feat/semana11-model-improvement-and-robustness`  

---

## 1. Diagnostico por subpoblaciones sobre el modelo base (`D2_base`)

Al segmentar por terciles de habilidad inicial $\bar{\theta}_0$ el modelo seleccionado en el corte de la Semana 9 (`D2_base`, $\mathrm{LG} = +0.0203 \pm 0.0167$, $49.4\%$ del oraculo ZPD $+0.0411$), se identifico la fuente principal de perdida en la formulacion de logits de `LinearPPO` (`src/agent_ppo_linear.py`):

$$z_a(s) = W_a^\top [x_s, 1] + w_a^\top \Phi(s, a)$$

En `D2_base`, la matriz $W \in \mathbb{R}^{90 \times 6}$ contiene $540$ parametros especificos por accion sin regularizacion, mientras que el vector compartido $w_a \in \mathbb{R}^2$ opera sobre las dos variables condicionadas a la accion (`abs_gap`, `zpd_hit`). Debido a que dos tercios de los estudiantes de entrenamiento se ubican en los terciles bajo y medio ($\bar{\theta}_0 \le 0.58$), $W_a$ sobreajusta indices de textos de dificultad media. Cuando en evaluacion ingresa un estudiante del tercil alto ($\bar{\theta}_0 > 0.58$), el termino $W_a^\top [x_s, 1]$ predomina sobre $w_a^\top \Phi(s,a)$ y asigna lecturas por debajo de su ventana ZPD, generando una ganancia promedio negativa en ese segmento ($\mathrm{LG}_{\text{alto}} = -0.1027$ y $33.0\%$ de episodios con $\mathrm{LG} < 0$).

---

## 2. Experimentos de mejora del modelo (10 corridas pareadas, 5 folds x 2 semillas)

A partir de este diagnostico se evaluaron tres lineas de mejora bajo el protocolo pareado de $1\,500$ episodios por corrida (`src/semana11.py`, resultados en `data/results/runs_semana11.json`):

1. **Ingenieria de variables condicionadas a la accion (`D3_LagCost_PPO`):** se agregaron a $\Phi(s,a)$ la ganancia esperada ponderada por rezago $(1-\theta_k)P_{\text{3PL}}\mathbf{1}_{\text{ZPD}}$ (`zpd_lag_gain`) y el indicador causal de transicion sin costo (`cost_free`).
2. **Regularizacion estructural $L_2$ y ajuste de hiperparametros (`D2_L2_HPO`):** se aplico decaimiento de pesos sobre la matriz por accion ($W \leftarrow 0.96\,W$ en cada actualizacion PPO) con $\mathrm{lr}_\pi = 0.03$ y $\mathrm{ent\_coef} = 0.005$, penalizando la memorizacion por indice de texto y concentrando la politica en $w_a^\top \Phi(s,a)$.
3. **Arquitectura con modelo del mundo (`D3_Dyna_L2`) y nuevo algoritmo de estimacion cognitiva sin oraculo (`D2_L2_BayesianIRT`):**
   - `D3_Dyna_L2` incorpora un predictor lineal de recompensa $\hat{R}(s,a)$ para suavizar la ventaja GAE.
   - `D2_L2_BayesianIRT` reemplaza la lectura del estado verdadero $\theta^*$ por un filtro secuencial IRT-3PL ponderado por informacion de Fisher (`BayesianIRTTracker`), que actualiza $\hat{\theta}_t$ unicamente a partir de las respuestas binarias $Y_t \in \{0,1\}$.

| Variante | Usa oraculo $\theta^*$ | $\mathrm{LG}$ (Media $\pm$ DE) | % del Oraculo ($+0.0411$) | $\Delta\mathrm{LG}$ vs. `D2_base` [IC 95%] | Victorias vs. `D2_base` | $p_{\text{perm}}$ | $d_z$ | Resultado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `FS0_raw13` (13 crudas) | Si | $-0.0095 \pm 0.0174$ | $-23.1\%$ | $-0.0298$ $[-0.0371, -0.0225]$ | $0/10$ | $0.0020$ | $-2.40$ | Linea base cruda |
| `FS1_zpd4` (13 crudas + 4 ZPD) | Si | $+0.0105 \pm 0.0150$ | $25.5\%$ | $-0.0098$ $[-0.0204, -0.0012]$ | $2/10$ | $0.0605$ | $-0.60$ | Sin poda |
| `D2_base` (5 limpias + 2 ZPD) | Si | $+0.0203 \pm 0.0167$ | $49.4\%$ | $0.0000$ | - | $1.0000$ | $0.00$ | Referencia Sem. 9 |
| `D3_LagCost_PPO` (Feat. Eng.) | Si | $+0.0390 \pm 0.0189$ | $95.0\%$ | $+0.0187$ $[+0.0083, +0.0284]$ | $9/10$ | $0.0137$ | $1.10$ | Mejora significativa |
| `D2_L2_HPO` (Reg. $L_2$ + HPO) | Si | $+0.0473 \pm 0.0205$ | $115.1\%$ | $+0.0270$ $[+0.0189, +0.0350]$ | $10/10$ | $0.0020$ | $1.96$ | Mejor variante con $\theta^*$ |
| `D3_Dyna_L2` (Modelo del mundo) | Si | $-0.0049 \pm 0.0938$ ($\sigma=0$) / $+0.0241$ ($\sigma=0.20$) | $58.6\%$ (en $\sigma=0.20$) | $+0.0144$ vs. `D2_base` en $\sigma=0.20$ | $7/10$ ($\sigma=0.20$) | $0.3867$ | - | Util solo bajo ruido $\sigma \ge 0.10$ |
| `D2_L2_BayesianIRT` (Fisher IRT-3PL) | **No** | $+0.0287 \pm 0.0142$ | $69.8\%$ | $+0.0084$ $[+0.0015, +0.0154]$ | $7/10$ vs. `D2_base` ($10/10$ vs. Elo) | $0.0488$ | $0.70$ | Mejor variante sin $\theta^*$ |

*Nota sobre `D2_L2_HPO` vs. Oraculo ZPD:* la heuristica de referencia Oraculo ZPD ($+0.0411$) elige de forma uniforme cualquier accion dentro de la banda $|\theta_k - b_{\text{adj}}| < 0.5$; `D2_L2_HPO` ($+0.0473$) pondera simultaneamente `zpd_hit` y la distancia continua al centro de la banda (`abs_gap`) a lo largo del horizonte GAE ($\gamma=0.99, \lambda=0.95$).

![Resultados Semana 11](fig_semana11_iteraciones_y_robustez.png)

---

## 3. Analisis de errores por terciles de habilidad inicial (Error Slicing)

| Variante | Tercil bajo ($\bar{\theta}_0 < 0.40$) | Tercil medio ($0.40 \le \bar{\theta}_0 \le 0.58$) | Tercil alto ($\bar{\theta}_0 > 0.58$) | % Episodios con $\mathrm{LG} < 0$ | Tasa de aprendizaje | Ganancia Literal ($C_1$) | Ganancia Inferencial ($C_2$) | Ganancia Critica ($C_3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D2_base` | $+0.0906$ | $+0.0386$ | $-0.1027$ | $33.0\%$ | $33.4\%$ | $+0.0136$ | $+0.0173$ | $+0.0309$ |
| `D3_LagCost_PPO` | $+0.1074$ | $+0.0588$ | $-0.0842$ | $25.3\%$ | $36.1\%$ | $+0.0221$ | $+0.0245$ | $+0.0342$ |
| `D2_L2_HPO` | $+0.1097$ | $+0.0731$ | $-0.0801$ | $22.7\%$ | $39.0\%$ | $+0.0264$ | $+0.0281$ | $+0.0369$ |
| `D2_L2_BayesianIRT` (sin $\theta^*$) | $+0.0968$ | $+0.0416$ | $-0.0812$ | $29.0\%$ | $34.4\%$ | $+0.0182$ | $+0.0195$ | $+0.0315$ |

La regularizacion sobre $W$ en `D2_L2_HPO` reduce la proporcion de episodios con ganancia negativa de $33.0\%$ a $22.7\%$ ($-10.3$ puntos porcentuales), eleva en $+89.4\%$ la ganancia en el tercil medio ($+0.0386 \to +0.0731$) y atenua la caida en el tercil alto ($-0.1027 \to -0.0801$).

---

## 4. Validacion externa y sensibilidad

1. **Transferencia a simulador externo BKT (`BKTSimulatorEnv`):** las politicas entrenadas en el simulador IRT-3PL se evaluaron sin reentrenamiento dentro de un entorno Bayesian Knowledge Tracing (Corbett & Anderson, 1994), cuya transicion de aprendizaje no utiliza el corte $|\theta_k - b_{\text{adj}}| < 0.5$:
   - `Aleatoria`: $+0.0421$
   - `Curriculo fijo`: $+0.0528$
   - `D2_base`: $+0.1131$ ($2.14\times$ sobre curriculo fijo)
   - `D3_LagCost_PPO`: $+0.1223$ ($2.32\times$ sobre curriculo fijo)
   - `D2_L2_BayesianIRT` (sin $\theta^*$): $+0.1330$ ($2.52\times$ sobre curriculo fijo)
   - `D2_L2_HPO`: $+0.1372$ ($2.60\times$ sobre curriculo fijo)
2. **Sensibilidad al ruido de medicion en $\hat{\theta}$ ($\sigma \in [0.00, 0.30]$):**
   - `D2_base` conserva $\mathrm{LG} \ge +0.0184$ hasta un ruido Gaussiano de $\sigma = 0.10$ ($\sigma=0.00 \to +0.0203$; $\sigma=0.05 \to +0.0211$; $\sigma=0.10 \to +0.0184$), cayendo a $+0.0086$ para $\sigma \ge 0.15$.
   - En niveles altos de ruido ($\sigma = 0.10$ y $\sigma = 0.20$), el suavizado de ventaja de `D3_Dyna` alcanza $+0.0236$ y $+0.0241$ frente a $+0.0097$ de `D2_base`.
3. **Evaluacion con desplazamiento de covariables ($\text{Beta}(2,4)$):** bajo un cambio en la distribucion de habilidad inicial de $\bar{\theta}_0 = 0.450$ a $0.350$ ($D_{\text{KS}} = 0.520$, $\text{PSI} = 2.926$) manteniendo fijo el escalador de entrenamiento, las variantes depuradas reducen la degradacion en $+0.0885$ puntos de $\mathrm{LG}$ respecto a `FS0`.

---

## 5. Reproduccion

```bash
python -m src.semana11 --workers 8
```

Salidas generadas:
- `data/results/runs_semana11.json`
- `figures/semana11/fig_semana11_mejoras.png`
- `docs/semana11_avance/fig_semana11_iteraciones_y_robustez.png`
