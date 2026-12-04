# Avance Semana 12 (Último Sprint): Modelo Final, Cierre Confirmatorio de HE4, Matriz de Consistencia y Operacionalización

**Curso:** MIA-403 Proyecto de Investigación II (FIIS - UNI)  
**Docente:** Dr. Glen Dario Rodríguez Rafael  
**Grupo 2:** Flores Rivera, Amit Roy / Urrego Montoya, Yasmin  
**Rama:** `feat/semana12-final-sprint`  
**Notebook ejecutable:** [`notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb`](../../notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb)  

---

## 1. Mejoras del Último Sprint (`src/semana12.py`)

A partir de los resultados de la Semana 11 (`D2_L2_HPO = +0.0473` con oráculo y `D2_L2_BayesianIRT = +0.0287` sin oráculo) y de la observación metodológica del curso sobre el rol de las variables ZPD en la hipótesis `HE1`, el último sprint incorpora tres contribuciones evaluadas tanto en el protocolo estándar ($n = 10$ corridas) como en **30 particiones vírgenes** (`fold_seed = 2027, 2028, 2029`):

1. **Verificación sin variables ZPD manuales (`Poly2_NoZPD`):** expansión polinómica genérica de grado 2 sobre las coordenadas crudas $(\theta_k, b_{\text{adj}})$ con winsorización estándar $[-1.5, 1.5]$, sin emplear `zpd_hit`, `abs_gap` ni el umbral `0.5` del simulador. Alcanza ganancia positiva (`+0.0084` en IRT-3PL y `+0.1007` en BKT vs. `+0.0528` del currículo fijo), probando que el agente aprende sin variables ZPD manuales, mientras que la representación pedagógica regularizada logra una eficiencia muy superior.
2. **Ajuste final de regularización estructural $L_2$ (`S12_D2_L2_Opt`, decay `0.90` en $W_{90\times 6}$, $\mathrm{lr}_\pi = 0.03$, $\mathrm{ent\_coef} = 0.005$):** eleva la ganancia a **`+0.0511 ± 0.0237`** (`124.3 %` del oráculo ZPD miope `+0.0411`) en las 10 corridas estándar (`10/10` victorias sobre `D2_base`) y **`+0.0493 ± 0.0201`** (`120.0 %` del oráculo) en las **30 particiones vírgenes** (`29/30` victorias sobre `D2_base`, $\Delta = +0.0331$, IC 95 % `[+0.0279, +0.0382]`, $p_{\text{perm}} = 0.00001$, $d_z = 2.27$). Los episodios negativos caen de `33.0 %` (`D2_base`) a **`20.5 %`** (`-12.5` pp).
3. **Cierre confirmatorio de `HE4` sin oráculo (`S12_BayesianIRT_Pretest9`):** inicializa el estimador Bayesiano IRT-3PL por información de Fisher mediante un pretest diagnóstico causal de 9 ítems (3 por competencia en $b \in \{0.20, 0.50, 0.80\}$, respuestas binarias $Y \in \{0, 1\}$, sin acceso a $\theta^*$ ni modificación de $\theta$) acoplado a la política regularizada ($L_2 = 0.85$). Alcanza **`+0.0372 ± 0.0198`** (`90.6 %` del oráculo) en las 10 corridas estándar y **`+0.0377 ± 0.0169`** (**`91.7 %` del oráculo ZPD `+0.0411`**) en las **30 particiones vírgenes** (`29/30` victorias sobre `D2_base` con oráculo, $p_{\text{perm}} = 0.00001$, $d_z = 1.62$), superando el criterio de `HE4` ($\ge 80\%$) y logrando `+0.1409` en el simulador externo BKT (`2.67x` el currículo fijo).

![Resultados Semana 12](fig_semana12_final.png)

---

## 2. Tabla Confirmatoria sobre 30 Particiones Vírgenes (`fold_seed = 2027, 2028, 2029`)

| Variante | Usa oráculo $\theta^*$ | $\mathrm{LG}$ ($n=10$ std) | $\mathrm{LG}$ ($n=30$ vírgenes) | % del Oráculo ($+0.0411$) | $\Delta$ vs. `D2_base` ($n=30$) [IC 95 %] | Victorias ($n=30$) | $p_{\text{perm}}$ | $d_z$ | BKT externo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FS0_raw13` | Sí | $-0.0095 \pm 0.0174$ | $-0.0062 \pm 0.0194$ | $-15.2\%$ | $-0.0225$ $[-0.0287, -0.0163]$ | $4/30$ | $0.00001$ | $-1.29$ | - |
| `FS1_zpd4` | Sí | $+0.0105 \pm 0.0150$ | $+0.0082 \pm 0.0194$ | $20.0\%$ | $-0.0080$ $[-0.0125, -0.0033]$ | $7/30$ | $0.00222$ | $-0.63$ | - |
| `Poly2_NoZPD` (sin ZPD) | Sí | $+0.0084 \pm 0.0221$ | - | $20.4\%$ | - | - | - | - | $+0.1007$ |
| `D2_base` (Sem. 9/10) | Sí | $+0.0203 \pm 0.0167$ | $+0.0162 \pm 0.0170$ | $39.5\%$ | $0.0000$ | - | $1.00000$ | - | $+0.1131$ |
| `S12_BayesianIRT_Pretest9` | **No** | **$+0.0372 \pm 0.0198$** | **$+0.0377 \pm 0.0169$** | **`91.7 %`** | **`+0.0215` $[+0.0168, +0.0262]$** | **`29/30`** | **`0.00001`** | **`1.62`** | **`+0.1409`** |
| `S12_D2_L2_Opt` | Sí | **$+0.0511 \pm 0.0237$** | **$+0.0493 \pm 0.0201$** | **`120.0 %`** | **`+0.0331` $[+0.0279, +0.0382]$** | **`29/30`** | **`0.00001`** | **`2.27`** | **`+0.1409`** |

---

## 3. Artefactos Generados y Reproducción

* **Código reproducible:** `src/semana12.py` (`python -m src.semana12 --workers 12`)
* **Resultados JSON:** `data/results/runs_semana12.json`
* **Política congelada exportada para despliegue:** `data/results/policy_s12_frozen.json`
* **Matriz de consistencia y operacionalización final:** [`docs/matriz_consistencia.md`](../matriz_consistencia.md)
* **Notebook interactivo pre-ejecutado:** [`notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb`](../../notebooks/05_Ultimo_Sprint_Modelo_Final_y_Matriz_Consistencia.ipynb)
