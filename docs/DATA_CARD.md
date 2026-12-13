# Data Card — Conjuntos de Datos de Simulación y Corpus Lector PE

**Versión congelada:** `v1.4-final` (Semana 14, rama `feat/semana14-resultados-finales-y-tarjetas`)  
**Autores:** Flores Rivera, Amit Roy; Urrego Montoya, Yasmin (FIIS–UNI)  
**Huella verificable del banco:** `data/item_bank.csv` · SHA-256 `07ed76f0bee0a21d...` (`data/SNAPSHOT.json`)  

---

## 1. Descripción de los conjuntos de datos empleados

El proyecto separa estrictamente los conjuntos de datos de la Fase A (*in silico*, ya ejecutados y versionados) de la Fase B (corpus narrativo y datos escolares con comité de ética, planificados para las Semanas 15–24):

| Conjunto / Archivo | Naturaleza y tamaño | Propósito en la investigación | Control de integridad y fuga |
| :--- | :--- | :--- | :--- |
| `data/item_bank.csv` (`bank_seed = 2026`) | Banco paramétrico determinista de 30 textos × 10 ítems = `300` ítems IRT-3PL ($a \sim U(0.8, 2.0)$, $b \sim \mathcal{N}(0, 1)$, $c = 0.25$, $k \in \{0, 1, 2\}$). | Entorno base de entrenamiento y evaluación reproducible. | `0` valores nulos; hash SHA-256 registrado en `data/SNAPSHOT.json`. |
| Cohorte estándar (`fold_seed = 2026`) | `100` estudiantes virtuales ($\theta_0 \sim \mathrm{Beta}(2, 2)^3$), `GroupKFold` de 5 folds (80 train / 20 test) × 2 semillas = `10` corridas pareadas. | Desarrollo, selección de variables, ablaciones y diseño de mitigación. | 5 pruebas automáticas `L1–L5 PASS` (`src/leakage_checks.py`): `0` intersección de `student_id` entre train y test. |
| Particiones vírgenes (`runs_virgen.json`, `runs_semana12.json`, `runs_semana13.json`) | 3 semillas de partición independientes (`fold_seed = 2027, 2028, 2029`) × 5 folds × 2 semillas = `30` corridas pareadas. | Evaluación confirmatoria de un solo uso (sin ajuste de hiperparámetros ni reglas sobre ellas). | Registro explícito de `train_ids`, `test_ids` y `scaler_fit_ids` por corrida. |
| Cohorte institucional ampliada (`runs_semana14.json`, `seed = 2027`) | `675` estudiantes virtuales independientes $\times 5$ folds $= 3\,375$ episodios por política (`675 000` interacciones totales) con variabilidad en 7 rasgos pedagógicos ($\theta_{0,1..3}$, asimetría, $u$, $\delta$, $\alpha_f$). | *Slicing* univariado por perfil pedagógico, puente de potencia hacia la Fase B y experimento *ceteris paribus* sobre las políticas congeladas de los 5 folds. | Generada con semilla independiente tras congelar los modelos; sin reentrenamiento y verificada por `tests/test_s14_deployment_checks.py`. |
| Entorno externo BKT (`BKTSimulatorEnv`) | Simulador Bayesian Knowledge Tracing (Corbett & Anderson, 1994) sin la regla de corte $\lvert\theta_k - b_{\mathrm{adj}}\rvert < 0.5$. | Validación cruzada fuera de familia para descartar circularidad con IRT-3PL. | Evaluación con pesos congelados en `test_ids`. |
| Corpus Lector PE (Fase B / prototipo `app/tutor_lector_pe.html`) | 6 lecturas piloto de autores peruanos (Valdelomar, Vallejo, Ribeyro, Palma, Diez-Canseco, Arguedas) en 3 niveles; expansión planificada a 30 textos y 300 ítems. | Validación psicométrica por 3 jueces expertos ($\kappa \ge 0.75$) y cuasiexperimento escolar sobre la población institucional ($N = 675$; muestra mínima $n = 120$ en 4 aulas intactas). | Sin datos personales: códigos anónimos aleatorios, consentimiento parental y asentimiento del menor (Anexo F). |

---

## 2. Preprocesamiento y saneamiento de variables

Durante la auditoría del vector crudo `FS0_raw13` se detectaron 5 columnas constantes ($\mathrm{SD} = 0$) y 3 columnas de ruido uniforme ($\sigma_{1..3} \sim U(0.05, 0.15)$) que `StandardScaler` amplificaba `34.6×`. Asimismo, se identificó que el `66.4 %` de los ítems del banco cae fuera de $[0, 1]$ por la escala normal de $b_j$. Las transformaciones aplicadas fueron:

1. **Poda de estado (`clean5`):** se conservaron únicamente las 5 señales con varianza informativa ($\theta_1, \theta_2, \theta_3, t/50, b_{t-1}$).
2. **Acoplamiento relacional en escala nativa (`zpd2`):** se calcularon `abs_gap` y `zpd_hit` antes de muestrear el ítem concreto del paso $t$ (`L3 PASS`), podando las variables colineales `zpd_prox` y `signed_gap` ($\mathrm{VIF}_{\max}$ baja de `3.96` a `2.125`).
3. **Escalado sin fuga (`L4 PASS`):** `Scaler.fit` se ejecuta exclusivamente sobre trayectorias de `train_ids` en cada fold.

---

## 3. Sesgos conocidos y salvaguardas éticas

* **Distribución sintética de dificultades:** el muestreo $b_j \sim \mathcal{N}(0, 1)$ deja pocos ítems con dificultad muy alta ($b > 0.85$), generando el sesgo de techo observado en el tercil alto ($\bar{\theta}_0 > 0.58$).
* **Privacidad de menores en la Fase B:** conforme a la Ley N.° 29733 de Protección de Datos Personales del Perú, la plataforma registra únicamente códigos anónimos aleatorios (`EST-3A-014`), manteniendo la tabla de correspondencias desconectada y cifrada bajo custodia institucional, con retiro voluntario sin impacto en la calificación escolar.
