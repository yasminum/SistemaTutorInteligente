# Guion de Defensa de Tesis y Anexo Reproducible — Grupo 2 (FIIS–UNI)

**Título de la tesis:** Sistema de Tutoría Inteligente Adaptativa para Comprensión Lectora mediante Deep Reinforcement Learning Integrado con MSKT y NeuralCD: Un Enfoque Basado en Literatura Peruana  
**Programa:** Maestría en Ciencias con Mención en Inteligencia Artificial — Unidad de Posgrado FIIS–UNI  
**Autores:** Amit Roy Flores Rivera y Yasmin Urrego Montoya  
**Asesora:** Mg. Ing. María Fernanda Tejada Begazo  
**Docente del curso (MIA-403):** Dr. Glen Darío Rodríguez Rafael  
**Versión congelada de evidencia:** `v1.4-final` (rama `feat/semana14-resultados-finales-y-tarjetas`, commit `65be674`)  
**Prototipo web en vivo:** https://tutor-lector-pe.vercel.app  

---

## 1. Guion cronometrado de sustentación oral (12 minutos exactos)

La distribución reparte el tiempo de manera equilibrada entre ambos expositores (6 minutos cada uno) y deja un margen de 3 minutos para preguntas dentro de la ventana oficial de 12 a 15 minutos del sílabo MIA-403. Todas las cifras pronunciadas coinciden exactamente con el borrador de tesis (`Borrador_Tesis_UNI_Grupo2_v1.docx` y `.pdf`) y con el código congelado en el commit `65be674`.

| Tiempo | Diapositiva | Expositor | Foco narrativo clave |
| --- | --- | --- | --- |
| 00:00 – 00:40 | 1. Portada oficial | Yasmin Urrego | Presentación del equipo, título y los tres hallazgos titulares |
| 00:40 – 01:45 | 2. Problema (PISA 2022) y DSR | Yasmin Urrego | Brecha lectora en el Perú y separación explícita Fase A / Fase B |
| 01:45 – 02:45 | 3. Matriz de consistencia biyectiva | Yasmin Urrego | Reglas falsables PG–PE / OG–OE / HG–HE y reubicación de HE4 post-hoc |
| 02:45 – 03:50 | 4. Anti-fuga L1–L5 y Errata | Amit Flores | Pruebas automatizadas 7/7 PASS y transparencia sobre el retiro de cifras tempranas |
| 03:50 – 05:05 | 5. Confirmatoria en n = 30 vírgenes | Amit Flores | Salto de FS0 a D2 y cierre de la brecha del oráculo (100.4 % sin θ*) |
| 05:05 – 06:10 | 6. Ablación y ruptura de circularidad | Amit Flores | Caída de −0.0756 sin flujo ZPD y transferencia cero-tiro a BKT (2.67× BAU) |
| 06:10 – 07:15 | 7. Slicing univariado ceteris paribus | Yasmin Urrego | Variación de una dimensión a la vez en 5 folds y rescate del tercil alto |
| 07:15 – 08:20 | 8. Drivers de error en N = 675 | Yasmin Urrego | Regresión estandarizada (olvido, lectura crítica, fatiga neutralizada) y alumno #68 |
| 08:20 – 09:20 | 9. Perfilado operativo en CPU local | Amit Flores | 542 parámetros, 36.5 KB de RAM, 0.142 ms individual y 33.2 ms para 675 alumnos |
| 09:20 – 10:15 | 10. Demo en vivo del prototipo web | Amit Flores | Recorrido real por tutor-lector-pe.vercel.app y Modo Investigador |
| 10:15 – 11:10 | 11. Puente Fase A hacia Fase B | Yasmin Urrego | 98.5 % supera BAU (d = 0.61), potencia ANCOVA con ICC y Ley N.° 29733 |
| 11:10 – 12:00 | 12. Conclusiones y hoja de ruta | Yasmin Urrego | Balance honesto entre lo verificado en Fase A y el cierre escolar en Fase B |

### Libreto detallado por diapositiva

**Diapositiva 1 · Portada (00:00 – 00:40 · Yasmin Urrego)**  
«Buenos días, doctor Rodríguez y miembros del jurado. Somos Yasmin Urrego y Amit Flores, del Grupo 2. Hoy presentamos el borrador integral de nuestra tesis sobre un sistema de tutoría inteligente adaptativa para la comprensión lectora basado en literatura peruana. Antes de entrar al detalle metodológico, quiero adelantar las tres evidencias congeladas en nuestra versión `v1.4-final`: sin leer la habilidad real del estudiante, nuestra política alcanza el 100.4 % del oráculo ZPD en 30 particiones vírgenes; al transferirse sin reentrenamiento a un simulador externo BKT supera en 2.67 veces al currículo fijo; y en una cohorte virtual de 675 escolares mejora al 98.5 % de los estudiantes con una latencia de 0.14 milisegundos en CPU local.»

**Diapositiva 2 · Problema y enfoque DSR (00:40 – 01:45 · Yasmin Urrego)**  
«El punto de partida es una brecha educativa concreta: según PISA 2022, solo el 50 % de los escolares peruanos alcanza el nivel mínimo en comprensión lectora frente al 74 % de la OCDE. El problema técnico subyacente tiene dos caras: por un lado, estimar cuánto domina cada estudiante en las competencias literal, inferencial y crítica; por otro, decidir qué lectura asignarle para mantenerlo dentro de su Zona de Desarrollo Próximo sin aburrirlo ni frustrarlo. Para resolverlo con rigor adoptamos el marco *Design Science Research* de Wieringa, separando de forma estricta la Fase A computacional —que hoy presentamos ejecutada y verificada— de la Fase B escolar en aula real con una población proyectada de 675 estudiantes de tercer grado de secundaria.»

**Diapositiva 3 · Matriz de consistencia biyectiva (01:45 – 02:45 · Yasmin Urrego)**  
«Nuestra matriz establece una correspondencia exacta uno a uno entre los cinco problemas, cinco objetivos y cinco hipótesis, cerrando cada una con una regla matemática falsable antes de observar los resultados. Quiero subrayar una mejora directa que incorporamos tras su observación en clase: la antigua hipótesis sobre la importancia de variables fue reubicada como la hipótesis específica HE4 de auditoría *post-hoc*, al cierre del flujo de validación, de modo que las hipótesis HE1 a HE3 evalúen estrictamente el desempeño causal del modelo y HE4 audite la coherencia de los pesos una vez que el modelo demostró funcionar. Ahora doy pase a Amit para exponer los controles de integridad y los resultados confirmatorios.»

**Diapositiva 4 · Anti-fuga L1–L5 y Errata documentada (02:45 – 03:50 · Amit Flores)**  
«Gracias, Yasmin. La literatura reciente advierte que muchos tutores inteligentes fallan en reproducibilidad por fugas de información. Por ello implementamos cinco controles automatizados, de L1 a L5: partición estricta por identificador de estudiante, escalado aislado al conjunto de entrenamiento, bloqueo total del oráculo en la versión desplegable, semillas y huellas SHA-256 congeladas, y ausencia de fuga temporal en los nueve ítems diagnósticos. Los siete tests unitarios aprueban en 0.16 segundos. Además, en el Anexo 2 documentamos formalmente una errata: al auditar el código comprobamos que las cifras tempranas de 0.50 a 0.53 superaban el techo físico de 0.3255 en 50 pasos del simulador. Las retiramos con transparencia, enmendamos la hipótesis general a un umbral relativo frente al oráculo y regeneramos toda la evidencia sobre 30 particiones vírgenes.»

**Diapositiva 5 · Evolución confirmatoria en n = 30 particiones vírgenes (03:50 – 05:05 · Amit Flores)**  
«En esta gráfica vemos la progresión completa sobre las 30 particiones vírgenes que nunca se tocaron durante el diseño. El agente PPO sobre el vector crudo FS0 obtuvo una ganancia negativa de −0.0062. Al podar ocho variables ruidosas e introducir las dos señales relacionales de la ZPD en el vector D2, la ganancia subió a +0.0162, superando a FS1 en +0.0080 con *p* ajustado por Holm de 0.00229. Finalmente, con regularización L2, mitigación de techo y el filtro Bayesiano IRT-3PL de nueve ítems iniciales, nuestra política desplegable sin oráculo alcanzó +0.0413 —exactamente el 100.4 % del oráculo ZPD miope— ganando en 25 de 30 corridas frente a la versión previa sin oráculo (*p* = 0.00010), mientras la cota superior con oráculo llegó a +0.0545.»

**Diapositiva 6 · Ablación de recompensa y ruptura de circularidad (05:05 – 06:10 · Amit Flores)**  
«Sometimos la política congelada a dos pruebas exigentes para descartar atajos estadísticos. Primero, en la ablación de recompensa de la izquierda, al retirar el término de flujo pedagógico la tasa de acierto subió engañosamente de 68.0 % a 70.5 %, pero la ganancia de aprendizaje se desplomó de +0.0511 a −0.0245 (*p* = 0.0020): esto confirma que el agente no cae en *reward hacking* asignando lecturas fáciles. Segundo, para romper la circularidad con el simulador IRT-3PL, transferimos la política congelada sin reentrenar ningún peso a un simulador externo BKT de naturaleza discreta: allí alcanzó +0.1409 frente a +0.0528 del currículo fijo, es decir, 2.67 veces superior; además, el control `Poly2_NoZPD` sin etiquetas ZPD también superó ampliamente a la referencia. Devuelvo el pase a Yasmin para el análisis por subpoblaciones.»

**Diapositiva 7 · Slicing univariado ceteris paribus (06:10 – 07:15 · Yasmin Urrego)**  
«Respondiendo directamente a la pregunta central que nos planteó en clase sobre si el tutor funciona igual para todos los perfiles de estudiantes, diseñamos un experimento *ceteris paribus* sobre los cinco folds donde variamos una sola dimensión pedagógica a la vez manteniendo las demás en su mediana. Como muestran los paneles, la política sin oráculo conserva una ventaja sostenida frente al currículo fijo en todos los terciles. En particular, la regla post-proceso incorporada rescató el tercil de alto desempeño inicial —donde los textos resultan demasiado fáciles—, elevando su ganancia de −0.0747 a −0.0663 en 24 de 30 corridas (*p* = 0.00014) sin perjudicar a los estudiantes de nivel bajo o medio.»

**Diapositiva 8 · Drivers de error en la cohorte institucional N = 675 (07:15 – 08:20 · Yasmin Urrego)**  
«Escalamos la evaluación a los 675 alumnos virtuales de la población institucional a lo largo de los cinco folds, acumulando 3 375 episodios y 675 000 interacciones. La regresión estandarizada explica el 78.8 % de la varianza de la ganancia y responde exactamente qué características influyen en los errores: la tasa de olvido es el principal freno de la ganancia (beta −0.523), la plasticidad de aprendizaje es el segundo motor positivo (+0.409), la baja lectura crítica explica el mayor volumen de respuestas erróneas (beta −0.316) y, como validación directa de nuestro escudo de seguridad CMDP, la fatiga lectora quedó neutralizada con un aporte nulo a la pérdida de aprendizaje. A la derecha se observa además la traza verificable del alumno #68 sobre 30 réplicas.»

**Diapositiva 9 · Perfilado operativo en CPU local (08:20 – 09:20 · Amit Flores)**  
«Para que un tutor sea viable en un colegio público del Perú no puede depender de GPUs costosas. Nuestra política congelada ocupa solo 542 parámetros y 36.54 kilobytes de memoria RAM pico. En una CPU local estándar, la latencia individual al percentil 95 es de 0.142 milisegundos —más de mil veces por debajo del umbral de 150 milisegundos—. Al atender simultáneamente a toda la institución de 675 estudiantes, tarda 33.19 milisegundos en un solo hilo y apenas 0.379 milisegundos en ejecución vectorizada por lotes, con cero por ciento de errores.»

**Diapositiva 10 · Demo en vivo del prototipo web (09:20 – 10:15 · Amit Flores)**  
«*(Abrir en el navegador `https://tutor-lector-pe.vercel.app` durante 25 segundos)* Todo el motor que acabamos de perfilar ya corre en producción del lado del cliente sin servidor intermedio. El estudiante ingresa únicamente con un código anónimo tras aceptar su asentimiento informado, responde nueve ítems diagnósticos calibrados sobre fragmentos de autores peruanos como Valdelomar y Ribeyro, y a partir del paso diez la política congelada decide la siguiente lectura. *(Hacer clic en «Modo Investigador»)* Al activar el Modo Investigador, el docente o el jurado puede auditar en tiempo real la evolución de las tres habilidades estimadas, los pesos exactos −1.5728 y +1.0297, el ranking de acciones y la exportación en JSON.»

**Diapositiva 11 · Puente Fase A hacia Fase B y potencia ANCOVA (10:15 – 11:10 · Yasmin Urrego)**  
«Con la cohorte virtual de 675 alumnos construimos un puente estadístico riguroso hacia el cuasiexperimento escolar: el 98.5 % de los estudiantes superó al currículo fijo, proyectando un tamaño del efecto ANCOVA de 0.61. Mediante 800 simulaciones Monte Carlo con correlación intraclase de 0.03 y factor de diseño de 1.87 demostramos que trabajar con solo dos aulas o 60 alumnos resulta insuficiente (potencia de 36 % con efecto aula). Por ello fijamos como mínimo operativo 120 estudiantes en cuatro aulas intactas —que aseguran 83.8 % de potencia clásica— y como meta óptima 180 estudiantes en seis aulas para alcanzar 83.5 % de potencia incluso ajustando por efecto aula, resguardando la privacidad de menores bajo la Ley N.° 29733 con códigos aleatorios desconectados y tabla cifrada.»

**Diapositiva 12 · Conclusiones, límites honestos y cierre (11:10 – 12:00 · Yasmin Urrego)**  
«En síntesis, cumplimos los objetivos OE1 a OE4 en simulación reproducible y dejamos el artefacto web y el diseño muestral listos para el OE5. Mantenemos total honestidad científica sobre la frontera actual: las cifras confirmadas pertenecen a la Fase A computacional; la calibración empírica por jueces de los 300 ítems peruanos, el reemplazo modular del estimador Bayesiano por MSKT y NeuralCD sobre datos reales y el cuasiexperimento escolar constituyen la Fase B ya planificada para las semanas 15 a 24. Muchas gracias por su atención; quedamos atentos a sus preguntas.»

---

## 2. Banco de respuestas de 30 segundos para preguntas del jurado

### Pregunta 1 · Generalización y circularidad del simulador IRT-3PL *(apoyarse en Diapositiva 13)*
«Reconocemos ese riesgo de forma explícita en nuestras amenazas a la validez y lo atacamos con dos pruebas independientes. Primero, transferimos los pesos congelados sin reentrenamiento alguno a un simulador externo BKT que usa una dinámica de Markov discreta sin ventana continua ZPD, y nuestra política sin oráculo obtuvo +0.1409 frente a +0.0528 del currículo fijo (2.67 veces superior). Segundo, evaluamos `Poly2_NoZPD`, retirando del estado las dos variables ZPD, y aun así venció a la referencia en ambos simuladores (+0.0084 en IRT-3PL y +0.1007 en BKT). Eso confirma aprendizaje de una regla pedagógica generalizable y no memorización del entorno.»

### Pregunta 2 · Eliminación del oráculo $\theta^*$ y rol de MSKT / NeuralCD *(apoyarse en Diapositiva 13)*
«Precisamente para cerrar esa brecha construimos `Final_S14_SinOraculo`, que jamás lee la habilidad verdadera del simulador: opera solo sobre respuestas binarias mediante un filtro Bayesiano secuencial IRT-3PL inicializado con nueve ítems diagnósticos. En las 30 particiones vírgenes logró +0.0413, que equivale al 100.4 % del oráculo ZPD miope (+0.0411), frente a una cota con oráculo de +0.0545. El contrato de estado del agente PPO recibe únicamente el vector estimado $\hat{\theta}_t$; por ello, una vez recolectadas las trazas reales en la Fase B, MSKT y NeuralCD se acoplarán como reemplazo modular del filtro Bayesiano sin modificar la política de decisión.»

### Pregunta 3 · Recompensa matemática vs. aprendizaje real y manejo de la Errata *(apoyarse en Diapositiva 14)*
«Separamos ambos planos mediante la ablación de recompensa: cuando retiramos el término de flujo pedagógico $\hat{F}$, la tasa de acierto subió de 68.0 % a 70.5 %, pero la ganancia neta cayó en −0.0756 (de +0.0511 a −0.0245, *p* = 0.0020), demostrando que nuestra recompensa penaliza las lecturas triviales. Respecto a la errata del Anexo 2, la asumimos como garantía de rigor: al auditar el repositorio descubrimos que cifras tempranas de 0.50–0.53 excedían el techo físico de 0.3255 en 50 pasos; las retiramos proactivamente y re-ejecutamos toda la evidencia verificable desde el commit `65be674`.»

### Pregunta 4 · Validación psicométrica del Corpus de Literatura Peruana *(apoyarse en Diapositiva 14)*
«Diferenciamos con claridad que la Fase A utilizó un banco paramétrico determinista y que la validez psicométrica real de los 30 textos y 300 ítems de autores peruanos corresponde a la preparación inmediata de la Fase B. Para evitar asignar dificultades arbitrarias, cada texto e ítem pasará por tres filtros: matriz Q detallada por competencia (literal 40 %, inferencial 30 %, crítica 30 %), validación por juicio de expertos docentes con coeficiente V de Aiken ≥ 0.80 y concordancia $\kappa \ge 0.75$, y un pilotaje empírico con calibración IRT y confiabilidad KR-20 ≥ 0.70 antes de ingresar al aula.»

### Pregunta 5 · Efecto aula (ICC), tamaño muestral y Ley N.° 29733 *(apoyarse en Diapositiva 15)*
«Nuestras simulaciones Monte Carlo con correlación intraclase ICC = 0.03 (DEFF = 1.87) confirmaron que usar dos aulas o 60 alumnos sería subpotenciado (36 % de potencia). Por eso descartamos ese esquema y definimos cuatro aulas intactas (n = 120, potencia clásica 83.8 %) como mínimo operativo y seis aulas (n = 180, potencia 83.5 % ajustada por ICC) como meta óptima, analizando los datos mediante ANCOVA con pretest como covariable y modelo lineal mixto con intercepto aleatorio por aula/docente. En ética de menores no usamos hashes reversibles de DNI: asignamos códigos aleatorios desconectados con tabla de correspondencias cifrada AES-256 fuera de línea bajo la Ley N.° 29733.»

### Pregunta 6 · Reubicación de HE4 y hallazgo del slicing univariado *(apoyarse en Diapositivas 3, 7 y 8)*
«Reubicamos la verificación de importancia de rasgos como hipótesis HE4 *post-hoc* porque primero debía comprobarse que el modelo generaliza en particiones vírgenes y en BKT antes de interpretar sus pesos (`w_a = [−1.5728, +1.0297]`, `VIF = 2.125`). Sobre esa política validada, el *slicing* univariado de una variable a la vez y la regresión en los 675 alumnos mostraron exactamente dónde se concentran los fallos: el olvido ($\beta = -0.523$) gobierna la ganancia, la baja lectura crítica ($\beta = -0.316$) gobierna los errores de respuesta y el escudo CMDP neutralizó por completo la fatiga ($\Delta R^2 = 0.000$).»

---

## 3. Anexo reproducible (estándar Semana 16 — UNI MIA-403)

### 3.1 Entorno de ejecución verificado

| Componente | Especificación verificada |
| --- | --- |
| Repositorio público | https://github.com/yasminum/SistemaTutorInteligente |
| Rama de evidencia congelada | `feat/semana14-resultados-finales-y-tarjetas` (commit `65be674`) |
| Rama de borrador de tesis v1 | `feat/semana15-borrador-tesis-v1` |
| Demostración web en producción | https://tutor-lector-pe.vercel.app (`app/tutor_lector_pe.html`) |
| Intérprete y librerías base | Python 3.12 · `numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn` |
| Hardware utilizado | CPU local estándar (x64, sin GPU requerida) |
| Semillas fijas | Banco: `bank_seed=2026`; desarrollo: `fold_seed=2026`; vírgenes: `fold_seed ∈ {2027, 2028, 2029}` |
| Huella SHA-256 (`data/item_bank.csv`) | `07ed76f0bee0a21da9e7b820b4990dda1e8024695353c9308672b961b48d4706` |

### 3.2 Verificación independiente paso a paso

Un revisor externo o miembro del jurado puede regenerar los controles anti-fuga, las métricas confirmatorias, la cohorte de `N = 675` estudiantes, el perfilado de latencia y las cinco figuras de publicación ejecutando:

```bash
# 1. Clonar repositorio y situarse en la versión congelada v1.4-final
git clone https://github.com/yasminum/SistemaTutorInteligente.git
cd SistemaTutorInteligente
git checkout feat/semana14-resultados-finales-y-tarjetas

# 2. Instalar dependencias reproducibles
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# 3. Verificar integridad SHA-256 del banco de ítems
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('data/item_bank.csv').read_bytes()).hexdigest())"
# Salida esperada: 07ed76f0bee0a21da9e7b820b4990dda1e8024695353c9308672b961b48d4706

# 4. Ejecutar suite completa anti-fuga L1-L5 y controles de despliegue (7/7 PASS)
python -m unittest discover -s tests -v

# 5. Regenerar paquete final Semana 14 (cohorte N=675, potencia ANCOVA, latencia y 5 figuras 300 DPI)
python -m src.semana14
```

### 3.3 Inventario de artefactos congelados para auditoría

| Artefacto | Ruta en repositorio | Propósito verificable |
| --- | --- | --- |
| Banco psicométrico IRT-3PL | `data/item_bank.csv` | 30 textos × 10 ítems deterministas con huella SHA-256 |
| Corridas vírgenes confirmatorias | `results/runs_virgen.json` | 90 registros pareados (`FS0`, `FS1`, `D2`, `fold_seed` 2027–2029) |
| Consolidación S13 (ablación y 5-slice) | `results/runs_semana13.json` | Ablación de recompensa (`−0.0756`) y mitigación tercil alto |
| Paquete final S14 (`N = 675`, SLO, ANCOVA) | `results/runs_semana14.json` | Cohorte 3 375 episodios, regresión, alumno #68 y perfilado CPU |
| Política congelada de despliegue | `results/policy_s12_frozen.json` | 542 parámetros y pesos `w_a = [−1.5728, +1.0297]` |
| Cuaderno reproducible de cierre | `notebooks/07_Cierre_S14_Resultados_Finales_y_Tarjetas.ipynb` | 7/7 celdas ejecutadas sin errores y figuras incrustadas |
| Model Card y Data Card | `docs/MODEL_CARD.md`, `docs/DATA_CARD.md` | Alcances, sesgos acotados, ética y plan de contingencia |
| Prototipo web autocontenido | `app/tutor_lector_pe.html` | Interfaz operativa en https://tutor-lector-pe.vercel.app |
| Borrador integral de tesis v1 | `docs/Borrador_Tesis_UNI_Grupo2_v1.docx` y `.pdf` | Plantilla oficial UNI 4 capítulos + Anexos 1 y 2 |
| Presentación de defensa (15 láminas) | `docs/Defensa_Tesis_UNI_Grupo2_v1.pptx` | 12 diapositivas principales + 3 diapositivas de respaldo Q&A |

### 3.4 Checklist de cierre institucional y Release `v1.0-thesis-final`

- [x] Suite automatizada anti-fuga (`L1–L5`) y despliegue: `7/7 PASS` en `0.16 s`.
- [x] Evidencia confirmatoria (`n = 30` vírgenes), transferencia BKT y cohorte `N = 675` congeladas en `commit 65be674`.
- [x] Borrador de tesis alineado a la plantilla oficial UNI-UPG-FIIS en `.docx`, `.tex` y `.pdf` (sin errores de compilación ni referencias rotas).
- [x] Presentación de sustentación (`15` diapositivas) y guion cronometrado de 12 minutos con respuestas de respaldo.
- [x] Prototipo web desplegado y verificable en https://tutor-lector-pe.vercel.app.
- [ ] **Pendiente administrativo crítico (Criterio 7 de la rúbrica MIA-403 = 3/20 puntos):** obtener y adjuntar en el Anexo 2.E / expediente de entrega la constancia formal de aprobación del Plan de Tesis suscrita por la Asesora y la Unidad de Posgrado antes del cierre de la Semana 14.
- [ ] **Cierre de Semana 16:** incorporar observaciones de la defensa simulada, fusionar `feat/semana15-borrador-tesis-v1` a `main` y publicar la etiqueta git `v1.0-thesis-final` manteniendo público el repositorio hasta concluir la sustentación de grado.
