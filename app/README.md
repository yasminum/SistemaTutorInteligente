# Prototipo de Interfaz de Interacción con Estudiantes (`Corpus Lector PE`)

Primera interfaz web funcional para la Fase B (validación con estudiantes de 3.° de secundaria), operando con los pesos congelados de la política `S12_BayesianIRT_Pretest9` (`data/results/policy_s12_frozen.json`).

## Uso local (sin instalación ni servidor)

Abrir directamente el archivo `app/tutor_lector_pe.html` en cualquier navegador moderno (Chrome, Edge o Firefox). Funciona 100 % sin conexión para laboratorios escolares.

## Flujo implementado

1. **Ingreso anónimo y asentimiento informado:** código de estudiante (`EST-3A-014`) y sección, sin datos personales.
2. **Pretest diagnóstico causal (9 ítems):** 3 ítems por competencia (`C1` Literal, `C2` Inferencial, `C3` Crítica) en dificultades calibradas `b in {0.20, 0.50, 0.80}` para inicializar el filtro Bayesiano IRT-3PL por información de Fisher (`PretestBayesianIRTTracker`).
3. **Práctica adaptativa con Literatura Peruana:** 6 lecturas en 3 niveles de dificultad y andamiaje (Nivel 0 con pista de apoyo, Nivel 1 estándar, Nivel 2 desafío crítico) seleccionadas en vivo mediante `argmax_a w_a · Phi(s, a)` con `w_a = [-1.5728, +1.0297]` y escudo CMDP antifrustración (racha >= 4 errores reduce a Nivel 0).
4. **Modo Investigador (panel lateral conmutable):** muestra en tiempo real las estimaciones `theta_hat`, la varianza posterior, el estado del escudo y el ranking de logits PPO de las acciones candidatas.
5. **Reporte final y exportación:** descarga la bitácora completa por paso en formato CSV (lista para análisis ANCOVA) y JSON.
