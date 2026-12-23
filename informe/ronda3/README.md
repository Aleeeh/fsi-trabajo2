# Tercera ronda · Validación

T5 se recupera de la segunda ronda. T6 quita el aumento. T7 añade suavizado a T5.
Cada semilla enlaza las curvas. La última columna cuenta errores entre las predicciones con confianza ≥ 90 % sobre tres repeticiones de las mismas 365 fotos.

| Modelo | 1337 | 1338 | 1339 | Exactitud ± desv. (%) | F1 macro (%) | Pérdida | Errores / alta confianza |
|---|---:|---:|---:|---:|---:|---:|---:|
| T5 | [96.16](../ronda2/t5_s1337/curvas.png) | [96.16](../ronda2/t5_s1338/curvas.png) | [96.44](../ronda2/t5_s1339/curvas.png) | 96.26 ± 0.16 | 96.21 | 0.213 | 22 / 1030 |
| T6 | [94.52](t6_s1337/curvas.png) | [95.34](t6_s1338/curvas.png) | [94.79](t6_s1339/curvas.png) | 94.89 ± 0.42 | 94.84 | 0.228 | 32 / 1019 |
| T7 | [95.62](t7_s1337/curvas.png) | [96.44](t7_s1338/curvas.png) | [95.89](t7_s1339/curvas.png) | 95.98 ± 0.42 | 95.92 | 0.187 | 2 / 756 |

[Métricas](metricas.csv) · [Decisiones](../../DIARIO_EXPERIMENTAL.md) · [Créditos de las fotos](../v2/flowers_LICENSE.txt)
