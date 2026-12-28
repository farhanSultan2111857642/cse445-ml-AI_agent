# Benchmark ground truth (direct tool call, no LLM)

Generated 2026-12-27 23:25

| Dataset | Model | CV mean acc (5-fold) | Std | 95% CI | Time (s) |
|---|---|---|---|---|---|
| iris | logistic_regression | 0.9533 | 0.0506 | [0.891, 1.000] | 0.12 |
| iris | random_forest | 0.9467 | 0.0298 | [0.910, 0.984] | 0.94 |
| iris | svc **(best)** | 0.9600 | 0.0435 | [0.906, 1.000] | 0.03 |
| breast_cancer | logistic_regression | 0.9737 | 0.0186 | [0.951, 0.997] | 0.09 |
| breast_cancer | random_forest | 0.9561 | 0.0138 | [0.939, 0.973] | 1.64 |
| breast_cancer | svc **(best)** | 0.9772 | 0.0182 | [0.955, 1.000] | 0.05 |
