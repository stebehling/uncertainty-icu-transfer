| Signal | Cohort separation | Error detection | Deferral (excess area) |
|---|---|---|---|
| Single model: predictive entropy | 0.501 / 0.494 / 0.491 | 0.880 / 0.882 / 0.890 | 0.031 / 0.035 / 0.031 |
| MC dropout: predictive entropy (U_total) | 0.498 / 0.492 / 0.490 | 0.881 / 0.884 / 0.888 | 0.030 / 0.033 / 0.031 |
| MC dropout: aleatoric part (U_alea) | 0.498 / 0.492 / 0.490 | 0.881 / 0.884 / 0.888 | 0.030 / 0.033 / 0.031 |
| MC dropout: mutual information (MI) | 0.498 / 0.497 / 0.491 | 0.825 / 0.800 / 0.852 | 0.043 / 0.054 / 0.042 |
| Deep ensemble: predictive entropy (U_total) | 0.502 / 0.496 / 0.490 | 0.882 / 0.884 / 0.892 | 0.030 / 0.033 / 0.031 |
| Deep ensemble: aleatoric part (U_alea) | 0.502 / 0.495 / 0.491 | 0.882 / 0.885 / 0.892 | 0.030 / 0.033 / 0.031 |
| Deep ensemble: mutual information (MI) | 0.500 / 0.512 / 0.487 | 0.816 / 0.793 / 0.872 | 0.045 / 0.056 / 0.037 |
| MC dropout: logit variance (epistemic) | 0.504 / 0.509 / 0.510 | 0.300 / 0.293 / 0.167 | 0.302 / 0.327 / 0.390 |
| Density: class-conditional Gaussian | 0.540 / 0.544 / 0.543 | 0.796 / 0.739 / 0.758 | 0.048 / 0.073 / 0.067 |

Cells: GRU / LSTM / Transformer, means over ten seeds (ensembles: one value); rounded once, from the unrounded mean, to three decimals.
