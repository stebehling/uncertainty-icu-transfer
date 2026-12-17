| Model | AUROC, in-domain | AUROC, transfer | Paired loss | AUPRC lift, in-domain / transfer | Slope, in-domain | Slope, transfer |
|---|---|---|---|---|---|---|
| Deep ensemble of the GRU | 0.877 | 0.808 | 0.069 | 4.22 / 3.79 | 1.01 | 0.74 |
| Deep ensemble of the LSTM | 0.872 | 0.800 | 0.072 | 4.17 / 3.68 | 0.96 | 0.68 |
| Deep ensemble of the Transformer | 0.867 | 0.802 | 0.065 | 3.90 / 3.46 | 0.94 | 0.71 |

Ensemble = mean of the ten seed models' probabilities (6); one ensemble per family, no seed interval. Jackknife ranges (nine-member ensembles) in the CSV.
