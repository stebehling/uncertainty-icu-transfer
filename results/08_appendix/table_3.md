# Table 3. Mortality discrimination and calibration in-domain and after external transfer

| Model | AUROC, in-domain | AUROC, transfer | Paired loss [seed interval] | AUPRC lift, in-domain / transfer | Slope, in-domain | Slope, transfer |
|---|---|---|---|---|---|---|
| GRU | 0.873 | 0.804 | 0.070 [0.068; 0.071] | 4.15 / 3.72 | 0.96 | 0.71 |
| LSTM | 0.868 | 0.795 | 0.073 [0.070; 0.075] | 4.10 / 3.61 | 0.92 | 0.64 |
| Transformer | 0.858 | 0.795 | 0.064 [0.062; 0.066] | 3.73 / 3.31 | 0.84 | 0.65 |
| Deep ensemble of the GRU | 0.877 | 0.808 | 0.069 | 4.22 / 3.79 | 1.01 | 0.74 |
| Deep ensemble of the LSTM | 0.872 | 0.800 | 0.072 | 4.17 / 3.68 | 0.96 | 0.68 |
| Deep ensemble of the transformer | 0.867 | 0.802 | 0.065 | 3.90 / 3.46 | 0.94 | 0.71 |

Means over ten training seeds; paired loss = AUROC in-domain minus AUROC transfer per seed, with the 95 % t-interval across the seeds. Deep ensembles: mean-probability ensemble of the ten seed models, no seed interval.
