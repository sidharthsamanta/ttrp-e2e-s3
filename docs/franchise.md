# Apply the pipeline to a second shop

Run `make raw data split baseline train` separately on each shop, using the original seed on the original branch and the issued seed on this franchise branch. The same chronological split, data checks and training command are used for both. The sealed test is untouched.

| Shop | Candidate | Brier | Log loss | ROC AUC |
|---|---|---:|---:|---:|
| Original, seed 8 | baseline | 0.2175 | 0.6268 | 0.5000 |
| Original, seed 8 | tree | 0.1793 | 0.5364 | 0.7538 |
| Franchise, seed 49 | baseline | 0.2137 | 0.6188 | 0.5000 |
| Franchise, seed 49 | tree | 0.1755 | 0.5751 | 0.7643 |

The best validation choice was tree for the original shop and tree for the franchise. The franchise's best validation Brier loss changed by -0.0038. Validate on each shop locally before use, because the two shops need not have the same customer mix or buying frequency.
