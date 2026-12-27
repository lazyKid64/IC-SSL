# Paper vs. released code

Checked against arXiv:2512.15934v2 and `Jason-fan20/ICL_Semi` at commit `8a64708`.
"Run" = confirmed by running the code. "Read" = seen in the source, not separately tested.

| # | Topic | Paper | Released code | How checked |
|---|---|---|---|---|
| 1 | Label threshold | Set per shape (App. E.1): cylinder 1.0, sphere π/3, cone 0.5, torus 0.5, Swiss roll median split | `run_image.sh` passes 1.5, 1.5, 0.3, 2.5, 0.5, but `get_or_generate_data_product` never reads the value and uses 0.5 for every shape | Run: labels are identical for thresholds 0.5, 1.0 and 1.5. Cylinder class 1 is 6.4 % of points |
| 2 | Graph behind the "exact" eigenvectors | RBF of coordinate distance, all pairs (Sec. 3.1) | RBF of the true **geodesic** distance, 6 nearest neighbours only | Run: edge weights match geodesic distances; on the cylinder 69 % of edges agree with a Euclidean 6-NN graph |
| 3 | Random scale, rotation, translation | Applied to every context (App. D) | Not applied in the generator that `run_image.sh` uses | Run: all cylinders are centred with radius 1.8 |
| 4 | Cylinder radius | 1 | 1.8 in the coordinates, but the geodesic distance uses radius 1 | Run |
| 5 | Training objective | All modules trained jointly on a combined loss | Stage 1 trains the ICL head on exact eigenvectors (101 epochs), then all modules on the ICL loss only (3,001 epochs). Laplacian and eigenvector loss weights are 0 | Read |
| 6 | Parameter count | 10,852, "does not scale with n" (Table 7, Remark 1) | 1,432,377 registered; 136,749 receive a gradient, about 13 times the reported count (`results/sanity/param_count.csv`). The unrestricted 104 x 104 residual matrices and the per-position 100 x 104 input weights make up most of it | Run |
| 7 | ICL head depth | One layer unless stated (Remark 6) | Config 7, the one in the README, uses two layers | Run |
| 8 | Exact Laplacian or adjacency as input | - | `forward(real_lap=..., real_adj=...)` changes nothing in the features; only `real_ev` does | Run |
| 9 | Order of points | Not mentioned | Swiss-roll points come sorted along the roll, and the model has per-position weights | Run |
| 10 | Training stability | Not mentioned | No gradient clipping and no check for overflow. On a T4, seed 0 turned into NaN at epoch 2051 of 3001 and never recovered (patch 0009) | Run |
| 11 | Orig+RBF-LR baseline on the cylinder | About 57-65 % (Fig. 4a) | On the released code's cylinders, the authors' own RBF classifier scores 74.9 / 88.9 / 92.5 % at 3 / 15 / 39 labels, and ours 61.2 / 86.4 / 93.5 %. The missing random scale and rotation (row 3) may explain the gap; not tested | Run |

Smaller points: `data/swiss_roll.py` returns labels from a freshly drawn roll (94.7 % agree with the
right ones). This does not reach `run_image.sh`, which recomputes labels from the graph's own points.
The validation accuracy printed every 100 epochs never selects a model: the "best model" return is
unreachable, so the last epoch is saved.

## Which threshold did the paper's Fig. 4a use?

Always predicting the larger class on the cylinder gives:

| Threshold | Class 1 share | Majority-class accuracy |
|---|---|---|
| 0.5 (what the released code does) | 6.4 % | 93.6 % |
| 1.0 (paper, App. E.1) | 19.6 % | 80.4 % |
| 1.5 (`run_image.sh`) | 38.2 % | 62.0 % |

In Fig. 4a the RBF-LR baseline sits around 57-65 % and E2E ends near 90 %. That fits only the 1.5 row:
under the other two, a constant guess would beat the paper's baselines. This is an inference from the
numbers, not something the authors state. The reproduction uses 1.5 (patch 0007).
