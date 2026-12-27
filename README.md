# Unlabeled, Not Unused: reproducing In-Context Semi-Supervised Learning

Reproduction of Fan et al., *In-Context Semi-Supervised Learning* (ICLR 2026,
[arXiv:2512.15934](https://arxiv.org/abs/2512.15934)), with six ablations that test the paper's explanations.

**Status (27 Dec 2026), cylinder only:**

- **Fig. 4a is not reproduced.** Over three seeds the full model reaches 79.5 % at 39 labels (seeds: 86.7, 82.2, 69.7);
  the paper shows about 90 %. RBF logistic regression on raw points reaches 93.5 %; the paper shows about 65 %.
- **A6:** label propagation matches or beats all three trained models at every label count.
- **A1:** the features hold two of the first eigenvectors, not four. The accuracy cliff is between j = 3 and j = 4,
  one pattern earlier than predicted. The features show the position around the cylinder but not the height.
- **A2:** no steady approach to the eigenvectors. Almost all of the progress comes in the first of 24 passes.
- **A4(a):** mixed. Blurring 75 % of the unlabelled points costs 1.9, 3.6 and 0.0 points. Label propagation loses only
  0.7, so the cylinder is a weak test of this question.

The pre-registration was locked in commit [`56fe671`](https://github.com/lazyKid64/IC-SSL/blob/56fe67167e2f8494f3960c7e735d730ea6fd1fcc/PREREGISTRATION.md),
before the first ablation was run.

## Set up

```bash
conda env create -f environment.yml && conda activate icssl
bash setup.sh            # clones the authors' code at 8a64708 and applies patches/
```

The authors' repository has no licence file, so their code is fetched and patched, not copied here.

| Patch | What it changes | Results change? |
|---|---|---|
| 0001 | `/work/...` paths become one `ICSSL_ROOT` folder | No |
| 0002 | Falls back to CPU without an NVIDIA GPU | No |
| 0003 | Runs without Slurm; epochs can be set from the environment | No |
| 0004 | Writes a CSV log and a checkpoint every 250 epochs | No |
| 0005 | Removes zero padding of the coordinates to 1,024 columns | No: outputs and gradients are identical |
| 0006 | Vectorises the k-NN graph loops | No: generated data are identical |
| 0007 | Uses the label threshold given on the command line | **Yes**, see `docs/paper_vs_code.md` |
| 0008 | Generates batches in a temporary folder; saves the last epoch of each stage | No: data are identical, only the order of random draws differs |
| 0009 | Skips an update when its gradient overflows; logs the gradient norm | Only after an overflow, which used to ruin the model for good |
| 0010 | Adds the random scale, rotation and shift of the paper's App. D, off by default (`RANDOM_TRANSFORMS=1`) | Only when switched on |

## Run

```bash
python sanity/check_labels.py       --code external/ICL_Semi --out results/sanity
python sanity/check_eigenvectors.py --code external/ICL_Semi --out results/sanity
python sanity/count_params.py       --code external/ICL_Semi --out results/sanity
bash scripts/train_cylinder.sh 0    # full Fig. 4a run for one seed; meant for a GPU

# A6: classical baselines (about a minute on a CPU)
python ablations/a6_classical_baselines.py --code external/ICL_Semi --bank results/banks/cylinder.pt --out results/a6
python ablations/plot_a6.py results/a6/cylinder_accuracy.csv

# After training: Fig. 4a, A6 against the Transformer, and A1
python reproduction/fig4a.py --code external/ICL_Semi --bank results/banks/cylinder.pt --out results/fig4a
python ablations/a6_against_transformer.py results/a6/cylinder_per_context.npz <out.csv> results/fig4a/seed*/e2e.npy
python ablations/a1_label_frequency.py --code external/ICL_Semi --bank results/banks/cylinder.pt --prefixes "<prefix>,..." --out results/a1
python ablations/a4a_corrupt_unlabelled.py  (same options, --out results/a4a)
python ablations/a2_layer_trace.py          (same options, --out results/a2)

python -m pytest tests
```

On Kaggle, run `kaggle/train_cylinder.ipynb` instead: it does the setup, training and scoring for three seeds.

`sanity/evaluate.py` scores a checkpoint on a fixed bank of 1,000 unseen contexts.

## Files

- `PREREGISTRATION.md`: hypotheses and falsifying outcomes for A1-A6
- `docs/paper_vs_code.md`: where the released code differs from the paper
- `ablations/`: one script per ablation, plus the shared statistics
- `reproduction/`: the paper's figures redrawn from our runs
- `kaggle/`: training notebook for a free Kaggle T4
- `results/a1/`: accuracy for every eigenvector pattern
- `results/a2/`, `results/a4a/`: angles per pass; accuracy with replaced points
- `results/a6/`: accuracy of the classical methods and the Poisson-Laplace comparison
- `results/fig4a/`: scores and logs of the full cylinder runs for three seeds (`run1_*` broke down at epoch 2051)
- `results/sanity/`: numbers and figures from the sanity checks (`pilot_*` is the short 101 + 301 epoch cylinder run)
