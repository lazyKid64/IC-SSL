# Unlabeled, Not Unused: reproducing In-Context Semi-Supervised Learning

Reproduction of Fan et al., *In-Context Semi-Supervised Learning* (ICLR 2026,
[arXiv:2512.15934](https://arxiv.org/abs/2512.15934)), with six ablations that test the paper's explanations.

**Status (27 Dec 2026):** setup, pre-registration and sanity checks. No figure of the paper is reproduced yet.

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

## Run

```bash
python sanity/check_labels.py       --code external/ICL_Semi --out results/sanity
python sanity/check_eigenvectors.py --code external/ICL_Semi --out results/sanity
python sanity/count_params.py       --code external/ICL_Semi --out results/sanity
bash scripts/train_cylinder.sh 0    # full Fig. 4a run for one seed; meant for a GPU
```

On Kaggle, run `kaggle/train_cylinder.ipynb` instead: it does the setup, training and scoring for one seed.

`sanity/evaluate.py` scores a checkpoint on a fixed bank of 1,000 unseen contexts.

## Files

- `PREREGISTRATION.md`: hypotheses and falsifying outcomes for A1-A6
- `docs/paper_vs_code.md`: where the released code differs from the paper
- `kaggle/`: training notebook for a free Kaggle T4
- `results/sanity/`: numbers and figures from the sanity checks (`pilot_*` is the short 101 + 301 epoch cylinder run)
