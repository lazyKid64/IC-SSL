# Pre-registration

Written before any ablation has been run. Hypotheses and falsifying outcomes are taken from the
proposal. Lines marked **Rule** turn them into a pass/fail test; they were added here, not in the
proposal. The commit that is tagged `prereg-v1` is the binding version. Later changes go under
*Amendments* at the bottom, with a date and a reason.

**State of the work at this point:** environment set up, label and eigenvector checks done, one short
cylinder training run started as a pipeline check. No ablation and no baseline comparison has been run.

## Reproduction criterion

A figure counts as **reproduced** if, at every label ratio (3-39 % in steps of 3),

1. the methods come out in the same order as in the paper, and
2. each mean is within ±3 accuracy points of the paper, or inside its ±1 s.d. band.

Every run is reported, including failed or diverged ones, with its config and commit.

## Common protocol

- Test bank: 1,000 fixed contexts per setting, never used in training, shared by all models.
- Differences are paired by context: bootstrap 95 % CI (10,000 resamples), Holm correction across label ratios.
- A1, A2, A3, A4(a) and A6 use all three seed checkpoints of the main reproduction. A4(b) and A5 use one seed, a second if time allows.
- "Supported" and "falsified" need a CI that excludes zero in the stated direction. Anything else is reported as **inconclusive**.
- Labels use the thresholds in the authors' `run_image.sh` (cylinder 1.5), because the released code otherwise ignores them (see `docs/paper_vs_code.md`).

## Hypotheses

### A1. Label-frequency cliff (claim C1)
Relabel each test context by the sign of the j-th exact Laplacian eigenvector, j = 2..15.
- **Hypothesis:** accuracy is high for j ≤ 4 and drops sharply after it, because the model keeps k = 4 eigenvectors.
- **Falsified if:** there is no drop between j = 4 and j = 5. A softer drop than Eig+LR (k = 4) means the features hold more than the bottom-4 eigenmap.
- **Rule:** at 39 % labels, compare acc(j=4) − acc(j=5) for E2E with zero, and with the same drop for Eig+LR (k = 4).

### A2. Layer-by-layer power-iteration trace (claim C1)
Principal angle between the features after each PE pass and the exact bottom-4 eigenvectors, against real block power iteration.
- **Hypothesis:** the angle shrinks steadily with depth, and more slowly when the eigengap λ5 − λ4 is small.
- **Falsified if:** alignment appears only at the last pass, or does not depend on the eigengap.
- **Rule:** *steady* = the median angle falls over at least three quarters of the passes and the last pass gives less than half of the total fall. *Depends on the eigengap* = Spearman correlation between eigengap and final angle is negative.

### A3. Label-flip influence map (claim C2)
Flip one labelled point and measure the change in every unlabelled prediction.
- **Hypothesis:** influence follows geodesic distance rather than straight-line distance, most clearly on the Swiss roll.
- **Falsified if:** straight-line distance explains the influence as well as geodesic distance.
- **Rule:** compare R² of influence against each distance, per context, on the Swiss roll.

### A4. Are the unlabelled points used? (claim C3)
(a) Replace a fraction ρ ∈ {0, 0.25, 0.5, 0.75} of the unlabelled points by uniform noise at test time. (b) Train with uninformative unlabelled points, test on real contexts.
- **Hypothesis:** (a) E2E loses accuracy as ρ grows while RBF-LR stays flat. (b) The model falls to RBF-LR level, most clearly at low label ratios.
- **Falsified if:** E2E stays flat in (a), or the model from (b) matches the full model.
- **Rule:** (a) E2E accuracy at ρ = 0 minus ρ = 0.75, scored only on points that were not replaced. (b) Full E2E minus model (b) at 3-15 % labels.

### A5. Leave-one-shape-out transfer matrix (claim C4)
Train on four shapes, test on the fifth, for every held-out shape.
- **Hypothesis:** out-of-distribution beats in-distribution on the cylinder only and reverses on the cone and Swiss roll. Better eigenmap alignment (from A2) on the held-out shape means better transfer.
- **Falsified if:** transfer does not track alignment.
- **Rule:** sign of OOD − ID per shape. With five shapes, the alignment-transfer link is reported as a plot and a rank correlation, and described as suggestive at most.

### A6. Classical baselines on the same graph (claim C5)
Label propagation, Laplace learning and Poisson learning with 1, 2, 3, 5, 10 labels and the paper's ratios.
- **Hypothesis:** at 1-3 labels Poisson learning beats Laplace learning. **No prediction** for E2E against label propagation.
- **Falsified if:** Laplace learning matches or beats Poisson learning at 1-3 labels.
- **Rule:** if label propagation matches or beats E2E at every label ratio, the conclusion is that the Transformer adds no accuracy over the algorithm it imitates.

## Known before running, from reading and checking the code

These change *how* the ablations are done, not what they predict.

- **A2:** the PE "layers" are slices of one parameter tensor, not modules, so forward hooks cannot be attached. The fallback in the proposal applies: copy the layer loop into the evaluation script. The 6 layers are applied in 24 passes (each twice in a row, the whole stack twice).
- **A3, A5:** Swiss-roll points are generated in order along the roll, and the model has learned per-position weights. Position in the list therefore gives away position on the roll. Every Swiss-roll result is reported with the generated order **and** with the points shuffled.
- **A2, A5:** about a quarter of the Swiss-roll graphs are disconnected. Their bottom eigenvectors mark which piece a point is in, so results are also given for connected graphs only.
- `forward(real_adj=..., real_lap=...)` has no effect on the features in the released model. Only `real_ev` does.

- **A3, A6 and all Eig baselines:** the code builds the "exact" graph from the true geodesic distances, not from the coordinates the model sees. On the cylinder only 69 % of its edges match a Euclidean k-NN graph. The Eig and classical baselines are therefore run on both graphs, and the Euclidean one is the fair comparison with E2E.

## Amendments

None.
