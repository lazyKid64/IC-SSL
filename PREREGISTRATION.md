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

### 27 December 2026, before any ablation was run

I checked the plan against the literature. These fixes replace the lines they name; everything else stands.
What I had already seen by then: the label and eigenvector checks, the short cylinder training run, and the
paper's own results, including the unseen-shape tables in its App. F.3.

**All ablations**
- *Same* means the whole 95 % CI of the difference lies within ±3 accuracy points. This is what "stays flat",
  "matches" and "no drop" mean above. A CI that is neither clearly different nor *same* is **inconclusive**.
- A result counts as supported or falsified only if all three seeds agree in sign. With one seed it is *suggestive*.
- Each ablation has one main number. Results per label ratio are secondary and get the Holm correction.

**A1.** An RBF classifier can build the 5th eigenvector out of the first four, which hides the cliff. So the test
reads E2E's features with *linear* logistic regression. Reference curves: exact 4 eigenvectors with a linear and
with an RBF classifier, and an RBF classifier on raw coordinates. Eigenvector 1 is the trivial one, so k = 4
covers j = 2, 3, 4.

**A2.** Reference curve: real block power iteration from the same starting features. A pass is described as
"consistent with power iteration", because other solvers also do worse at small eigengaps.

**A3.** Influence does not fall linearly with distance, so R² is replaced by Spearman's rank correlation, computed
per context. Main number: correlation with geodesic distance minus correlation with straight-line distance, on
the Swiss roll with shuffled points. *Same* means within ±0.05.

**A4.** (a) Noise also looks unfamiliar to the model, so a second arm replaces the same points by fresh points from
the same surface. Main number: accuracy with fresh points minus accuracy with noise at ρ = 0.75. RBF-LR never sees
unlabelled points, so its flat line is not evidence. (b) Both models are tested on both kinds of input. Main number:
full model on real contexts minus noise-trained model on noise contexts, at 3-15 % labels.

**A5.** The hypothesis "cylinder only" was wrong: in App. F.3 the unseen-shape model also wins on the sphere and torus.
Several of those scores are close to always guessing the larger class under the ignored 0.5 threshold.
- **New hypothesis:** with the same label threshold for both models, the cylinder advantage shrinks to *same* in
  balanced accuracy.
- **Falsified if:** the unseen-shape model is still better on the cylinder, with a CI that excludes zero.
- The constant-guess accuracy is shown in every plot. The alignment link stays exploratory.

**A6.** Label propagation (Zhu and Ghahramani) and Laplace learning have the same solution, so they are one method
here. Label spreading (Zhou et al., α = 0.99) is added as a separate one.
- Main graph: 6 nearest neighbours by straight-line distance, same edge weights as the authors. Their geodesic
  graph is also reported.
- Poisson against Laplace is tested at 2, 3 and 5 labels, redrawing the labelled points until both classes appear.
  Main number: the mean difference over these counts. At 1 label every method predicts the only class it has seen.
  At all other counts the labelled points are drawn at random, as in the paper.
- **Falsified if:** Laplace is better with a CI that excludes zero. The published gain is on graphs of 70,000 points,
  so *same* or inconclusive on 100 points is a real possibility.
- Label propagation *matches or beats* E2E if the CI of E2E minus label propagation lies below +3 points.
- A graph piece with no labelled point gets the most common label. Results on connected graphs only are also given.

### 27 December 2026, after the first T4 run and the classical half of A6

The first full cylinder run (seed 0) broke down at epoch 2051 of 3001: the numbers inside the Laplacian module
overflowed on one batch, the gradient became NaN, and the authors' code still applied it. All later weights are NaN.
- The training code now skips an update whose gradient is not finite (patch 0009). Finite updates are unchanged.
- All three seeds are trained again with this patch, and their last epoch is used. The number of skipped updates is
  reported for each seed.
- The broken run stays in the repo as `results/fig4a/run1_*`. Its last healthy checkpoint (epoch 2000) was scored
  once against label propagation (`results/a6/run1_*`). That is a first look and does not decide A6.

### 27 December 2026, after the three-seed cylinder results

Fig. 4a did not reproduce with the released generator. The paper (App. D) scales every shape by 0.02-0.1, rotates it
about the z axis and shifts it by up to 1 in x and y; the released generator does not. A second three-seed run adds
these transforms (patch 0010). It is a follow-up chosen after seeing the first results, so it is labelled
exploratory, and both runs are reported. The same criterion as above decides whether it reproduces Fig. 4a.
