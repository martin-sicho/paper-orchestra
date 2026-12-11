# 1. Experimental Setup

## 1.1 Dataset assembly

* Source records: 41,207 compound–MIC measurements against *Staphylococcus
  aureus*, harvested from three public bioactivity repositories and two
  institutional screening archives.
* Records removed because the strain was not recorded, or was recorded only as
  "S. aureus clinical isolate" with no identifier: 6,942.
* Records removed because the assay was not broth microdilution (agar dilution,
  disc diffusion, time-kill): 4,118.
* Records removed because the compound structure could not be resolved to a
  single standardised structure: 1,744.
* Records surviving curation: 28,403.
* After averaging replicate measurements of the same compound against the same
  strain: 21,903 unique compounds. This is the working dataset, referred to
  below as the curated set.
* Molecular weight range of the curated set: 148 to 1,204 Da; median 387 Da.
* Heavy-atom count: median 27, interquartile range 21 to 34.
* Number of distinct Bemis–Murcko scaffolds: 6,841.
* The 20 most common scaffolds account for 4,129 compounds (18.9 % of the set).
  The single most common scaffold accounts for 612 compounds.

## 1.2 Strain composition

| Strain | Description | Compounds | Share of set |
| --- | --- | ---: | ---: |
| ATCC 29213 | methicillin-susceptible reference | 12,655 | 57.8 % |
| ATCC 43300 | methicillin-resistant reference | 5,471 | 25.0 % |
| USA300 | community-acquired MRSA lineage | 3,777 | 17.2 % |

Compounds measured against more than one strain: 2,088. For these the per-strain
values were retained separately, and the strain was not used as a model input.

## 1.3 MIC value distribution

All values are on the doubling dilution ladder and are reported here in µg/mL.

* Tested concentration range across the curated set: 0.03 to 128 µg/mL. Not every
  source tested the full range; see the caveats in section 6.
* Compounds with an exact (uncensored) reported value: 17,404 (79.5 %).
* Right-censored compounds, reported as greater than the highest tested
  concentration: 4,187 (19.1 %).
* Left-censored compounds, reported as at or below the lowest tested
  concentration: 312 (1.4 %).
* Median MIC among uncensored compounds: 16 µg/mL.
Distribution of the 17,404 uncensored compounds across the dilution ladder:

| MIC band (µg/mL) | Compounds | Share of uncensored |
| --- | ---: | ---: |
| 0.03–0.25 | 418 | 2.4 % |
| 0.5–2 | 2,733 | 15.7 % |
| 4–16 | 7,912 | 45.5 % |
| 32–64 | 4,996 | 28.7 % |
| 128 | 1,345 | 7.7 % |

## 1.4 Splitting

* Split by Bemis–Murcko scaffold, with no scaffold appearing on more than one
  side:

  | Split | Compounds | Scaffolds |
  | --- | ---: | ---: |
  | Training | 17,522 | 5,473 |
  | Validation | 2,190 | 684 |
  | Test | 2,191 | 684 |

* Maximum Tanimoto similarity (Morgan radius 2, 2,048 bits) between any test
  compound and its nearest training compound: median 0.31, 95th percentile 0.48.
* A random split of the same data was also prepared, for the leakage comparison
  in section 4.4 only. Under the random split the same similarity statistic has
  median 0.64 and 95th percentile 0.89.

## 1.5 Model and training configuration

* Architecture: message-passing graph neural network, $T = 4$ layers, hidden
  dimension $d = 256$, attention pooling, two-layer prediction head of width 256.
* Atom feature dimension 133; bond feature dimension 14.
* Total parameters: 2.41 M.
* Optimiser AdamW, learning rate 3e-4 with cosine decay, batch size 128, weight
  decay $\lambda$ = 1e-5, dropout 0.1.
* Maximum 200 epochs, early stopping on validation Spearman correlation with
  patience 20 epochs. Median stopping epoch across runs: 137.
* Hardware: one NVIDIA A100 40 GB. Mean training time per run: 2.3 h. Inference
  throughput: 1,840 compounds/s.
* Every configuration was trained with 5 random seeds. All results below are
  mean ± SD over those 5 seeds unless stated otherwise.

## 1.6 Metrics

* Spearman rank correlation between predicted and measured potency on the test
  set, computed over uncensored test compounds.
* Mean absolute error in $\log_2$ units, i.e. in dilution steps.
* Within-one-dilution accuracy: the fraction of uncensored test compounds whose
  prediction falls within one dilution step of the measured value.
* Censored test compounds are excluded from all three metrics, since no point
  value exists to compare against. They are retained in training. Uncensored test
  compounds number 1,744 of the 2,191 in the test set.

## 1.7 Baselines

* **Descriptor + gradient boosting (squared error).** 208 RDKit physicochemical
  descriptors concatenated with a 2,048-bit Morgan fingerprint (radius 2),
  gradient-boosted trees, 800 estimators, maximum depth 7, learning rate 0.05.
  Censored compounds dropped from training, which is the conventional treatment.
* **Descriptor + gradient boosting (interval loss).** The same descriptors and
  the same model class, trained with the interval-censored objective, so that
  censored compounds are retained.
* **Graph network (squared error).** The architecture of section 1.5 trained on
  the reported point value with ordinary squared error, censored compounds
  dropped.
* **Graph network (interval loss).** The proposed model.
* **Published-style binary classifier.** A gradient-boosted classifier on the
  same descriptors, trained against the common 32 µg/mL activity threshold, with
  its predicted probability used to rank compounds. Included to quantify what the
  thresholded formulation costs in ranking quality.

# 2. Main Results

On the scaffold-split test set, mean ± SD over 5 seeds. MAE is in dilution
steps; within-1 is the fraction of predictions within one dilution step.

| Model | Representation | Loss | Spearman | MAE | Within-1 |
| --- | --- | --- | ---: | ---: | ---: |
| **Proposed** | graph | interval | **0.781 ± 0.009** | **0.94 ± 0.03** | **70.2 ± 0.8 %** |
| Graph + squared error | graph | squared | 0.742 ± 0.011 | 1.08 ± 0.04 | 64.8 ± 1.1 % |
| Descriptors + interval | descriptors | interval | 0.703 ± 0.007 | 1.21 ± 0.03 | 60.1 ± 0.9 % |
| Descriptors + squared error | descriptors | squared | 0.671 ± 0.008 | 1.33 ± 0.03 | 56.4 ± 1.0 % |
| Binary classifier | descriptors | cross-entropy | 0.524 ± 0.014 | n/a | n/a |

MAE and within-1 are undefined for the binary classifier: it does not predict a
value on the dilution ladder, and its ranking comes from the predicted
probability of being active.

Paired comparisons across the 5 shared seeds, Wilcoxon signed-rank:

* Proposed model versus graph network with squared error: p = 0.031 on Spearman.
* Proposed model versus descriptors with interval loss: p = 0.008 on Spearman.
* Descriptors with interval loss versus descriptors with squared error:
  p = 0.016 on Spearman.

# 3. Ablations

## 3.1 Separating the two contributions

Reading the four regression models in section 2 as a 2 × 2 design over
representation (descriptors or graph) and loss (squared error or interval):

* Changing the loss while holding descriptors fixed: Spearman 0.671 → 0.703,
  a gain of 0.032.
* Changing the loss while holding the graph representation fixed: 0.742 → 0.781,
  a gain of 0.039.
* Changing the representation while holding squared error fixed: 0.671 → 0.742,
  a gain of 0.071.
* Changing the representation while holding the interval loss fixed: 0.703 →
  0.781, a gain of 0.078.
* The two gains are close to additive: the sum of the single-factor gains from
  the descriptor/squared-error corner is 0.103, against an observed combined gain
  of 0.110.

## 3.2 Treatment of censored compounds

All with the graph architecture, scaffold split, 5 seeds:

* Censored compounds dropped entirely from training (17,404 training labels
  available, of which 13,933 fall in the training split): Spearman 0.742 ± 0.011.
* Censored compounds imputed at the censoring concentration and trained with
  squared error: Spearman 0.729 ± 0.013. This is worse than dropping them.
* Censored compounds imputed at twice the censoring concentration, squared
  error: Spearman 0.735 ± 0.010.
* Censored compounds retained under the interval loss (proposed): Spearman
  0.781 ± 0.009.

## 3.3 Depth of message passing

Graph network with interval loss, varying the number of layers $T$:

| Layers $T$ | Spearman |
| ---: | ---: |
| 2 | 0.724 ± 0.012 |
| 3 | 0.759 ± 0.010 |
| 4 | 0.781 ± 0.009 |
| 5 | 0.778 ± 0.011 |
| 6 | 0.769 ± 0.014 |

Performance peaks at four layers and falls away beyond five.

## 3.4 Pooling

Graph network with interval loss, $T = 4$:

* Mean pooling: Spearman 0.761 ± 0.010.
* Sum pooling: Spearman 0.752 ± 0.013.
* Attention pooling (proposed): Spearman 0.781 ± 0.009.

## 3.5 Hidden dimension

| Hidden dimension $d$ | Parameters | Spearman |
| ---: | ---: | ---: |
| 64 | 0.21 M | 0.743 ± 0.012 |
| 128 | 0.72 M | 0.768 ± 0.010 |
| 256 | 2.41 M | 0.781 ± 0.009 |
| 512 | 8.95 M | 0.780 ± 0.013 |

Nothing is gained beyond $d = 256$ at nearly four times the parameter count.

# 4. Further Analyses

## 4.1 Performance by potency range

Proposed model, 1,744 uncensored test compounds, grouped by measured MIC:

| MIC band (µg/mL) | Compounds | MAE | Within-1 |
| --- | ---: | ---: | ---: |
| 0.03–0.25 | 31 | 1.42 | 48.4 % |
| 0.5–2 | 214 | 1.11 | 61.2 % |
| 4–16 | 637 | 0.82 | 76.1 % |
| 32–64 | 729 | 0.89 | 72.4 % |
| 128 | 133 | 1.26 | 54.1 % |

Accuracy is best in the middle of the ladder, where most of the training data
sits, and worst at both ends.

## 4.2 Performance by similarity to the training set

Proposed model, uncensored test compounds, grouped by maximum Tanimoto
similarity to any training compound:

| Max Tanimoto to training set | Compounds | Spearman | MAE |
| --- | ---: | ---: | ---: |
| below 0.20 | 402 | 0.688 | 1.19 |
| 0.20–0.35 | 791 | 0.764 | 0.97 |
| 0.35–0.50 | 437 | 0.801 | 0.86 |
| above 0.50 | 114 | 0.847 | 0.71 |

Performance degrades monotonically as test compounds get less like anything in
the training set.

## 4.3 Performance by strain

Proposed model, uncensored test compounds:

* ATCC 29213: 1,009 compounds; Spearman 0.792; MAE 0.91.
* ATCC 43300: 437 compounds; Spearman 0.768; MAE 0.98.
* USA300: 298 compounds; Spearman 0.741; MAE 1.04.

## 4.4 Random split versus scaffold split

The proposed model evaluated on a random split of the same data, 5 seeds:

| Split | Spearman | MAE | Within-1 |
| --- | ---: | ---: | ---: |
| Random | 0.883 ± 0.006 | 0.61 ± 0.02 | 83.7 ± 0.6 % |
| Scaffold | 0.781 ± 0.009 | 0.94 ± 0.03 | 70.2 ± 0.8 % |

The gap of 0.102 in Spearman is the amount by which a random split overstates
performance on this dataset.

## 4.5 Small prospective check

18 compounds were selected from an in-house collection, chosen because their
scaffolds were absent from the whole curated set, and their MICs against ATCC
29213 were measured in triplicate after the model had been frozen. Predictions
were made before the measurements and were not revised.

| Compound | Predicted MIC (µg/mL) | Measured MIC (µg/mL) | Error (dilution steps) |
| --- | ---: | ---: | ---: |
| PC-01 | 2 | 2 | 0 |
| PC-02 | 8 | 2 | +2 |
| PC-03 | 4 | 4 | 0 |
| PC-04 | 8 | 4 | +1 |
| PC-05 | 8 | 4 | +1 |
| PC-06 | 4 | 8 | -1 |
| PC-07 | 4 | 8 | -1 |
| PC-08 | 16 | 16 | 0 |
| PC-09 | 128 | 32 | +2 |
| PC-10 | 128 | 32 | +2 |
| PC-11 | 32 | 64 | -1 |
| PC-12 | 64 | 64 | 0 |
| PC-13 | 128 | 64 | +1 |
| PC-14 | 32 | 128 | -2 |
| PC-15 | 32 | 128 | -2 |
| PC-16 | 128 | >128 | censored |
| PC-17 | 64 | >128 | censored |
| PC-18 | 128 | >128 | censored |

* Measured values spanned 2 to >128 µg/mL. Three of the 18 were right-censored at
  >128 µg/mL and are excluded from the error statistics below.
* On the 15 uncensored compounds: Spearman 0.74; MAE 1.07 dilution steps;
  within-one 66.7 % (10 of 15).
* All three censored compounds were predicted at or above 64 µg/mL, so none was
  wrongly called potent.
* This check is far too small to support a claim of prospective validity. It is
  reported as a sanity check only.

# 5. Negative and Null Results

* Adding 3D conformer-derived features (one ETKDG conformer per compound,
  distance-binned edges) changed Spearman from 0.781 ± 0.009 to 0.779 ± 0.012:
  no benefit, at roughly 4× the featurisation cost.
* Pretraining the encoder on 1.2 M unlabelled compounds with a masked-atom
  objective, then fine-tuning, gave Spearman 0.786 ± 0.015. The gain of 0.005 is
  smaller than the seed-to-seed spread and we do not claim it.
* Adding the strain identity as a model input gave Spearman 0.783 ± 0.011, within
  noise of the strain-agnostic model. It was dropped to keep the model applicable
  to strains absent from training.
* Replacing the quadratic hinge in the interval loss with a linear hinge gave
  Spearman 0.771 ± 0.010, slightly worse, and training was less stable: 2 of 5
  seeds needed a reduced learning rate to converge.
* Multi-task training with a *Escherichia coli* MIC dataset (9,117 compounds)
  degraded *S. aureus* performance to Spearman 0.758 ± 0.012.

# 6. Caveats and Limitations

These must be stated in the manuscript, not omitted.

* **Pooled sources.** The curated set combines five sources that did not use an
  identical protocol. Inoculum density, medium and reading convention vary
  between them. Replicate measurements of the same compound from different
  sources disagreed by one dilution step or more in 23.6 % of the 2,881 cases
  where such a comparison was possible.
* **Non-comparable concentration ranges.** Not every source tested the full
  0.03–128 µg/mL ladder. 7,208 compounds were tested only up to 64 µg/mL, so a
  compound censored at >64 in one source and measured at 128 in another is
  recorded differently for reasons that have nothing to do with the compound.
  This is the single largest source of label noise in the dataset.
* **Censoring is not missing at random.** Right-censored compounds are
  disproportionately large and lipophilic, so the censored portion of the data is
  not a random sample of chemical space, and the interval loss does not correct
  for that.
* **Scaffold imbalance.** 18.9 % of the curated set sits on 20 scaffolds. The
  scaffold split prevents leakage but cannot prevent the training set from being
  dominated by a few chemotypes.
* **Strain coverage.** All three strains are laboratory or reference lineages.
  Nothing here speaks to performance on contemporary clinical isolates.
* **Excluded records.** 1,744 compounds were dropped at the structure resolution
  step. Their exclusion was not random: they were enriched in organometallics and
  in mixtures, so the model's applicability domain excludes both.
* **The prospective check is not a validation.** 18 compounds from one collection,
  measured in one laboratory, is an anecdote with error bars. It should be
  described as such.
* **No mechanistic claim is supported.** The attention weights were inspected
  informally and were not evaluated against any ground truth, so nothing in this
  work establishes which substructures drive potency.

# 7. Figure Suggestions

No figures are supplied with these materials. The following would be drawn from
the numbers above.

* A grouped comparison of the five models in section 2 across the three metrics.
* The 2 × 2 representation-by-loss decomposition from section 3.1.
* Performance against message-passing depth from section 3.3, showing the peak at
  four layers.
* Performance against similarity to the training set from section 4.2.
* The random-split versus scaffold-split comparison from section 4.4.
* A schematic of the message-passing architecture and the interval loss, showing
  how a prediction inside the resolved interval incurs no penalty.
