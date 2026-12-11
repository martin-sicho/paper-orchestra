# Problem Statement

Minimum inhibitory concentration (MIC) is the standard measure of how strongly a
compound inhibits the growth of a bacterium, and it is what medicinal chemists
actually want to know early in a project. Measuring it is slow: a single value
takes an overnight broth microdilution assay, and a careful determination needs
several independent replicates. Screening a virtual library of a few hundred
thousand candidates against *Staphylococcus aureus* is therefore out of reach
experimentally, and groups fall back on cheap proxies that correlate only loosely
with potency.

Computational predictors exist, but most of them answer a different question than
the one being asked. They classify compounds as active or inactive against a
fixed threshold, which throws away the ordering that matters when a chemist is
choosing which twenty molecules to make next. The ones that do predict a number
are built on fixed molecular descriptors, and a descriptor set chosen in advance
cannot represent structural features that the training set reveals but nobody
thought to encode.

A second, quieter problem is that MIC values are not clean regression targets.
They come from a doubling dilution series, so a reported value is really a
bracket: a compound recorded at 8 µg/mL inhibited growth at 8 and failed at 4.
Values at the ends of the tested range are worse than imprecise, they are
censored. A compound reported as ">64 µg/mL" was never shown to be inactive, only
never shown to be active at any tested concentration. Treating that number as if
it were a measurement teaches a model something false.

# Core Hypothesis

We hypothesise that a model that learns its own representation of a molecule
directly from its structure, and that is trained with a loss function which
treats a doubling dilution readout as the interval it really is, will rank
compounds by potency against *S. aureus* more accurately than a model built on
fixed descriptors and trained as if MIC were an exact number. We further
hypothesise that the two ingredients contribute separately, so that each one
helps on its own and both together help most.

# Proposed Methodology

We will represent each compound as a graph whose nodes are atoms and whose edges
are bonds, with each node and edge carrying a small set of chemical attributes.
A graph neural network will pass information between neighbouring atoms over
several rounds, so that after the last round every atom's representation
summarises its local chemical environment out to several bonds away. The atom
representations are then pooled into a single vector for the whole molecule, and
a small feed-forward network maps that vector to a predicted potency.

Potency will be predicted on a logarithmic scale, because MIC is measured by
doubling dilutions and a factor of two matters equally whether the compound is
weak or strong.

The key departure from standard practice is the training objective. Instead of
asking the model to reproduce the single reported number, we ask it to place its
prediction inside the concentration interval that the assay actually
distinguished: above the highest concentration at which the compound grew, and at
or below the lowest concentration at which it did not. A prediction anywhere
inside that bracket is treated as correct. For a compound recorded only as above
the top tested concentration, the bracket is left open at the upper end, so the
model is penalised for predicting potency but not for predicting any value beyond
the range that was tested.

We will evaluate the model on how well it ranks held-out compounds by potency,
and on how far its predictions land from the measured value in dilution steps,
because a chemist cares about the ordering and about being within a dilution or
two, not about the third decimal place. Because compounds that share a scaffold
are nearly duplicates of each other, held-out compounds will be separated from
the training set by scaffold rather than at random, so that the reported numbers
describe what happens on genuinely new chemistry.

We will isolate the contribution of each ingredient by training the same
architecture with an ordinary squared-error loss, and by training a descriptor
baseline with and without the interval loss.

# Expected Contribution

* A potency predictor for *S. aureus* that returns a number on the dilution scale
  rather than an activity class, and that is trained on a representation learned
  from structure instead of a fixed descriptor set.
* A training objective that treats a doubling dilution readout as the interval it
  is, including the censored observations at the ends of the tested range, which
  are usually discarded or silently mistreated.
* Evidence, through ablation, that the learned representation and the interval
  loss contribute independently, and an evaluation under scaffold-based splitting
  that reports performance on chemistry unlike anything in the training set.
