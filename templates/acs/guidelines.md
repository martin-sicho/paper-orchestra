# ACS Journal Paper Writing Guidelines

Instructions for preparing a LaTeX manuscript for submission to an American Chemical
Society (ACS) journal.

## General Setup
* **Document Class:** `\documentclass[letterpaper]{article}`
* **Required Packages:**
    ```latex
    \usepackage[T1]{fontenc}
    \usepackage{geometry}   % margin = 1in
    \usepackage{achemso}    % citation style, classical BibTeX (loads natbib)
    \usepackage{graphicx}
    \usepackage{float}
    \usepackage{amsmath}
    \usepackage{booktabs}
    ```
* **Bibliography:** Classical BibTeX. Use `\bibliography{references}`; the `achemso`
  package sets the style, so **do not** add a `\bibliographystyle` line and **do not**
  use `biblatex`, `\addbibresource` or `biber`.
* **Section numbering:** ACS journals normally use unnumbered sections
  (`\setcounter{secnumdepth}{-1}`). Keep this.
* ACS does **not** typeset accepted manuscripts with LaTeX, so the template does not
  reproduce the appearance of a published paper. Content and structure matter, not
  pixel-level layout.

## Paper Length
* There is no universal ACS page limit; it depends on the journal. Target a main text of
  **8–12 pages** excluding references.
* References are unlimited and do not count toward the main text.
* Extended protocols, raw data tables and supplementary figures belong in the Supporting
  Information, not the main text.

## Title and Authors
* The title should be specific and informative, describing the system studied and the
  main finding. Avoid question marks, exclamation marks and non-standard abbreviations.
* Author names and affiliations are given with `authblk`. Mark the corresponding author
  and give their email in the `\date` field.
* ACS submission is **not** anonymous. However, for this draft use the placeholder
  author "Ambitious Research Scientist" and the placeholder affiliation already present
  in the template. **Do not invent names of real people or institutions.**

## Abstract
* One paragraph, roughly **150–250 words**, no citations, no undefined abbreviations.
* State the problem, the approach, the key quantitative results and the conclusion.
* Avoid vague claims such as "excellent results" — give numbers.

## Keywords
* Give 4–6 keywords immediately after the abstract.

## Structure
The expected structure for a research article is:

1. **Introduction** — the scientific problem, what is known, the gap, and the aim of this
   work. Ends with a short statement of what the paper reports.
2. **Related Work** — prior approaches and how this work differs. (In some ACS journals
   this is folded into the Introduction; keep it as its own section here.)
3. **Methods** — computational and experimental procedures, in enough detail to
   reproduce. As applicable, give materials and their sources, synthesis and
   characterization procedures, instruments and conditions, software and versions,
   model parameters, sample sizes or replicate counts, and statistical tests.
4. **Results and Discussion** — ACS convention is to combine these. Present each result
   and interpret it immediately. Use subsections per experiment type.
5. **Conclusion** — what was shown, the limitations, and the outlook.

## Scientific Writing Requirements
* **Quantitative claims only.** Every claim about a measured property, performance or
  improvement must cite a specific number from the experimental record. Never state a
  result that is not in the provided materials.
* **Report units and uncertainty.** Use SI units, or the units used in the experimental
  record, consistently throughout. Give the spread of repeated measurements
  (e.g. mean ± SD) and the number of independent replicates or runs.
* **Do not overstate.** Distinguish what was measured from what is hypothesised. Label
  mechanistic interpretations as hypotheses when they were not directly tested.
* **Negative results matter.** Inactive samples, failed conditions and methods that did
  not work must be reported, not omitted.
* **Caveats must survive.** Limitations recorded in the experimental record, such as
  failed or excluded runs, missing data, or measurements that cannot be directly
  compared, must be stated in the text, not quietly dropped.
* Use the past tense for what was done and observed; present tense for established facts.

## Chemical Notation
* The `mhchem` package is not available, so do not use `\ce{...}`. Write chemical
  formulas with ordinary subscripts (e.g. `H$_2$O`) and give compound names in words
  or by their numbered label (e.g. compound **1**).
* Write biopolymer sequences (peptides, nucleic acids) in standard one-letter code in a
  fixed-width or upright font, stating any terminal modifications.
* Define every abbreviation at first use, including common ones such as SD.

## Figures
* Place figures with the standard `figure` environment. Captions go **below** figures.
* Every figure must be referenced in the text as `Figure~\ref{fgr:example}`.
* Use the label prefix `fgr:` for figures, `tbl:` for tables, `sch:` for schemes and
  `eqn:` for equations.
* Figure captions must be self-contained: state what is plotted, the units, what the
  error bars show and the number of replicates where applicable.
* Include graphics with `\includegraphics`; PDF or PNG are preferred.

## Tables
* Table captions go **above** the table.
* Use `booktabs` rules (`\toprule`, `\midrule`, `\bottomrule`); do not use vertical rules.
* Table notes are added below with `\textsuperscript{\emph{a}}` markers.
* Reference tables in the text as `Table~\ref{tbl:example}`.

## Equations
* Use `equation` for display maths and label them for reference as `Eq.~\ref{eqn:example}`.

## References
* Cite with natbib commands: `\cite{key}` for a numeric citation.
* ACS style is numeric, in order of citation.
* Only cite references that exist in `references.bib`. **Never invent a citation.**
* Every substantive claim about prior work needs a citation.
