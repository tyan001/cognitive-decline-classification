# Cognitive Decline Classification

Multiclass classification of early cognitive decline using cognitive, functional, and
plasma biomarker measures. This is the modeling codebase behind:

> **Multiclass Classification of Early Cognitive Decline Using Cognitive, Functional, and
> Plasma Measures**
> Yan Liang et al.

Cognitive decline progresses along a continuum that the traditional CN / MCI / dementia
framework tends to flatten. The study stages 556 participant visits from the 1Florida ADRC
cohort across five clinically defined phenotypes instead — normal cognition (NC),
subjective cognitive decline (SCD), early and late mild cognitive impairment (EMCI, LMCI),
and dementia — using a Random Forest classifier trained on:

- **Global clinical staging:** `CDRSUM` (Clinical Dementia Rating Sum of Boxes)
- **Memory/cognitive tests:** `MMSE`, `HVLT-DR`, and the LASSI-L semantic-interference
  measures (`LASSI A CR2`, `LASSI B CR1`, `LASSI B CR2`)
- **Biological markers:** plasma **pTau217** and `APOE4` carrier status

Cognitive-stage labels (assigned by clinical consensus) are the classification target;
biological markers are used strictly as explanatory features, not diagnostic
determinants. Final feature sets were chosen by exhaustive search over combinations of
these variables, with SHAP used to explain the resulting model.

**Key finding:** `CDRSUM` alone cannot separate SCD from NC (SCD F1 = 0), since both
groups often share a CDR of 0. Adding HVLT-DR and LASSI A CR2 raised macro F1 from 0.70 to
0.79 and SCD F1 to 0.60; adding pTau217 pushed macro F1 to 0.81. Cognitive and plasma
biomarkers meaningfully sharpen staging at the earliest, most clinically ambiguous
transitions — exactly where global CDR staging is blind. 

This repository reproduces that pipeline (EDA → stats → feature search / classification)
against a **synthetic, SDV-generated surrogate** of the real cohort
(`generated_data/synthetic_data.csv`); the real participant-level extracts are protected
health data and are kept out of version control (see [Data](#data) below).

## Project structure

```
.
├── generated_data/
│   └── synthetic_data.csv       # SDV-synthesized surrogate cohort (no real PHI)
├── scripts/
│   ├── dataEDA_synthetic.ipynb  # Feature-by-feature EDA vs. cognitive status (FL_UDSD)
│   ├── stats.ipynb              # Descriptive stats by cognitive-status group
│   ├── experiment.ipynb         # Configurable classification experiment (NC → Dementia)
│   ├── report.py                # Generates an automated profiling report from the data
│   └── report.html              # Output of report.py (data_profiling report)
├── src/beam/                    # `beam` package
├── pyproject.toml               # Project metadata and dependencies (uv-managed)
└── .python-version              # Python 3.11
```

## Data

`FL_UDSD` is the ordinal cognitive-status target used throughout, mapped to:

| Code | Label      |
|------|------------|
| 1    | NC (normal cognition) |
| 3    | SCD        |
| 4    | EMCI       |
| 5    | LMCI       |
| 6    | Dementia   |

(Code `2`, "Impaired, not SCD/MCI," doesn't sit on the severity continuum and is excluded
from ordinal analyses.)

Key features include `PTAU217` (plasma p-tau217), `CDRSUM`/`CDRGLOB` (Clinical Dementia
Rating), `MMSE`, `HVLT_DR`, `LASSI_A_CR2`/`LASSI_B_CR1`/`LASSI_B_CR2`, `APOE4S`, `NACCAGE`,
`EDUC`, and `SEX`.

The real participant-level data (`data/`), the notebook that synthesizes it
(`synthesize_data.ipynb`), the source manuscript, and archived/draft work are excluded via
`.gitignore` and are not part of this repository.

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync              # install runtime dependencies
uv sync --group dev  # also install dev dependencies (jupyter, ruff)
```

## Usage

Launch Jupyter and run the notebooks in `scripts/`:

```bash
uv run jupyter lab
```

- **`dataEDA_synthetic.ipynb`** — univariate and bivariate analysis of each feature
  against cognitive status, with effect sizes and trend direction.
- **`stats.ipynb`** — descriptive statistics grouped by cognitive-status label.
- **`experiment.ipynb`** — trains a configurable classifier (Random Forest, Logistic
  Regression, Gradient Boosting, or SVM) on a chosen feature set to predict cognitive
  status, with classification report and confusion matrices.
- **`report.py`** — generates `report.html`, an automated exploratory profiling report
  over the synthetic cohort.
