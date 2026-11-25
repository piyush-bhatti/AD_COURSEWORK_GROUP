# Advanced Derivatives Coursework 2026-27 (Group X)

EDHEC M.Sc. Financial Engineering, Dr. Jeroen Kerkhof. Deadline: Tuesday 1 December 2026.

## Contents

| Path | What it is |
|------|------------|
| `AD_COURSEWORK_GROUP_X.ipynb` | The single notebook with all code, results and explanations for Questions 1 to 4 |
| `figures/` | Every figure of the notebook as a PDF, written when the notebook runs |
| `tables/` | Every table of the notebook as a ready-to-`\input` LaTeX table |
| `AD_COURSEWORK_GROUP_X.tex` | Copy of the report template (still to be filled in) |

## Running the notebook

Requires Python with `numpy`, `scipy`, `pandas`, `matplotlib` and `financepy`.
Open the notebook from this folder and choose *Run All*. It takes well under a minute.
All random numbers come from one seed (`SEED = 2026`), so the numbers are reproduced exactly.

The import cell works with both old FinancePy releases (`bs_value`, `bs_delta`, `bs_gamma`)
and new ones (`european_value`, `delta`, `gamma`).

## Using the exports in the report

```latex
\includegraphics[width=0.8\linewidth]{q1d_error_vs_terminal_price.pdf}  % graphicspath is figures/
\input{tables/q1e_error_moments.tex}                                     % complete table float
```

## Before submitting

1. Replace `X` with the group number (file names, notebook title, report cover).
2. Fill in the names and student IDs in the notebook and on the report cover page.
3. Zip the PDF report and the notebook as `AD_COURSEWORK_GROUP_X.zip`.
