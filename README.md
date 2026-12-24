# TriGuard

Code and results for the paper **"TriGuard: Human-Gated Counterfactual Supervision for Multi-Axis
Evaluation of Text Simplification"** (ICIMPACT 2027).

TriGuard is a reference-free evaluator that gives a simplified sentence three scores: meaning
preservation, simplicity and fluency. Besides fitting human ratings, it is trained with two
constraints:

- a **directional loss**: when a counterfactual damages one axis, that axis must score lower;
- a **cross-axis invariance loss**: the other two axes should stay stable, applied only to
  perturbation families that three human annotators confirmed as selective (the "purity gate").

## Main results

On four perturbation families held out from training:

- The directional loss raises macro direction accuracy from 0.380 (human-only model) to 0.651.
- The gated invariance loss lowers cross-axis leakage by 41% without a significant change in direction
  accuracy (0.668). The damaged axis also moves 59% less, so leakage relative to the response does not
  improve.
- Whether agreement with human ratings is preserved is inconclusive: 60 source sentences are too few
  for the margin fixed in advance.

## Repository layout

| Path | Contents |
|---|---|
| `final_notebook.ipynb` | End-to-end pipeline: data, counterfactuals, purity gate, training, evaluation, statistics, tables and figures. Written for Google Colab with Google Drive as storage. |
| `analysis/paper_numbers.py` | Recomputes the statistics of the paper from the stored predictions and annotations. |
| `analysis/make_figures.py` | Draws both figures of the paper with matplotlib. |
| `outputs/paper/` | Output of these two scripts. |
| `outputs/configs/` | Experiment, seed and environment configuration, including the hashed minimum effect sizes that were fixed in advance. |
| `outputs/data/` | Raw and processed corpora, source-grouped splits, counterfactual sets and the human axis-purity annotations (`human_validation/`). |
| `outputs/predictions/` | Item-level predictions of the four variants (V0 single head, V1 multi-head, V2 + directional, V3 TriGuard) for three seeds. |
| `outputs/baselines/` | Baseline registry and baseline predictions. |
| `outputs/metrics/`, `outputs/statistics/` | Direction accuracy, leakage, error analysis and the 69 paired significance tests. |
| `outputs/tables/`, `outputs/figures/` | Tables and exploratory figures as produced by the notebook. |
| `outputs/models/` | Model cards and tokenizer. Checkpoints are not included. |
| `outputs/final_report/` | Artifact manifest, reproducibility audit and research summary. |
| `REFERENCES.md` | The 28 references of the paper with links to their official records. |
| `outputs/requirements.txt` | Python packages used for the reported runs. |

## Reproducing the numbers and figures of the paper

No GPU is needed. This takes less than a minute on a laptop.

```bash
pip install numpy pandas matplotlib
python analysis/paper_numbers.py
python analysis/make_figures.py
```

The first script repeats the bootstrap tests with the same random seed and compares 314 values with the
ones stored by the notebook. It stops with an error if one of them differs. Zero-shot correlations are
read from the stored table, because the item-level predictions on Simplicity-DA are not included.
Tested with Python 3.12 on Windows.

## Repeating the training

1. Open `final_notebook.ipynb` in Google Colab with a GPU runtime (the reported runs used one
   Tesla T4, 1.16 GPU-hours in total).
2. Keep `SMOKE_TEST = False` and `PAPER_MODE = True` in the configuration section.
3. Run all cells. Results are written to `TriGuard/` in Google Drive with the same structure as
   `outputs/`.

Retrained weights can differ slightly between GPUs, so small differences are expected.

The reported results use training signature `0df97dd90d865a37`. Prediction files with the
signature `0cf25db7f5930026` belong to an earlier run and are not used in the paper.

## Data

SimpDA-2022 and SimpEval-past (Maddela et al., 2023), Simplicity-DA (Alva-Manchego et al., 2021)
and ASSET (Alva-Manchego et al., 2020) are public corpora. Copies and derived files are included here for
non-commercial research; their original licenses apply (Simplicity-DA: CC BY-NC-SA 4.0, ASSET: CC BY-NC 4.0).
