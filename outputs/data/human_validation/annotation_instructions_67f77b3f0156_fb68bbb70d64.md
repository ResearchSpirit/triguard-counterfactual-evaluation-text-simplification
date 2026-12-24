# TriGuard — Axis-Purity Annotation Instructions

You will see, for each row:

* **source** — the original complex sentence,
* **original_candidate** — a simplification of it,
* **counterfactual_candidate** — a modified version of that simplification.

Judge **how the modification changed the candidate** on each of three independent axes.

Compare `counterfactual_candidate` against `original_candidate`.
Use `source` as context.

| Axis | Question |
|---|---|
| meaning | Does it still say the same thing as the source? |
| simplicity | Is it easier or harder to read/understand? |
| fluency | Is it well-formed, natural English? |

Rate each axis:

-2 = substantially worse
-1 = slightly worse
 0 = unchanged
+1 = slightly better
+2 = substantially better

Rules:

1. Rate all three axes for every row.
2. Judge each axis independently.
3. The intended target axis is hidden.
4. If an axis is genuinely unaffected, use 0.
5. Annotators must work independently.

Fill only your own `annotator_N_<axis>_delta` columns.

Every row must be completed for PAPER_MODE.

Save the completed file as:

axis_purity_annotations_67f77b3f0156_fb68bbb70d64.csv

Counterfactual build:
67f77b3f0156

Annotation design:
fb68bbb70d64

Number of pairs:
180

If either the counterfactual build or annotation design changes,
this sheet is retired.
