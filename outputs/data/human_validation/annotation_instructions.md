# TriGuard — Axis-Purity Annotation Instructions

You will see, for each row:

* **source** — the original complex sentence,
* **original_candidate** — a simplification of it,
* **counterfactual_candidate** — a modified version of that simplification.

Judge **how the modification changed the candidate** on each of three independent axes.
Compare `counterfactual_candidate` against `original_candidate` (the `source` is context).

| Axis | Question to ask yourself |
|---|---|
| **meaning** | Does it still say the same thing as the source? |
| **simplicity** | Is it easier or harder to read/understand? |
| **fluency** | Is it well-formed, natural English? |

Rate each axis on this scale:

```
-2  substantially worse
-1  slightly worse
 0  unchanged
+1  slightly better
+2  substantially better
```

## Rules

1. Rate all three axes for every row, even when only one seems affected.
2. Judge each axis **independently**. A sentence can become harder to read while its meaning
   is untouched, and it can become ungrammatical while remaining perfectly understandable.
3. You are **not** told which axis was targeted. Do not try to guess it.
4. If an axis is genuinely unaffected, `0` is the correct answer — it is expected to be common.
5. Do not confer with the other annotators.

Fill the `annotator_N_<axis>_delta` columns for your own annotator number, save the file as
`axis_purity_annotations_67f77b3f0156.csv` in the same folder, and re-run Section 10.

**Every row must be rated.** The paper-final run requires 100 % completion: a gate that decides
which perturbation families enter the training objective cannot rest on a partially filled
sheet, and the acceptable amount of missing data must not be decided after seeing which rows
came back. A development run will accept 80 % but stamps every downstream artifact PROVISIONAL.

The filename carries the counterfactual build hash `67f77b3f0156`. If the perturbation code
changes, a new sheet is issued and this one is retired — annotations are never carried across
builds, because they would then describe text the model no longer sees.
