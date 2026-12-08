Status: placeholder. Nothing here has been run yet.

# Clinical text de-identification

A small model plus rules that find personal health information in clinical notes and replace it with consistent surrogates, run entirely inside the hospital's network.

The public description of this build is at https://www.coreferent.com/work/clinical-text-deidentification. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Rules (Presidio pattern recognisers) for fixed-shape identifiers: record numbers, insurance numbers, phone numbers, emails, postcodes, dates in every local format.
- Model: a GLiNER named-entity model with PII labels for names, places and organisations; obi/deid_roberta_i2b2 run as a comparison model. Both run on CPU.
- Thresholds are set for recall first: a missed identifier is a leak, an over-redacted word is a small loss.
- Replacement with surrogates, not black boxes: consistent mapping per patient (same real name, same surrogate) and one random date shift per patient so intervals are kept.
- Release gate: a person reviews a random sample of each batch against the originals; misses go to the test set and the rules.
- No network calls at run time; model files are installed once.

## Planned stages

- [ ] Synthetic note generator with planted identifiers and gold spans
- [ ] Presidio rule recognisers for local identifier formats
- [ ] GLiNER and deid_roberta recognisers wired into Presidio
- [ ] Surrogate replacement with per-patient mapping and date shift
- [ ] Span-level evaluation script per identifier type
- [ ] Sample-review export for the release gate
- [ ] Optional: tune GLiNER on a hand-marked set

## Datasets

| Name | Licence | Link |
|---|---|---|
| Synthetic clinical notes with planted identifiers, generated in this repo | MIT, as part of this repository | (generated) |

## Models

| Name | Licence | Link |
|---|---|---|
| urchade/gliner_multi_pii-v1 | Apache-2.0 | https://huggingface.co/urchade/gliner_multi_pii-v1 |
| obi/deid_roberta_i2b2 | MIT | https://huggingface.co/obi/deid_roberta_i2b2 |

## Libraries

| Name | Licence | Link |
|---|---|---|
| Microsoft Presidio | MIT | https://github.com/data-privacy-stack/presidio |
| GLiNER | Apache-2.0 | https://github.com/urchade/GLiNER |
| Transformers | Apache-2.0 | https://github.com/huggingface/transformers |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: entity-level recall per identifier type (names, dates, ids, contact details, places), on the held-out synthetic set; a span counts as caught if every character of it is replaced.
- Metric 2: over-redaction rate, the share of non-identifier tokens replaced.
- Baseline: Presidio with its default recognisers only. Comparisons: plus GLiNER, plus deid_roberta_i2b2, and rules plus both.
- Note: no real patient data is used. A hospital's own hand-marked sample is evaluated only on its own machines with its approval.
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/clinical_text_deidentification/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
