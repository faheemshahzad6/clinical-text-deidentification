# Clinical text de-identification

Built and measured by [Coreferent](https://www.coreferent.com): how many planted identifiers rules, Presidio and a small fine-tuned model find in synthetic clinical notes. Write-up: [coreferent.com/work/clinical-text-deidentification](https://www.coreferent.com/work/clinical-text-deidentification). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository finds personal health information in clinical notes, such as names, dates, record numbers, phone numbers and addresses, and replaces it with realistic stand-ins, on one machine with no network calls. It is measured on synthetic notes only; no real patient data is used. On 1,000 held-out synthetic notes holding 18,413 planted identifiers, written in sentences and with names and places that training never saw, fixed-shape rules plus a small fine-tuned model (ModernBERT-base) caught 99.98% of the identifiers and missed 3, while replacing 0.57% of ordinary words by mistake. Presidio in its default setup, the baseline, caught 72.11% and missed 5,135. The ready-made GLiNER PII model with the same rules caught 87.20%. The fine-tuned model learned from the same generator that wrote the test notes, so these figures show how much training on marked notes of the same kind helps, not what any of these systems would score on a hospital's real notes.

The public description of this build is at https://www.coreferent.com/work/clinical-text-deidentification.

## Results

<!-- results:start -->
Held-out test set: 1,000 synthetic notes holding 18,413 planted identifiers, written from sentence templates and names, places and streets that never appear in training. An identifier counts as caught only when every letter and digit of it is replaced.

| System | Identifiers caught (95% interval) | Identifiers missed | Notes with at least one miss | Ordinary words replaced by mistake |
|---|---|---|---|---|
| Presidio, default setup (baseline) | 72.11% (71.46% to 72.76%) | 5,135 | 997 of 1,000 | 5.01% |
| Our rules: patterns plus name and place lists from the training notes | 60.59% (59.88% to 61.29%) | 7,257 | 1,000 of 1,000 | 0.03% |
| GLiNER PII model alone, no training | 85.79% (85.28% to 86.28%) | 2,617 | 868 of 1,000 | 5.59% |
| Fixed-shape rules plus GLiNER PII | 87.20% (86.71% to 87.67%) | 2,357 | 841 of 1,000 | 5.59% |
| Fine-tuned small model alone | 99.62% (99.52% to 99.70%) | 70 | 68 of 1,000 | 0.57% |
| Fixed-shape rules plus fine-tuned small model | 99.98% (99.95% to 99.99%) | 3 | 3 of 1,000 | 0.57% |
| Fixed-shape rules plus fine-tuned model plus GLiNER | 100.00% (99.98% to 100.00%) | 0 | 0 of 1,000 | 6.12% |

Thresholds were chosen on the 500 development notes, never on the test set: fine-tuned model 0.9, GLiNER 0.1 (highest F2 (recall weighted four times precision) on dev, of fixed-shape rules plus that model).

Share of identifiers caught, by kind:

| Kind | Test count | Presidio, default setup (baseline) | Our rules: patterns plus name and place lists from the training notes | Fixed-shape rules plus GLiNER PII | Fixed-shape rules plus fine-tuned small model |
|---|---|---|---|---|---|
| Person names | 7,893 | 80.07% | 43.00% | 72.85% | 99.96% |
| Dates | 2,817 | 93.79% | 100.00% | 100.00% | 100.00% |
| Ages | 847 | 84.53% | 100.00% | 100.00% | 100.00% |
| Record and insurance numbers | 1,008 | 68.65% | 100.00% | 100.00% | 100.00% |
| Phone numbers | 1,903 | 78.40% | 100.00% | 100.00% | 100.00% |
| Email addresses | 334 | 2.69% | 100.00% | 100.00% | 100.00% |
| Street addresses | 903 | 9.52% | 21.93% | 87.60% | 100.00% |
| Towns and cities | 1,904 | 61.82% | 0.37% | 96.22% | 100.00% |
| Postcodes | 355 | 18.59% | 65.07% | 92.68% | 100.00% |
| Hospitals and clinics | 449 | 17.37% | 92.87% | 99.11% | 100.00% |

Replacement check (fixed-shape rules plus fine-tuned model): of 17,658 planted identifiers of 3 characters or more, 10 could still be found as a whole word in the replaced notes. Of 5,640 dates replaced, 7 were in a format the date shifter does not read and became a plain [DATE] marker instead of a shifted date.

Time on the test notes, on a laptop shared with other jobs: fine-tuned model 196.4 seconds (laptop GPU), GLiNER 215.9 seconds (CPU), Presidio 21.7 seconds (CPU). Training took 35.6 minutes on 3,000 notes.
<!-- results:end -->

## Run it yourself

You need macOS on Apple silicon or Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Models download from Hugging Face on first use, without a token. Times below were measured on an Apple M3 Max laptop that was running other jobs at the same time.

```
uv sync
uv run python scripts/make_data.py        # synthetic notes, about 10 seconds
uv run python scripts/run_rules.py        # pattern and list rules, about 30 seconds
uv run python scripts/run_pretrained.py   # Presidio and GLiNER, untrained, about 5 minutes on CPU
uv run python scripts/train.py            # fine-tune the small model, about 35 minutes on a shared laptop GPU
uv run python scripts/evaluate.py         # thresholds on dev, then one scoring pass on test, about 2 minutes
uv run python scripts/make_tables.py      # rewrite the tables above from results/
uv run pytest
```

`uv run python scripts/make_data.py --scale 0.05` followed by the other stages, with `uv run python scripts/train.py --limit 64 --epochs 1`, gives a smoke run of the whole pipeline in a few minutes.

## How it works

The notes are synthetic. A seeded generator writes discharge letters, referral letters, nursing notes and similar texts from 136 sentence templates (25 note headers, 75 sentences that carry identifiers and 36 clinical sentences that carry none), and fills them with names, towns, streets, record numbers, insurance numbers, phone numbers, email addresses, postcodes, ages and dates in many formats. Because the generator plants each identifier itself, it knows the exact characters of every one, which gives a complete answer key. No real patient data is used at any step.

The test set is kept hard on purpose. Templates are split between training, development and test, and so are the pools of names, towns and streets, so every test note is written in sentences the model never saw and names people and places that never appeared in training. A model that only memorised the training names would fail here. The clinical sentences without identifiers include eponyms such as Parkinson's disease and Glasgow Coma Scale, which look like names and must be left alone.

An identifier counts as caught only when every letter and digit of it is replaced. A name with half its letters left in place still identifies the person, so partial hits count as misses. Spaces and punctuation inside an identifier, such as the comma in "Berg, Anna", leak nothing and are not required. (An earlier version of the scorer also required them; the change was made after it counted names with only their comma left as misses.) The second score is the share of ordinary words, words that are not part of any identifier, that were replaced by mistake.

Four ways of finding identifiers are compared on the same notes:

- Presidio in its default setup, a widely used open-source tool for finding personal data, with its built-in patterns and a general English language model. This is the baseline: what a team gets on day one without any work on its own notes.
- Our own rules: regular expressions for identifiers with a fixed shape (dates, phone numbers, email addresses, record and insurance numbers, ages, postcodes) plus lists of names and places taken from the training notes only.
- GLiNER PII, a small ready-made model that finds personal data by label, used without any training.
- A small model fine-tuned on the 3,000 training notes. It starts from ModernBERT-base, a general English model of about 150 million parameters, and learns to mark each word piece as one of ten kinds of identifier or as ordinary text.

The fixed-shape rules are also combined with each model. Rules are exact for identifiers with a known shape, and a model handles names and places in running text, where lists fail as soon as a name is new.

Each model gives a score per word or phrase. The threshold above which it counts as an identifier was chosen on the 500 development notes by the F2 score, which weighs catching identifiers four times as much as avoiding false alarms, because a missed name is a leak and a wrongly replaced word is a small loss. No setting was chosen on the test notes.

Found identifiers are replaced with realistic stand-ins rather than black boxes. Within one patient the same original text always gets the same stand-in, and every date of that patient moves by the same number of days, so the time between visits is kept. Here each note is treated as one patient. `results/review_sample.json` holds 10 random test notes before and after replacement, the kind of sample a person would check before a batch is released.

## What this does not show

- The notes are synthetic, written from templates. Real clinical notes are longer, messier, full of abbreviations and typing errors, and contain identifiers in shapes this generator does not produce. Scores on real notes will be lower, and the only way to know how much lower is to hand-mark a sample of a hospital's own notes and score on that, inside the hospital.
- The fine-tuned model learned from the same generator that wrote the test notes. Different templates and different names make the test fair to a degree, but the model still benefits from knowing the generator's style in a way that Presidio and GLiNER do not. The comparison says how well each approach learns this kind of text, not how each would do on a hospital's notes out of the box.
- Only the sentences and the pools of names, towns and streets differ between training and test. The shapes of dates, record numbers, insurance numbers, phone numbers and postcodes come from the same generator in every split, and the fixed-shape rules were written for those shapes. That is why the rules catch all of them here. On real notes the rules have to be written for the hospital's own formats, and some shapes will be missed until a reviewer finds them.
- GLiNER's threshold landed on 0.1, the lowest value tried on the development notes, so it might catch a little more at a lower threshold, at the cost of more wrongly replaced words.
- The synthetic email addresses end in the reserved `.example` domain. Presidio checks that an email address ends in a real top-level domain, so it skips almost all of them here; on real email addresses it would catch far more. Email addresses are 334 of the 18,413 test identifiers, so this lowers Presidio's overall score by under 2 percentage points.
- One seed, one split, one fine-tuned model, English only.
- The design's comparison model obi/deid_roberta_i2b2 was not run. Its card gives the MIT licence, but it was trained on the i2b2 2014 clinical notes, which are released only under a data use agreement, so we left it out of a build meant for commercial reuse.
- The release gate is shown as a sample export only. No person reviewed a batch, and the loop that turns a reviewer's findings into new test cases and rules was not built.
- Replacement keeps consistency within one note here, because each synthetic note is its own patient. Linking notes of the same patient across a hospital export needs the patient key from that export.
- Nothing here says whether processed notes count as anonymous under any law. That depends on the purpose, the jurisdiction and who receives the data, and is a question for a data protection officer and counsel.

## Built on

- [Microsoft Presidio](https://github.com/data-privacy-stack/presidio), MIT: the baseline recogniser setup.
- [spaCy](https://github.com/explosion/spaCy) and [en_core_web_lg 3.8.0](https://github.com/explosion/spacy-models), MIT: the language model behind Presidio's default setup.
- [GLiNER](https://github.com/urchade/GLiNER), Apache-2.0, and [urchade/gliner_multi_pii-v1](https://huggingface.co/urchade/gliner_multi_pii-v1), Apache-2.0: the ready-made PII model.
- [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), Apache-2.0: the starting point of the fine-tuned model.
- [Transformers](https://github.com/huggingface/transformers), Apache-2.0, and [PyTorch](https://github.com/pytorch/pytorch), BSD-3-Clause: training and running the model.
- [Faker](https://github.com/joke2k/faker), MIT: names, towns and streets for the synthetic notes.

Licences were read on each repository, model card or release page on 9 December 2026. See `NOTICE.md`.

## Licence

MIT. See `LICENSE`. Models and libraries keep their own licences, listed in `NOTICE.md`.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
