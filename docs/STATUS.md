# Status

Last updated 2026-12-07. This file is the starting point for a new work session. It says what is done,
what is open and in which order. Check every claim against the files it points to before acting on it.

## Done

| What | Where | Date |
|---|---|---|
| 390 English items from MMLU-Redux 2.0 (4 biology subjects), filtered and put in a stratified order | `data/items_en.jsonl`, `data/prepare_report.md` | 2026-11-19 |
| Scoring pipeline: 4 option rotations, letter probabilities at the point where the model states its answer | `src/monbio/scoring.py`, `scripts/score.py` | 2026-11-19 |
| Metrics and pilot report with the pre-registered decision rules | `src/monbio/metrics.py`, `scripts/pilot_report.py` | 2026-11-19 |
| Raw machine translation (Google Translate via Sheets), frozen | `data/items_mn_mt.jsonl`, `data/mt/` | 2026-11-20 |
| First-pass drafts of all 1,950 segments, and final-check workbooks built from them | `data/drafts/drafts_2026-11-21.jsonl`, `data/translation/batch_01..08.xlsx` | 2026-11-21 |
| Kaggle notebook with a GPU smoke test and the full pilot | `notebooks/kaggle_pilot.ipynb` | 2026-11-19 |
| Possible-article flag ("A" read as the answer where it is the English article) and a 32-token answer budget | `src/monbio/scoring.py`, `docs/DECISIONS.md` (2026-12-03) | 2026-12-03 |

Run `python -m pytest -q` to check the code: 40 tests pass on CPU, 1 needs a CUDA GPU.

## First numbers (CPU check, not study models)

Raw machine-translated Mongolian, 50 pilot items, 4 rotations, 2026-12-03:

| Model | English | Mongolian MT, English instructions | Mongolian MT, Mongolian instructions |
|---|---|---|---|
| Qwen3-1.7B | 66% | 32% | 38% |
| Qwen3-0.6B | 48% | 26% | 24% |

These small models are below the 40% rule, as expected. They only show that the pipeline runs end to end
on real data. Details are in `docs/DECISIONS.md`.

## Open, in order

The first four block the English runs, which the plan put at 7 to 20 December.

1. **Native check of the Mongolian prompt.** `instr_mn` in `src/monbio/prompts.py` is still marked DRAFT
   (intro line, instruction line, answer cue "Хариулт:"). Fix the wording if needed and remove the DRAFT note.
2. **Predictions.** Fill P1 to P10 and the header in `PREDICTIONS.md`, then commit and push before any main
   run. The commit time is the evidence that the predictions came first.
3. **Compute.** Either Kaggle (phone-verified account, `HF_TOKEN` secret, Llama 3.1 license accepted on
   Hugging Face) or a local GPU. On a local GPU with 8 GB of memory, 4-bit 8-9B models should fit; the 12-14B
   candidates may not. Untested.
4. **Pilot.** 50 items, the 8 models in `configs/pilot_models.txt`, conditions `en` and `mn_mt`, both
   instruction variants. Then `python scripts/pilot_report.py --results results/pilot` applies the rules
   from `PREDICTIONS.md` and gives the final model list. Check the possible-article count in the report.
5. **Final check of the translation.** 0 items were marked checked in the repository's workbooks on
   2026-12-04. Work through `data/translation/batch_01.xlsx` to `batch_03.xlsx` (150 items), log minutes
   in each workbook's `log` sheet, then run `python scripts/import_translations.py`. Target: 150 verified
   items by 10 January 2027, which needs about 28 items a week from early December.
6. **English runs** on all 390 items with the kept models.
7. **v0.1** on Hugging Face with a dataset card (150+ verified items) before 15 January 2027.
8. **Later** (`PLAN.md`): 300 verified items by 24 January, Mongolian runs and one fp16 check, 100 English
   paraphrases, hand-check of items every model gets wrong, paired analysis and report, v1.0 by 14 February.

Optional extension, not started: estimate each model's accuracy without an answer key with one-coin
Dawid-Skene EM (written from scratch, checked against Crowd-Kit), then compare the estimates with the
verified answers. It needs the model runs from steps 4 and 6 first.

## Environment notes

- Tested with Python 3.13, torch 2.15.0, transformers 5.23.0 (`requirements.txt`).
- In the cloud sandbox where the code was written, Hugging Face downloads needed `HF_HUB_DISABLE_XET=1`.
  A normal home network probably does not.
- Gated models: Llama 3.1 needs a manual license approval; Apertus is approved automatically.
- Mistral tokenizers are loaded with `fix_mistral_regex=True` (see `docs/DECISIONS.md`).
