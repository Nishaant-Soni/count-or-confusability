# Count or Confusability? Why LLM Tool Selection Fails as Tool Sets Grow

Course research project for **CS6180 Generative AI, Fall 2026** (Northeastern University).

**Team:** Nishaant Sitendra Soni, Sahil Subodh Bane, Mohit Sharma

## Research question

When an LLM must choose one tool from a growing list, how much of the accuracy loss comes from the **number** of tools, and how much from the presence of **confusable near-neighbor** tools? Does retrieving a shortlist recover each kind of loss? How do these effects change with model size and with tool description quality?

The study crosses list size N ∈ {5, 20, 50, 100, 150} with the number of near-neighbor distractors c ∈ {0, 1, 4}, under five selection methods:

| Method | What happens |
| --- | --- |
| Random | 1/N, computed analytically (floor) |
| Retriever only | Top-1 retrieved tool, no LLM |
| Full list | All N tools in the prompt (main condition) |
| Retrieve then select | Dense retriever picks the top 5; the LLM chooses among them |
| Oracle shortlist | Correct tool plus the 4 top-retrieved incorrect tools |

### Hypotheses

- **H1:** At a fixed list size, adding four near-neighbor distractors reduces accuracy more than growing the list from 20 to 150 dissimilar tools.
- **H2:** Retrieval recovers most of the count-driven loss but little of the confusability loss; with near neighbors present, most residual errors are selection errors, not retrieval misses.
- **H3:** Smaller models lose accuracy faster as the list grows; the confusability penalty appears at every size.
- **H4:** Richer descriptions (a contrastive boundary or added example requests) reduce the confusability penalty; terse descriptions increase it.
- **H4b:** Targeted boundaries that name a tool's known look-alikes ("use X to …; for … use Y instead") reduce the near-neighbor penalty more than generic example requests of the same length. The boundaries name the same neighbors that make up the c = 4 lists, so this is targeted vs. generic by design; the c = 0 cells, where those look-alikes are absent, are the control.
- **H5:** At matched prompt length, accuracy with 20 tools stays well above accuracy with 150 tools, so the count effect is not just prompt length.

Ablations: retriever type and k, description quality (terse, original, contrastive, examples), filler seed, similarity definition (second embedding model), and a prompt-length control padded with Wikipedia text.

## Models

| Role | Model | OpenRouter ID | Date checked |
| --- | --- | --- | --- |
| Main model | Qwen3.8 Flash (listed snapshot `qwen3.8-flash-20260826`, provider Alibaba) | `qwen/qwen3.8-flash` | Nov 14, 2026 |
| Size ladder, small | Nemotron 3 Nano 30B-A3B (30B total, 3B active; provider Nebius, fp8) | `nvidia/nemotron-3-nano-30b-a3b` | Nov 20, 2026 |
| Size ladder, medium | Nemotron 3 Super 120B-A12B (120B total, 12B active; provider DeepInfra, bf16) | `nvidia/nemotron-3-super-120b-a12b` | Nov 20, 2026 |
| Size ladder, large | Nemotron 3 Ultra 550B-A55B (550B total, 55B active; listed snapshot `nemotron-3-ultra-550b-a55b-20260604`, provider Nvidia) | `nvidia/nemotron-3-ultra-550b-a55b:free` | Nov 20, 2026 |
| Description rewriter (not evaluated) | DeepSeek V4.1 Flash (listed snapshot `deepseek-v4.1-flash-20260910`, provider Alibaba). The dated ID was removed from OpenRouter; OpenRouter lists the undated alias's Alibaba endpoint as that same snapshot | `deepseek/deepseek-v4.1-flash` | Nov 23, 2026 |
| Embeddings and retrieval (local) | `BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`, BM25 | n/a | n/a |

All calls use temperature 0, reasoning off, and a pinned provider with no fallbacks; the provider returned by each response is still logged. Per-model settings live under `extra_body` in `configs/models.yaml`.

**Scoring.** A reply is scored from the `"tool"` field of its first JSON object. If a reply has no JSON at all but is exactly one listed tool's name (after normalizing case, whitespace, quotes, and backticks), it is scored as that tool; anything else is invalid. Each results row stores the raw reply (`text`) and its `reply_format` (`json`, `bare`, or `none`), so tables report lenient accuracy (bare replies included) and strict accuracy (JSON only). In `dev_check`, only Nemotron Nano gave bare replies, on long prompts.

**Pre-registered exclusion.** Queries whose gold tool is one of six general web-search tools (`configs/preregistered.yaml`) are run like every other query but left out of headline results, with a full-set table alongside. These tools all do the same job, so their gold labels are close to arbitrary: in the week-1 mini-audit they accounted for most of the valid alternatives (11 of 30 errors overall, 3 of 19 without them). The mini-audit labels were drafted with Claude Code and reviewed by Mohit. The list is defined by tool name and was agreed on Nov 24, before any test run; it covers 5 queries in test_200 and 10 in test_300. The same file pre-registers three confusability covariates, computed offline from the stored bge embeddings: `query_margin_4` (primary: how much closer a query is to its gold tool than to the nearest of its top-4 look-alikes), `query_margin_1`, and `gold_neighbor_sim`, each tested as an interaction with c in a separate refit (task 30), not in the primary H1 model.

| Model | Reasoning off | Provider pin | Verified |
| --- | --- | --- | --- |
| Qwen3.8 Flash | `reasoning: {effort: none}` (0 reasoning tokens; the default used 78) | `{order: [Alibaba], allow_fallbacks: false}` (only provider) | Nov 14, 2026 |
| Nemotron 3 Nano | `reasoning: {effort: none}` (0 reasoning tokens; the default used 89) | `{order: [Nebius], allow_fallbacks: false}` (only provider) | Nov 20, 2026 |
| Nemotron 3 Super | `reasoning: {effort: none}` (0 reasoning tokens; the default used 42) | `{order: [DeepInfra], allow_fallbacks: false}` | Nov 20, 2026 |
| Nemotron 3 Ultra (free) | `reasoning: {effort: none}` (0 reasoning tokens; the default, effort high, used 86) | `{order: [Nvidia], allow_fallbacks: false}` (only provider) | Nov 20, 2026 |
| DeepSeek V4.1 Flash (rewriter) | `reasoning: {effort: none}` (0 reasoning tokens; the default effort is high) | `{order: [Alibaba], allow_fallbacks: false}` | Nov 23, 2026 |

Ultra's free endpoint only works when the OpenRouter account allows free endpoints that may train on inputs (privacy settings), because Nvidia may train on free traffic. That covers prompts and responses sent to free models from any key on the account, so send only the public benchmark data (MetaTool tools and queries, Wikipedia padding) to free models.

The size ladder mixes quantizations (Nano fp8, Super bf16, Ultra not stated), because each model has a single usable provider; the report should state this.

## Repository layout

```
configs/      models.yaml (IDs, prices, rate limits, reasoning-off and provider settings),
              experiments.yaml (every condition, each with its spending cap),
              preregistered.yaml (pre-registered exclusion and confusability covariates)
data/raw/     MetaTool files, copied in locally (not committed)
data/processed/  outputs of scripts 01 to 03
src/          data, embed, lists, retrieve, methods, prompts, llm, results, stats
scripts/      01_prepare_data → 02_make_descriptions → 03_make_padding → 04_run → 05_analyze;
              merge_cache.py combines response caches (see "Sharing the response cache")
tests/        unit tests (python -m pytest)
audits/       CSV sheets for the human checks, plus filled-in versions
results/      results/*.jsonl.gz, summary CSVs, and figures (committed)
cache/        responses.sqlite and calls.jsonl, the log of paid calls (not committed;
              responses.sqlite is shared through the team OneDrive folder)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your OPENROUTER_API_KEY
```

Each person who makes paid calls has their own OpenRouter key, with its own credit limit on the team's funded account, so a bug in one person's run cannot use up the whole budget. Keep your key in `.env` only: never share it or commit it.

Get the MetaTool data:

```bash
git clone https://github.com/HowieHwong/MetaTool.git /tmp/MetaTool
git -C /tmp/MetaTool checkout 35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb
cp /tmp/MetaTool/dataset/plugin_des.json data/raw/
cp /tmp/MetaTool/dataset/data/all_clean_data.csv data/raw/
```

## How to reproduce

Run the tests, then the scripts in order:

```bash
python -m pytest
python scripts/01_prepare_data.py          # keeps committed outputs; warns if this machine would change them
python scripts/02_make_descriptions.py
python scripts/03_make_padding.py
python scripts/04_run.py --exp <name>      # prints an estimated cost; add --yes to run
python scripts/05_analyze.py
```

The tests also run automatically on every pull request and every push to `main` (GitHub Actions, `.github/workflows/tests.yml`: Python 3.12, the pinned requirements with the CPU build of `torch`). They need no API key and make no API calls: LLM tests use fake clients, and no embedding model is loaded. The only download is tiktoken's `cl100k_base` encoding file, fetched on first use. So a red check on a PR almost always means a real failure; if the log shows that download failing, rerun the job.

`data/processed/` is committed, and the experiments depend on it exactly (neighbor ranks and stored embeddings decide every candidate list and shortlist). `01_prepare_data.py` therefore never overwrites an existing output; pass `--force` only for a change the team has agreed on.

- **Figures and tables only:** a fresh clone can run `05_analyze.py` on the committed `results/*.jsonl.gz` files with no API calls.
- **Re-running experiments without paying:** copy `responses.sqlite` from the team OneDrive folder into `cache/` first. Never open it inside the synced folder, because sync tools can corrupt a SQLite file during writes. With the cache in place, `04_run.py --exp <any>` makes zero new API calls.
- **Which model version produced the results:** responses only echo the requested model ID and never report a dated version, so every run that makes real calls appends an entry to `results/<exp>.manifest.json`: for each model, the pinned provider and the snapshot OpenRouter lists for that provider's endpoint at the time of the run, with quantization, price, the date, the number of new calls, and the cost. This is OpenRouter's catalog label, the best record available, not a version confirmed by the responses themselves. For Nemotron Nano the listing carries no date at all, and for Super it carries `-20230311`, a date that predates the model, so for those two the provider and quantization are the only real deployment record; the report should not imply a dated snapshot for them. The entry is written at a run's first real call and updated when the run ends, with a status of `complete`, `stopped at budget cap`, `stopped at rate limit`, `interrupted` (Ctrl-C), or `crashed: <ExceptionName>`, so a run that is stopped or crashes (for example the multi-day Ultra run at the daily free cap) keeps its record. An entry still marked `running` means the process was hard-killed before it could update the entry, so its call count and cost are not final (the calls themselves are cached and the results file resumes normally); fully cached runs write nothing and make no network request. Earlier runs (pilot, `dev_check`) predate the manifest; their listed snapshots are in the tables above.
- **Stopping at the daily free-request cap:** `04_run.py` stops cleanly, merging what it has and recording `stopped at rate limit`, as soon as a 429 reports `free-models-per-day`, or after `--max-rate-limit-streak` items in a row (default 10) still fail with rate-limit errors after retries; `--max-rate-limit-streak 0` turns both stops off. Rerun the same command the next day: finished items are skipped, so the run picks up where it stopped.

Seeds: all randomness comes from a stable hash of each item's identity (query, c, N), so every candidate list and prompt can be rebuilt exactly.

## Sharing the response cache

Each person who makes paid calls keeps their own `cache/responses.sqlite`. Only Nishaant (person 2) uploads the shared copy to the team OneDrive folder. Nobody overwrites the shared copy directly, so no one's responses are lost.

1. When a run finishes, Sahil (person 1) and Mohit (person 3) upload a copy of their cache as `responses_P1.sqlite` or `responses_P3.sqlite`.
2. Nishaant copies that file out of OneDrive, checks the counts, then merges it into the shared copy:
   ```bash
   python scripts/merge_cache.py responses_P3.sqlite --dry-run
   python scripts/merge_cache.py responses_P3.sqlite
   ```
3. Nishaant uploads the merged `responses.sqlite`.
4. To pick up a new shared copy, download it and merge it into your own cache instead of replacing your file:
   ```bash
   python scripts/merge_cache.py ~/Downloads/responses.sqlite
   ```

The merge only adds keys the target cache is missing and never overwrites a row, so running it twice is harmless. If the same key holds a different answer text in the two caches, the script reports it as a conflict and keeps the existing row. Merge only when no run is writing to either cache, and never open a cache inside the synced folder (the script refuses any path inside OneDrive). All keys share the account's 1,000 free requests per day, which matters while Ultra runs.

## Data and licenses

- **MetaTool ToolE** ([HowieHwong/MetaTool](https://github.com/HowieHwong/MetaTool), MIT license, commit `35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb`, Mar 22, 2024): 199 tools (`plugin_des.json`) and 20,614 single-tool queries (`all_clean_data.csv`). Query texts that appear with conflicting labels (11) and exact duplicates are dropped, leaving 20,539. The tool descriptions come from the OpenAI plugin store, and the queries were generated with ChatGPT and GPT-4. Huang et al., *MetaTool Benchmark for Large Language Models*, ICLR 2024.
- **Wikipedia** padding text for the prompt-length control comes from `wikimedia/wikipedia` (config `20231101.en`) on Hugging Face, licensed CC BY-SA 3.0 and GFDL. Padded prompts published in this repository carry the same share-alike license.

`03_make_padding.py` streams the split with a seeded shuffle (seed 0, buffer 10,000) and keeps one 60 to 150-word paragraph per article, 2,000 in all (from 3,805 articles read), with each article's title and URL in `data/processed/padding.jsonl`. Each padded prompt skips the 10% of paragraphs most similar to its query (bge; `PAD_SHARE` in `src/padding.py`), frozen on Nov 25 after a dev-set preview of 5 queries (`audits/padding_preview.txt`).

## Ownership

Confirmed Nov 20.

| Person | Name | Owns |
| --- | --- | --- |
| 1 | Sahil Subodh Bane | Tool pool, embeddings, candidate lists, description rewrites and their audit, padding, description and length ablations, error-analysis tables, API-key setup and the cache-merge script |
| 2 | Nishaant Sitendra Soni | Model wrapper, cache (and the shared copy), retrieval, all selection methods, main Qwen runs, retriever / filler-seed / similarity-definition ablations, README |
| 3 | Mohit Sharma | Size-ladder runs, analysis script, statistics and regression, audits, figures |

Phase leaders (from the team charter): Sahil Subodh Bane (Phase 1, research and discovery), Nishaant Sitendra Soni (Phase 2, development and design), Mohit Sharma (Phase 3, presentation and delivery).

## Milestones

| Milestone | Date |
| --- | --- |
| M1 proposal + team charter | Fri Nov 13 (submitted) |
| M2 video + poster | Fri Dec 4 |
| M3 report + code | Mon Dec 14 |

## Status

- [x] `01_prepare_data.py`: tools, dev and test query splits, neighbor files (outputs committed in `data/processed/`)
- [x] `src/lists.py`, `src/prompts.py`, `src/llm.py`, `src/results.py` (tests: `python -m pytest`)
- [x] `04_run.py` for the `full_list` method; the pilot is in `results/pilot.jsonl.gz`
- [x] `src/retrieve.py`: dense (bge, stored embeddings) and BM25 retrieval over a candidate list
- [x] All five selection methods in `04_run.py` (`src/methods.py`); smoke test in `results/methods_smoke.jsonl.gz`
- [x] Reuse rule (`reuse` field), description variants (`descs`), and the main Qwen, `repeat_check`, `abl_retriever`, and `abl_seed` entries in `experiments.yaml`
- [x] `dev_check` on all four models (`results/dev_check.jsonl.gz`); bare-name scoring fallback
- [x] `scripts/merge_cache.py`: merges response caches without overwriting rows (tests: `tests/test_merge_cache.py`)
- [x] `02_make_descriptions.py` (description variants) and `03_make_padding.py` (padding pool and padded prompts)
- [x] Padded items in `04_run.py` and `src/methods.py` (`abl_length`), and the `abl_desc` entry (task 20)
- [x] `abl_simdef` support: `simdef: minilm` builds the near neighbors, the top-20 filler exclusion, and `max_filler_sim` from MiniLM (`neighbors_alt.json`, `tool_sims_alt.npy`), while retrieval stays bge (tests: `tests/test_simdef.py`)
- [ ] `05_analyze.py`: `--checks`, `--main`, `--h2` (exploratory), and `--errors` are done; the pre-registered task-30 analyses are still to come
