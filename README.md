# Count or Confusability? Why LLM Tool Selection Fails as Tool Sets Grow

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

## Results

All numbers are on the 195-query headline set (`test_200` without the five web-search-gold queries), full-list method unless stated, with 95% intervals clustered by query. Every table and figure rebuilds from the committed results with `05_analyze.py`.

![Accuracy against list size, one panel per model](results/summary/main_figure.png)

**H1: list size costs more than look-alikes (not supported).** Growing a list from 20 to 150 tools costs far more accuracy than adding four look-alikes, the opposite of H1 for all three Nemotron models; for Qwen the difference is inconclusive (`h1_contrast.csv`).

| Model | Count, N 20 → 150 (pp) | Look-alikes, c 0 → 4 (pp) | Difference [95% CI] |
| --- | --- | --- | --- |
| Nemotron 3 Nano | −30.2 | −6.7 | −23.5 [−30.0, −17.1] |
| Nemotron 3 Super | −23.1 | −5.6 | −17.5 [−23.9, −11.0] |
| Nemotron 3 Ultra | −15.2 | −5.6 | −9.5 [−15.3, −3.7] |
| Qwen3.8 Flash | −9.5 | −5.7 | −3.8 [−8.4, +0.9] |

![The two H1 effects and their difference, per model](results/summary/h1_forest.png)

The look-alikes were chosen by embedding similarity, and many turned out to be weak: the penalty is about 9 points larger for queries whose look-alikes are genuinely close (`covariate_gaps.csv`). The H1 gap is large for Nano and Super; with stronger look-alikes it could narrow for Ultra and Qwen.

- **H2, retrieval (partly supported):** a five-tool shortlist recovers part of the count loss for Nano (51%) and Super (37%), hardly any for Ultra, and makes Qwen worse; it recovers none of the look-alike loss. Most of its errors are retrieval misses: dense recall@5 falls from 0.93 at N = 20 to 0.83 at N = 150 (`h2_recovery.csv`, `h2_recall.csv`, `h2_split_by_c.csv`).
- **H3, model size (supported):** the loss per doubling of the list at c = 0 shrinks from 9.1 points (Nano) to 7.2 (Super) and 4.8 (Ultra), while the look-alike penalty stays at about 6 points at every size (`h3_models.csv`, `h3_pairs.csv`).
- **H4 and H4b, descriptions (not supported):** no rewritten description variant changes the look-alike penalty, and targeted boundaries do no better than example requests (difference-in-differences +0.8 points, interval includes zero; `h4_penalty.csv`, `h4b_did_variant_strata.csv`).
- **H5, prompt length (supported):** padding a 20-tool prompt to the length of the 150-tool prompt leaves accuracy level with the unpadded 20-tool prompt, 6 to 10 points above N = 150; length accounts for an estimated 8% of the count effect (`h5_paired.csv`, `h5_length_share.csv`).
- **Ambiguity audit:** two raters labelled 150 of the c = 4 mistakes by hand and agreed only slightly (84/150, Cohen's kappa 0.16 [0.01, 0.30]). With the disagreements settled by a written rule (`audits/ambiguity_settle_rule.md`), 34% are valid alternatives (27% and 55% for the two raters; 19% to 63% between "both say yes" and "either says yes"), and 15 of the 21 web-search picks. Counting valid picks as correct shrinks the look-alike penalty to about zero, and the count effect still dominates for Nano and Super. The audit sampled only c = 4 errors, so it cannot settle Ultra and Qwen: if every web-search pick also counts as valid, their difference no longer excludes zero (`audit_agreement.csv`, `audit_valid_rates.csv`, `audit_rescored_h1.csv`).

The full analysis, error analysis, and limitations are in the [project report](project_report.pdf).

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

**Pre-registered exclusion.** Queries whose gold tool is one of six general web-search tools (`configs/preregistered.yaml`) are run like every other query but left out of headline results, with a full-set table alongside. These tools all do the same job, so their gold labels are close to arbitrary: in an early mini-audit of dev-set errors they accounted for most of the valid alternatives (11 of 30 errors overall, 3 of 19 without them). The mini-audit labels were reviewed by Mohit Sharma. The list is defined by tool name and was fixed on Nov 24, before any test run; it covers 5 of the 200 test queries (`test_200`), leaving 195 in the headline results. The same file pre-registers three confusability covariates, computed offline from the stored bge embeddings: `query_margin_4` (primary: how much closer a query is to its gold tool than to the nearest of its top-4 look-alikes), `query_margin_1`, and `gold_neighbor_sim`, each tested as an interaction with c in a separate refit, not in the primary H1 model.

| Model | Reasoning off | Provider pin | Verified |
| --- | --- | --- | --- |
| Qwen3.8 Flash | `reasoning: {effort: none}` (0 reasoning tokens; the default used 78) | `{order: [Alibaba], allow_fallbacks: false}` (only provider) | Nov 14, 2026 |
| Nemotron 3 Nano | `reasoning: {effort: none}` (0 reasoning tokens; the default used 89) | `{order: [Nebius], allow_fallbacks: false}` (only provider) | Nov 20, 2026 |
| Nemotron 3 Super | `reasoning: {effort: none}` (0 reasoning tokens; the default used 42) | `{order: [DeepInfra], allow_fallbacks: false}` | Nov 20, 2026 |
| Nemotron 3 Ultra (free) | `reasoning: {effort: none}` (0 reasoning tokens; the default, effort high, used 86) | `{order: [Nvidia], allow_fallbacks: false}` (only provider) | Nov 20, 2026 |
| DeepSeek V4.1 Flash (rewriter) | `reasoning: {effort: none}` (0 reasoning tokens; the default effort is high) | `{order: [Alibaba], allow_fallbacks: false}` | Nov 23, 2026 |

Ultra's free endpoint only works when the OpenRouter account allows free endpoints that may train on inputs (privacy settings), because Nvidia may train on free traffic. Send only public data to free models; this project sends only MetaTool tools and queries and Wikipedia padding. Free endpoints are capped at 1,000 requests per day per account.

The size ladder mixes quantizations (Nano fp8, Super bf16, Ultra not stated), because each model has a single usable provider.

## Repository layout

```
configs/      models.yaml (IDs, prices, rate limits, reasoning-off and provider settings),
              experiments.yaml (every condition, each with its spending cap),
              preregistered.yaml (pre-registered exclusion and confusability covariates)
data/raw/     MetaTool files, copied in locally (not committed)
data/processed/  outputs of scripts 01 to 03
src/          data, embed, lists, retrieve, methods, prompts, llm, results, stats
scripts/      01_prepare_data → 02_make_descriptions → 03_make_padding → 04_run → 05_analyze;
              merge_cache.py combines two response caches without overwriting rows
tests/        unit tests (python -m pytest)
audits/       CSV sheets for the human checks, plus filled-in versions
              (ambiguity audit: the blind sheet, its key, both raters' labels, the
              settling rule, the settled disagreements, and the final labels)
results/      results/*.jsonl.gz, summary CSVs, and figures (committed)
cache/        responses.sqlite and calls.jsonl, the log of paid calls (not committed;
              responses.sqlite is published with the v1.0 release, see Setup)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your OPENROUTER_API_KEY
```

Keep your key in `.env` only; it is gitignored. Setting a credit limit on the key caps what a buggy run can spend.

Get the MetaTool data:

```bash
git clone https://github.com/HowieHwong/MetaTool.git /tmp/MetaTool
git -C /tmp/MetaTool checkout 35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb
cp /tmp/MetaTool/dataset/plugin_des.json data/raw/
cp /tmp/MetaTool/dataset/data/all_clean_data.csv data/raw/
```

Get the response cache (optional: only needed to rerun experiments without API calls):

```bash
gh release download v1.0 -p responses.sqlite -D cache
shasum -a 256 cache/responses.sqlite   # should be 8a3ed32fe7f71fdfeb5bbea1916e0b4f5a5d14ccbc3e5c144b722fdeef75d9dd
```

Without `gh`, download https://github.com/Nishaant-Soni/count-or-confusability/releases/download/v1.0/responses.sqlite into `cache/`.

## How to reproduce

Run the tests, then the scripts in order:

```bash
python -m pytest
python scripts/01_prepare_data.py          # keeps committed outputs; warns if this machine would change them
python scripts/02_make_descriptions.py    # prints the cost; outputs are committed (--yes --force rebuilds them from the cache; 
                                          # without your own key, prefix it with OPENROUTER_API_KEY=unused)
python scripts/03_make_padding.py         # keeps committed outputs; --force streams Wikipedia again
python scripts/04_run.py --exp <name>      # prints the estimated cost; add --yes to run (uses your key in .env)

# or, without your own key, using the v1.0 cache from Setup:
OPENROUTER_API_KEY=unused python scripts/04_run.py --exp <name> --yes

python scripts/05_analyze.py --main      # main figure, H1 regression and contrast (headline set)
python scripts/05_analyze.py --h2        # exploratory H2 tables and figure
python scripts/05_analyze.py --errors    # error-analysis tables
python scripts/05_analyze.py --part-a    # covariate refits, H2 to H5, robustness, paired tests
python scripts/05_analyze.py --audit     # ambiguity audit: agreement, valid-alternative rates, rescored H1
```

`--part-a` runs `--covariates`, `--h2-prereg`, `--h3`, `--h4`, `--h5`, `--robustness`, and `--paired` in turn; each can also be run on its own. `05_analyze.py --checks` reruns the early go/no-go checks, and `--exp <name ...>` limits any of these to the named experiments. Outputs go to `results/summary/`, and each table also has a full-set copy (`*_full.csv`). The leakage check in `--part-a` (`--h4`) also needs MetaTool's `all_clean_data.csv` in `data/raw/` and the bge model cached locally; without them, `h4_leakage.csv` is written with an empty column and no longer matches the committed file. The committed ambiguity-audit sheet and its key rebuild with `python scripts/05_analyze.py --make-audit ambiguity --force`.

The tests also run automatically on every pull request and every push to `main` (GitHub Actions, `.github/workflows/tests.yml`: Python 3.12, the pinned requirements with the CPU build of `torch`). They need no API key and make no API calls: LLM tests use fake clients, and no embedding model is loaded. The only download is tiktoken's `cl100k_base` encoding file, fetched on first use. So a red check on a PR almost always means a real failure; if the log shows that download failing, rerun the job.

`data/processed/` is committed, and the experiments depend on it exactly (neighbor ranks and stored embeddings decide every candidate list and shortlist). `01_prepare_data.py` therefore never overwrites an existing output; pass `--force` only when you deliberately want to change the inputs every experiment depends on.

- **Figures and tables:** a fresh clone can run `05_analyze.py` on the committed `results/*.jsonl.gz` files with no API calls. Each results row stores the full model reply, so every table and figure rebuilds from these files alone.
- **Re-running experiments without API calls:** with the response cache from Setup in `cache/`, `python scripts/04_run.py --exp <name> --yes` rebuilds any results file byte for byte and makes no new calls. The client still expects `OPENROUTER_API_KEY` to be set, but when every request is cached any placeholder works, since no call is made: `OPENROUTER_API_KEY=unused python scripts/04_run.py --exp <name> --yes` (the same applies to `02_make_descriptions.py --yes --force`).
- **How the cache works:** `04_run.py` caches every response in `cache/responses.sqlite`, keyed on the full request, so rerunning an experiment makes no new calls for requests already in the cache. `scripts/merge_cache.py <other.sqlite>` adds another cache's rows to yours without overwriting any (`--dry-run` previews the counts). Keep SQLite caches out of cloud-synced folders, because sync tools can corrupt them during writes.
- **Which model version produced the results:** responses only echo the requested model ID and never report a dated version, so every run that makes real calls appends an entry to `results/<exp>.manifest.json`: for each model, the pinned provider and the snapshot OpenRouter lists for that provider's endpoint at the time of the run, with quantization, price, the date, the number of new calls, and the cost. This is OpenRouter's catalog label, the best record available, not a version confirmed by the responses themselves. For Nemotron Nano the listing carries no date at all, and for Super it carries `-20230311`, a date that predates the model, so for those two the provider and quantization are the only real deployment record; no dated snapshot should be assumed for them. The entry is written at a run's first real call and updated when the run ends, with a status of `complete`, `stopped at budget cap`, `stopped at rate limit`, `interrupted` (Ctrl-C), or `crashed: <ExceptionName>`, so a run that is stopped or crashes (for example a multi-day run at the daily free cap) keeps its record. An entry still marked `running` means the process was hard-killed before it could update the entry, so its call count and cost are not final (the calls themselves are cached and the results file resumes normally); fully cached runs write nothing and make no network request. Earlier runs (pilot, `dev_check`) predate the manifest; their listed snapshots are in the tables above.
- **Stopping at the daily free-request cap:** `04_run.py` stops cleanly, merging what it has and recording `stopped at rate limit`, as soon as a 429 reports `free-models-per-day`, or after `--max-rate-limit-streak` items in a row (default 10) still fail with rate-limit errors after retries; `--max-rate-limit-streak 0` turns both stops off. Rerun the same command the next day: finished items are skipped, so the run picks up where it stopped.

Seeds: all randomness comes from a stable hash of each item's identity (query, c, N), so every candidate list and prompt can be rebuilt exactly.

## Data and licenses

The code in this repository is released under the MIT License (`LICENSE`). The data it builds on keeps its own licenses:

- **MetaTool ToolE** ([HowieHwong/MetaTool](https://github.com/HowieHwong/MetaTool), MIT license, commit `35e81bb7576826e980c80fed8f8c0a2b4a1e6fbb`, Mar 22, 2024): 199 tools (`plugin_des.json`) and 20,614 single-tool queries (`all_clean_data.csv`). Query texts that appear with conflicting labels (11) and exact duplicates are dropped, leaving 20,539. The tool descriptions come from the OpenAI plugin store, and the queries were generated with ChatGPT and GPT-4. Huang et al., *MetaTool Benchmark for Large Language Models*, ICLR 2024.
- **Wikipedia** padding text for the prompt-length control comes from `wikimedia/wikipedia` (config `20231101.en`) on Hugging Face, licensed CC BY-SA 3.0 and GFDL. Padded prompts published in this repository carry the same share-alike license.

`03_make_padding.py` streams the split with a seeded shuffle (seed 0, buffer 10,000) and keeps one 60 to 150-word paragraph per article, 2,000 in all (from 3,805 articles read), with each article's title and URL in `data/processed/padding.jsonl`. Each padded prompt skips the 10% of paragraphs most similar to its query (bge; `PAD_SHARE` in `src/padding.py`), fixed on Nov 25 after a dev-set preview of 5 queries (`audits/padding_preview.txt`).

## Contributors

| Name | Main contributions |
| --- | --- |
| Sahil Subodh Bane | Tool pool, embeddings, candidate lists, description rewrites and their audit, padding, description and length ablations, error-analysis tables, ambiguity-audit sheet, cache-merge script |
| Nishaant Sitendra Soni | Model wrapper and response cache, retrieval, all selection methods, main Qwen and Ultra runs, retriever / filler-seed / similarity-definition ablations, run manifests, CI, README |
| Mohit Sharma | Nano and Super ladder runs, analysis script, statistics and regression (H1 to H5, covariates, robustness), audits, figures |
