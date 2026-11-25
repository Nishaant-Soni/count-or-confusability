"""Write the terse, contrastive, and examples description variants with the rewriter model.

    python scripts/02_make_descriptions.py                     # prints the number of rewrites and the cost estimate
    python scripts/02_make_descriptions.py --sample 3 --yes    # rewrites the first 3 tools and prints them; writes nothing
    python scripts/02_make_descriptions.py --yes               # rewrites all 199 tools and writes the outputs

Inputs are tools.json and neighbors.json only. This script never opens a query file, so no
variant, the example requests included, can come from MetaTool queries; the leakage and
overlap checks against queries run in 05_analyze.py (implementation plan §6 and §11).

Every call goes through llm.generate with the `rewriter` entry in models.yaml (Alibaba,
reasoning off, temperature 0), so each rewrite is cached and the outputs rebuild exactly from
the cache. A rewrite that breaks a rule (its word budget, the nearest neighbor's exact name,
2 to 3 quoted example requests, or being cut off) is asked for again with the problems listed,
up to three attempts. The follow-up is part of the prompt, so it is cached too. If any rewrite
still breaks a rule, nothing is written.

Outputs:
  data/processed/descriptions_terse.json, _contrastive.json, _examples.json   {name: description}
  audits/rewrites_spotcheck.csv    40 tools for the task-11 spot-check; each rater fills their
                                   own copy, audits/rewrites_spotcheck_filled_<name>.csv
  data/processed/descriptions.manifest.json   OpenRouter's listing for the pinned provider,
                                   written only when a run makes a real call
Existing outputs are kept, not overwritten; pass --force to rewrite them.

Task 11: list each rewrite the spot-check marks as wrong in audits/rewrites_redo.csv
(columns tool, variant, note). Each is asked for again with the note, and the new rewrite
replaces it. Then rerun with --yes --force.
"""

import argparse
import csv
import io
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import LLM, BudgetExceeded, cost_usd, load_models, model_manifest, run_status  # noqa: E402
from src.results import append_manifest, update_last_manifest  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
AUDITS = ROOT / "audits"
MANIFEST = PROCESSED / "descriptions.manifest.json"
REDO_FILE = AUDITS / "rewrites_redo.csv"
MODEL = "rewriter"
VARIANTS = ("terse", "contrastive", "examples")
WORDS = {"terse": (1, 15), "contrastive": (30, 45), "examples": (30, 45)}  # contrastive and examples share one budget
MAX_TOKENS = 200       # generate()'s default of 20 would cut every rewrite off
MAX_ATTEMPTS = 3       # the first answer plus up to two follow-ups
BUDGET_USD = 0.25      # the full run is estimated at a few cents
EST_COMPLETION = 80    # tokens per rewrite, for the cost estimate only
SPOTCHECK_SEED = 3
SPOTCHECK_SIZE = 40
QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})

SYSTEM = ("You rewrite short descriptions of software tools. Reply with the rewritten description only: "
          "plain text on one line, with no label, no surrounding quotes, and no markdown.")
COMMON = "Do not add capabilities the original description does not mention, and do not mention the tool's own name."
PROMPTS = {
    "terse": (
        "Tool name: {name}\nOriginal description: {desc}\n\n"
        "Rewrite the description as one sentence of at most 15 words that states the tool's main function. "
        + COMMON),
    "contrastive": (
        "Tool name: {name}\nOriginal description: {desc}\n\n"
        "Its two most similar tools in the catalog:\n- {n1}: {d1}\n- {n2}: {d2}\n\n"
        "Rewrite the description in 30 to 45 words. State the tool's main function, then draw the boundary "
        "against {n1} (and against {n2} too, but only if a user could easily confuse it with this tool), in the form: \"Use this tool to ...; for ..., use {n1} "
        "instead.\" Write those tool names exactly as shown, and describe them only as their descriptions "
        "above support. " + COMMON),
    "examples": (
        "Tool name: {name}\nOriginal description: {desc}\n\n"
        "Rewrite the description in 30 to 45 words. State the tool's main function, then give 2 or 3 short "
        "example requests a user might send to it, each in double quotes, in the form: <main function>. "
        "Example requests: \"...\"; \"...\". Base the examples on the original description only. " + COMMON),
}
FIX = "That rewrite breaks the rules: {problems}. Write it again, following every rule above. Reply with the description only."
REDO = ("A reviewer marked this rewrite as wrong: {note}. Write it again, following every rule above. "
        "Reply with the description only.")
SHEET_COLUMNS = [
    "tool", "original", "terse", "contrastive", "contrastive_neighbors", "examples",
    "terse_meaning_changed", "contrastive_meaning_changed", "contrastive_misdescribes_neighbor",
    "contrastive_names_confusable_tool", "examples_meaning_changed", "notes",
]
RATING_COLUMNS = SHEET_COLUMNS[6:]


# ---------- checking a rewrite ----------

def clean(text):
    """One line, straight quotes, and no quotes wrapped around the whole answer."""
    text = " ".join((text or "").translate(QUOTES).split())
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'" and text[0] not in text[1:-1]:
        text = text[1:-1].strip()
    return text


def words(text):
    return len(text.split())


def names_tool(text, name, after=""):
    """True if the text names the tool exactly: case-sensitive, and not inside a longer name.

    `&` counts as part of a name (PDF&URLTool must not count as naming URLTool). With
    after="use", the name must follow the word "use", which tells a neighbor named with an
    ordinary word (speak, dev, calculator) apart from that word used in passing.
    """
    lead = rf"(?i:\b{after})\s+" if after else r"(?<![\w&])"
    return re.search(rf"{lead}{re.escape(name)}(?![\w&])", text) is not None


def problems(variant, text, near):
    """The rules a rewrite breaks, worded for the follow-up prompt (empty if it follows them all)."""
    found = []
    lo, hi = WORDS[variant]
    n = words(text)
    if n == 0:
        found.append("it is empty")
    elif not lo <= n <= hi:
        found.append(f"it has {n} words, and it must have {lo} to {hi}" if lo > 1
                     else f"it has {n} words, and it must have at most {hi}")
    if variant == "contrastive" and not names_tool(text, near[0], after="use"):
        found.append(f'it must name {near[0]} exactly as written, in "use {near[0]} instead"')
    if variant == "examples":
        k = len(re.findall(r'"[^"]+"', text))
        if not 2 <= k <= 3:
            found.append(f"it has {k} example requests in double quotes, and it must have 2 or 3")
    return found


# ---------- asking the rewriter ----------

def first_messages(variant, name, tools, neighbors):
    """The prompt: the tool's original description, plus (contrastive only) its two nearest neighbors."""
    n1, n2 = neighbors[name][:2]
    user = PROMPTS[variant].format(name=name, desc=tools[name], n1=n1, d1=tools[n1], n2=n2, d2=tools[n2])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


class Rewriter:
    """Asks the rewriter through llm.generate, and asks again with the problems listed until a rewrite follows the rules."""

    def __init__(self, llm, on_new_call=lambda: None):
        self.llm, self.on_new_call = llm, on_new_call
        self.enc = tiktoken.get_encoding("cl100k_base")
        self.calls = self.new_calls = 0

    def ask(self, messages):
        tokens = sum(len(self.enc.encode(m["content"])) for m in messages)
        out = self.llm.generate(MODEL, messages, max_tokens=MAX_TOKENS, est_prompt_tokens=tokens)
        self.calls += 1
        if not out["cached"]:
            self.new_calls += 1
            self.on_new_call()
        return out

    def rewrite(self, variant, messages, near):
        """Returns (text, messages, problems, attempts); messages end with the last answer."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            out = self.ask(messages)
            text = clean(out["text"])
            found = problems(variant, text, near)
            if out.get("finish_reason") != "stop":
                found.append("it was cut off before the end")
            messages = messages + [{"role": "assistant", "content": out["text"] or ""}]
            if not found or attempt == MAX_ATTEMPTS:
                return text, messages, found, attempt
            messages = messages + [{"role": "user", "content": FIX.format(problems="; ".join(found))}]


def load_redo(path, tools):
    """{(tool, variant): note} from audits/rewrites_redo.csv, if it exists."""
    if not Path(path).exists():
        return {}
    redo = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            tool, variant, note = (row.get(k, "").strip() for k in ("tool", "variant", "note"))
            if tool not in tools or variant not in VARIANTS or not note:
                raise SystemExit(f"{Path(path).name}: bad row {row}; it needs a known tool, "
                                 f"a variant in {VARIANTS}, and a note")
            redo[(tool, variant)] = note
    return redo


def rewrite_all(names, tools, neighbors, rewriter, redo):
    """Every (tool, variant) in a fixed order. Returns ({variant: {name: text}}, one report row per rewrite)."""
    variants, report = {v: {} for v in VARIANTS}, []
    for name in names:
        near = neighbors[name][:2]
        for variant in VARIANTS:
            text, msgs, found, attempts = rewriter.rewrite(variant, first_messages(variant, name, tools, neighbors), near)
            note = redo.get((name, variant))
            if note:
                msgs = msgs + [{"role": "user", "content": REDO.format(note=note)}]
                text, msgs, found, more = rewriter.rewrite(variant, msgs, near)
                attempts += more
            variants[variant][name] = text
            report.append({"tool": name, "variant": variant, "attempts": attempts,
                           "problems": found, "redone": bool(note)})
    return variants, report


# ---------- outputs ----------

def as_json(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def spotcheck_csv(tools, neighbors, variants):
    """40 random tools (fixed seed): the original and the three rewrites, plus empty rating columns."""
    rows = []
    for name in random.Random(SPOTCHECK_SEED).sample(list(tools), min(SPOTCHECK_SIZE, len(tools))):
        rows.append({"tool": name, "original": tools[name], **{v: variants[v][name] for v in VARIANTS},
                     "contrastive_neighbors": " | ".join(f"{n}: {tools[n]}" for n in neighbors[name][:2]),
                     **{c: "" for c in RATING_COLUMNS}})
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SHEET_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def save(path, text, force):
    """Write text unless the file already holds other content. Returns written, unchanged, or kept."""
    path = Path(path)
    if path.exists():
        if path.read_text() == text:
            return "unchanged"
        if not force:
            return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


def outputs(processed, audits, tools, neighbors, variants):
    """{path: text} for every output file."""
    files = {Path(processed) / f"descriptions_{v}.json": as_json({n: variants[v][n] for n in tools}) for v in VARIANTS}
    files[Path(audits) / "rewrites_spotcheck.csv"] = spotcheck_csv(tools, neighbors, variants)
    return files


def word_summary(variants, neighbors):
    lines = []
    for v in VARIANTS:
        counts = [words(t) for t in variants[v].values()]
        lo, hi = WORDS[v]
        lines.append(f"  {v:<12} words: mean {sum(counts) / len(counts):.1f}, range {min(counts)} to {max(counts)} "
                     f"(budget {lo} to {hi})")
    con = variants["contrastive"]
    first = sum(names_tool(t, neighbors[n][0]) for n, t in con.items())
    second = sum(names_tool(t, neighbors[n][1]) for n, t in con.items())
    lines.append(f"  contrastive: {first}/{len(con)} name the nearest neighbor, {second}/{len(con)} also the second")
    return "\n".join(lines)


def print_sample(names, tools, neighbors, variants, report):
    rows = {(r["tool"], r["variant"]): r for r in report}
    for name in names:
        print(f"\n{name}\n  original: {tools[name]}\n  neighbors: {', '.join(neighbors[name][:2])}")
        for v in VARIANTS:
            r = rows[(name, v)]
            flag = f"  BREAKS: {'; '.join(r['problems'])}" if r["problems"] else ""
            print(f"  {v} ({words(variants[v][name])} words, {r['attempts']} attempt(s)): {variants[v][name]}{flag}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="make the calls (without it, print the estimate only)")
    ap.add_argument("--sample", type=int, metavar="N", help="rewrite only the first N tools and print them; writes nothing")
    ap.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    args = ap.parse_args()

    with open(PROCESSED / "tools.json") as f:
        tools = json.load(f)
    with open(PROCESSED / "neighbors.json") as f:
        neighbors = json.load(f)
    redo = load_redo(REDO_FILE, tools)
    names = list(tools)[: args.sample] if args.sample else list(tools)

    models = load_models()
    enc = tiktoken.get_encoding("cl100k_base")
    est = sum(cost_usd(models[MODEL], sum(len(enc.encode(m["content"])) for m in first_messages(v, n, tools, neighbors)),
                       EST_COMPLETION) for n in names for v in VARIANTS)
    print(f"{len(names) * len(VARIANTS)} rewrites ({len(names)} tools x {len(VARIANTS)} variants) with "
          f"{models[MODEL]['id']}, plus follow-ups for any that break a rule; estimated ${est:.4f} "
          f"(cap ${BUDGET_USD}; cached calls cost nothing)")
    if redo:
        print(f"{len(redo)} rewrites will be redone with the notes in {REDO_FILE.relative_to(ROOT)}")
    if not args.yes:
        print("dry run: add --yes to run")
        return

    llm = LLM(budget_usd=BUDGET_USD)
    manifest, error = None, None

    def on_new_call():  # the manifest records OpenRouter's listing at the first real call, as 04_run.py does
        nonlocal manifest
        if manifest is None:
            manifest = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "running",
                        "new_calls": 0, "spent_usd": 0, "models": [model_manifest(models[MODEL])]}
            append_manifest(MANIFEST, manifest)

    rewriter = Rewriter(llm, on_new_call)
    try:
        variants, report = rewrite_all(names, tools, neighbors, rewriter, redo)
    except BudgetExceeded as err:
        error = err
        sys.exit(f"stopped: {err}. Finished rewrites are cached; rerun to continue.")
    except BaseException as err:  # a failed call or Ctrl-C; finished rewrites are cached
        error = err
        raise
    finally:
        if manifest is not None:
            manifest.update(status=run_status(error), new_calls=rewriter.new_calls,
                            spent_usd=round(llm.spent_usd, 6), ended=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            update_last_manifest(MANIFEST, manifest)
    print(f"{rewriter.calls} calls ({rewriter.new_calls} new, the rest from the cache); spent ${llm.spent_usd:.4f}")
    asked_again = sum(r["attempts"] > 1 for r in report)
    print(f"{asked_again} rewrites needed a follow-up; {sum(r['redone'] for r in report)} redone from the redo file")

    if args.sample:
        print_sample(names, tools, neighbors, variants, report)
        print("\nsample only: nothing written")
        return

    print(word_summary(variants, neighbors))
    broken = [r for r in report if r["problems"]]
    if broken:
        for r in broken:
            print(f"  BREAKS {r['tool']} ({r['variant']}): {'; '.join(r['problems'])}")
        sys.exit(f"{len(broken)} rewrites still break a rule after {MAX_ATTEMPTS} attempts, so nothing was written. "
                 f"Add a note for each to {REDO_FILE.relative_to(ROOT)} and rerun.")

    for path, text in outputs(PROCESSED, AUDITS, tools, neighbors, variants).items():
        status = save(path, text, args.force)
        print(f"  {status:<9} {path.relative_to(ROOT)}")
        if status == "kept":
            print(f"    WARNING: {path.name} already exists with other content and was kept; pass --force to replace it")


if __name__ == "__main__":
    main()