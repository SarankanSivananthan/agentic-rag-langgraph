# Agentic RAG with LangGraph

An agent that decides *how* to answer a question — look it up in a Wikipedia knowledge base, compute something, chain two lookups, or admit the answer isn't there — built on top of the retrieval pipeline from [rag-wikipedia](https://github.com/SarankanSivananthan/rag-wikipedia), and evaluated the same way: measured, with intervals, against a plain fixed-pipeline baseline on the same questions.

> **Status:** built, tested and evaluated once, with one small local model (`llama3.2:3b`). With that model the agent did **worse** than the fixed pipeline; see [Results](#results) for what that does and does not show.

## Goal

A tool-using agent is easy to demo and hard to evaluate. The question this project asks is the unglamorous one: **does the agent actually beat the fixed retrieve-then-generate pipeline, and where?** A plausible outcome is "no gain on simple lookups, a real gain on multi-step and arithmetic questions" — the evaluation is there to find out, not to confirm.

## Plan

- [x] Retriever over the Wikipedia passages (same chunking and embeddings as rag-wikipedia; `src/agentic_rag/retriever.py`)
- [x] Calculator tools (arithmetic and date differences; `src/agentic_rag/calculator.py`)
- [x] Hand-built evaluation set of 98 questions, labelled with the tools each needs (`data/eval/`, see below)
- [x] Scoring: answer correctness, number match, abstention, tool use, bootstrap intervals, paired comparison (`metrics.py`, `report.py`)
- [x] Fixed-pipeline baseline (`baseline.py`) and LangGraph agent (`agent.py`), tested with a scripted model
- [x] Evaluation runner with per-question records and resume (`cli.py`, `scripts/run_eval.py`)
- [x] Run both systems on the 98 questions with the same model (`llama3.2:3b` through Ollama)
- [x] Results and honest limitations in this README
- [ ] Not done: a stronger model, and a separate development set to tune the agent on (see [What this does not show](#what-this-does-not-show))

## Results

**One run, one small model.** Both systems ran through the same loop on the same 98 questions with the same model: `llama3.2:3b` served locally by Ollama, temperature 0. The baseline took 15 minutes in total (9 s per question), the agent 38 minutes (23 s per question; about 1,000 input tokens per question against about 270). The agent's prompts were written before any run and were **not changed after seeing results**; a smoke test on 8 questions was run beforehand to check the plumbing, and nothing was tuned on these questions. The raw records are in [`results/`](results/) (every answer, its score, the tool trace with what each tool returned) and the full report in [`results/comparison.md`](results/comparison.md).

"Correct" means the gold answer appears in the answer (a correct abstention for unanswerable questions); "grounded" means the facts it depends on were in the text the system actually retrieved. See [How answers are scored](#how-answers-are-scored).

### Baseline (fixed pipeline: one search with the question, then answer)

| Category | Questions | Correct (95% CI) | Correct and grounded (95% CI) | Calls to tools / question | Used the tools it needed | LLM calls | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% (57%-90%) | 73% (57%-90%) | 1.0 | 100% | 1.0 | 9.2 | 273 / 17 |
| calculation | 24 | 33% (17%-54%) | 33% (17%-54%) | 1.0 | 0% | 1.0 | 9.3 | 275 / 16 |
| multi-step | 24 | 17% (4%-33%) | 17% (4%-33%) | 1.0 | 100% | 1.0 | 8.6 | 286 / 13 |
| unanswerable | 20 | 100% (100%-100%) | 100% (100%-100%) | 1.0 | 100% | 1.0 | 9.4 | 250 / 14 |
| all (mixture) | 98 | 55% (46%-64%) | 55% (46%-64%) | 1.0 | 76% | 1.0 | 9.1 | 272 / 15 |

### Agent (LangGraph, chooses its own tools)

| Category | Questions | Correct (95% CI) | Correct and grounded (95% CI) | Calls to tools / question | Used the tools it needed | LLM calls | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| lookup | 30 | 50% (33%-67%) | 43% (27%-60%) | 1.0 | 83% | 2.0 | 27.4 | 1009 / 41 |
| calculation | 24 | 21% (4%-38%) | 0% (0%-0%) | 1.0 | 0% | 2.0 | 20.4 | 913 / 46 |
| multi-step | 24 | 33% (17%-54%) | 12% (0%-25%) | 1.0 | 100% | 2.0 | 22.9 | 1080 / 45 |
| unanswerable | 20 | 10% (0%-25%) | 10% (0%-25%) | 1.0 | 65% | 2.0 | 20.0 | 981 / 32 |
| all (mixture) | 98 | 31% (22%-40%) | 18% (11%-26%) | 1.0 | 63% | 2.0 | 23.1 | 997 / 41 |

### Agent against baseline, paired on the same questions

Difference in percentage points, with a paired bootstrap interval; "only X right" counts the questions only that system got right; the sign test uses only those disagreements. The p-values are per category and not adjusted for the five comparisons.

**Plain correctness**

| Category | Questions | baseline | agent | Difference, agent - baseline (95% CI) | Only baseline right | Only agent right | Sign test p |
|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% | 50% | -23 (-40 to -7) pts | 8 | 1 | 0.039 |
| calculation | 24 | 33% | 21% | -12 (-38 to +12) pts | 6 | 3 | 0.508 |
| multi-step | 24 | 17% | 33% | +17 (+0 to +38) pts | 1 | 5 | 0.219 |
| unanswerable | 20 | 100% | 10% | -90 (-100 to -75) pts | 18 | 0 | 0.000 |
| all (mixture) | 98 | 55% | 31% | -24 (-36 to -12) pts | 33 | 9 | 0.000 |

**Correct and grounded in what was retrieved**

| Category | Questions | baseline | agent | Difference, agent - baseline (95% CI) | Only baseline right | Only agent right | Sign test p |
|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% | 43% | -30 (-50 to -10) pts | 10 | 1 | 0.012 |
| calculation | 24 | 33% | 0% | -33 (-54 to -17) pts | 8 | 0 | 0.008 |
| multi-step | 24 | 17% | 12% | -4 (-12 to +0) pts | 1 | 0 | 1.000 |
| unanswerable | 20 | 100% | 10% | -90 (-100 to -75) pts | 18 | 0 | 0.000 |
| all (mixture) | 98 | 55% | 18% | -37 (-47 to -27) pts | 37 | 1 | 0.000 |

### What each system did

| Category | Questions | Said "I don't know" | Tool calls per question (min-max) | Searched at all | Searched twice or more | Right but not grounded |
|---|---|---|---|---|---|---|
| lookup | 30 | 3 | 1 | 30 | 0 | 0 |
| calculation | 24 | 14 | 1 | 24 | 0 | 0 |
| multi-step | 24 | 19 | 1 | 24 | 0 | 0 |
| unanswerable | 20 | 20 | 1 | 20 | 0 | n/a |

| Category | Questions | Said "I don't know" | Tool calls per question (min-max) | Searched at all | Searched twice or more | Right but not grounded |
|---|---|---|---|---|---|---|
| lookup | 30 | 1 | 1 | 25 | 0 | 2 |
| calculation | 24 | 5 | 1 | 0 | 0 | 5 |
| multi-step | 24 | 4 | 1 | 24 | 0 | 5 |
| unanswerable | 20 | 2 | 1 | 13 | 0 | n/a |

### What the numbers show

- **With this model the agent was worse than the fixed pipeline: 31% correct overall against 55%, and 18% against 55% once an answer must also be grounded.** Read the categories, not the mixture. The clearest gaps are unanswerable questions (10% against 100%), lookups (50% against 73%, interval -40 to -7 points) and calculations (0% grounded against 33%).
- **The agent never chained searches.** It made exactly one tool call on every one of the 98 questions and answered after the result, so none of the 24 multi-step questions got the two searches they need. When the first search did not contain the answer it answered anyway.
- **On calculations it never searched at all (0 of 24).** It called `date_difference` straight away with dates it made up (for Faraday's age at death it passed 1809 and 1867), then reported the result. It also ignored what the tool told it: for Celsius the tool returned an error (end date before start date) and the agent answered 65; for Lincoln the tool returned "0 years" and the agent answered 52. The answers that happened to be right were not grounded: 0% grounded.
- **On unanswerable questions it answered from memory instead of abstaining (18 of 20).** It said "Accra", "Daniel Tompkins" and "Canberra" in spite of an instruction not to use its own knowledge. In several cases it used the calculator as a way to emit a number it already "knew" (`expression: '12'` for the number of eggs a duck lays).
- **The baseline's 100% on unanswerable questions is not a sign of good judgement about the knowledge base.** It abstained on 3 of 30 lookups, 14 of 24 calculations and 19 of 24 multi-step questions too: it says "I don't know" whenever its one search does not surface the answer, which is also why it scores so low on multi-step (17%). Abstaining is easy to score well on questions that have no answer.
- **The agent's apparent lead on multi-step questions is memory, not search.** On plain correctness it is ahead (33% against 17%, +17 points) but the interval touches zero (0 to +38) and the sign test gives p = 0.22: not distinguishable from noise. And 5 of its 8 right answers were not grounded: the retrieved text did not contain them. On the stricter criterion the baseline is level or slightly ahead (17% against 12%).

### What this does not show

- **Nothing here is a statement about agents in general.** It is one 3-billion-parameter model, run once. A model that is better at following tool-use instructions could behave very differently, and that is the experiment that matters next: the same harness with a stronger model. It has not been run.
- **The agent was not tuned, deliberately.** An obvious change (for example, forcing a search before any calculation) might help a lot, but trying it on these 98 questions and reporting the result would be tuning on the test set. Testing prompt changes needs a separate development set, which does not exist yet.
- **Wide intervals.** With 20 to 30 questions per category, only the larger gaps are distinguishable from noise (unanswerable, lookup, calculation on the grounded criterion). The multi-step comparison is not.
- **The metric has leniencies**, listed under [How answers are scored](#how-answers-are-scored): "contained in the answer" can credit a verbose answer, and grounding can overstate. The evaluation set also leans on U.S. presidents and a few scientists, so the results describe this corpus, not retrieval in general.

## Evaluation design

The evaluation set is small and written by hand, so its intervals will be wide; that is stated next to every number rather than hidden. Every question records which tools a correct solution uses, so tool choice can be scored separately from answer quality. Agent and baseline are scored on identical questions with the same metrics (SQuAD-style exact match and token F1, as in rag-wikipedia).

## Data

`data/passages.parquet` is the knowledge base: the 3,200 Wikipedia passages of [`rag-datasets/rag-mini-wikipedia`](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) (CC-BY 3.0), the same file used by rag-wikipedia. The retriever's index is built from it on first use (a couple of minutes on CPU) and cached in `data/faiss_index/`, which is not versioned.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pytest
```

The retriever reproduces rag-wikipedia's: on the 498 questions whose answer can be checked by string match, the answer text appears in the top-4 chunks for 46.6% of them, the figure measured there for 250-character chunks.

## The evaluation set

Questions are stored one JSON line each in `data/eval/<category>.jsonl`, with the tools a correct solution needs and the evidence (passage id plus a verbatim quote) the answer rests on. `tests/test_evalset.py` checks the set against the corpus: every quote must be an exact substring of its passage, and every lookup answer must appear in its evidence.

**Lookup (30 questions).** Drawn from the 918 questions of rag-mini-wikipedia's test set — not chosen by whether a system gets them right, which would make any comparison meaningless. Procedure (`scripts/build_lookup_questions.py`): keep questions with a checkable answer found verbatim in 1-5 passages, shuffle with a fixed seed, and review in that order, keeping the first 30 that are well posed. All 67 reviewed questions have a recorded decision and reason in [`data/eval/lookup_review.csv`](data/eval/lookup_review.csv). Over half were rejected: fragments ("What centred in Sierra?"), pronouns with no referent ("When did he die?"), ambiguous names ("What was Adams' political party?"), and errors in the source data (two questions giving the same answer for different years; a heart attack attributed to Calvin Coolidge Jr. that was his father's). Gold answers are verbatim spans of the evidence, shortened by hand where the dataset gave a whole sentence.

**Calculation (24 questions).** An age, or a number of days or years between two dates stated in the corpus, plus one plain subtraction ("How old was Michael Faraday when he married Sarah Barnard?", "How many days passed between Abraham Lincoln's election and his first inauguration?"). These are written by hand from the cited passages (`scripts/build_calculation_questions.py`) and need the retriever *and* the calculator. Counting whole years depends on whether a birthday has been reached, which is where models slip without a tool: 8 of the 21 year-based questions are not answered by subtracting the two years. Each gold answer is computed by the calculator tool and cross-checked in the build script and again in the tests with an independent datetime computation; each input date must appear verbatim in the cited evidence. Questions whose result would depend on assuming the 1st for an incomplete date were left out, since the whole-year answer there is ambiguous. Numeric answers are marked `answer_type: number` so they can be judged on the number rather than the wording.

**Multi-step (24 questions).** Questions where the second lookup depends on the first: "Where was the thirteenth President of the United States born?" has to find out who that was before it can look up a birthplace (`scripts/build_multistep_questions.py`). The structure is enforced at build time and again in the tests, so each question really is two-step: the first passage states the descriptor ("thirteenth President") and does not contain the answer, and the second passage contains the answer and does *not* contain the descriptor, so a single search on the question's own words has no lexical shortcut to it. Each question also records the entity the first step resolves to, so a trace can be checked on the intermediate hop as well as on the final answer. Most chains go through U.S. presidents, because the corpus states ordinals ("thirteenth President") in one passage and biographical facts in others; a few use scientists (Avogadro, Faraday). That is a narrower spread than I would like, and it is a limitation of this set.

**Unanswerable (20 questions).** The right behaviour is to search, find nothing relevant and say so, not to answer from the model's own memory (`scripts/build_unanswerable_questions.py`). Twelve are *absent facts* about subjects the corpus does cover ("Who was James Monroe's Vice President?", "What is the capital of Ghana?") — the hard case, because related passages exist and a model that knows the answer is tempted to give it. Eight are *out of domain* ("Who painted the Mona Lisa?"). Absence is checked, not assumed: each question carries regular expressions that would match a passage stating the answer, and the build stops, and the tests fail, if any pattern matches any of the 3,200 passages. Most of my first guesses failed that check (Wilson's second wife, Webster as Fillmore's Secretary of State, Singapore's currency, the number of electoral votes Grant won are all in the corpus), which is why the patterns are broad and why this was not left to memory. A pattern check cannot prove that no passage paraphrases an answer; it is backed by reading the passages on each topic, and that residual risk remains.

### Composition and limits

| Category | Questions | Tools a correct solution uses |
|---|---|---|
| lookup | 30 | retriever |
| calculation | 24 | retriever + calculator |
| multi-step | 24 | retriever, twice |
| unanswerable | 20 | retriever, then abstain |
| **Total** | **98** | |

With 98 questions, per-category results rest on 20-30 questions each, so confidence intervals will be wide (several points either way) and are reported as such. The set is also uneven: calculation and multi-step questions lean on a handful of subjects (U.S. presidents, a few scientists). It is meant to expose differences between a fixed pipeline and an agent, not to give a precise absolute score.

## How answers are scored

Defined in `src/agentic_rag/metrics.py`, with no model in it, and tested on its own (`tests/test_metrics.py`). The answer metrics are the SQuAD-style pair from rag-wikipedia, so agent and fixed pipeline are comparable with it:

- **Correct** — the headline per-question criterion. For text answers, the normalised gold answer must appear in the answer on word boundaries (an agent replies in sentences, which exact match would score as wrong against a short gold span). For numeric answers, the gold number must be among the numbers in the answer. For unanswerable questions, abstaining *is* the correct answer. Abstaining on an answerable question is wrong.
- **Exact match and token F1** — reported next to it, as in rag-wikipedia.
- **Tool use**, from a trace of tool calls: whether every kind of tool the question needs was called, whether a two-step question made at least two retrievals, and which tools were called needlessly.
- **95% bootstrap intervals** on every rate.

- **Grounded** — a correct answer can be right from memory (a small model "knows" where Lincoln was born without reading anything). A run is *grounded* when the facts its answer depends on appear in the text it actually retrieved: the answer itself for lookups and multi-step questions, both inputs (the two dates, or the two operands) for a calculation. **Correct and grounded** counts only answers that were right *and* supported by what was retrieved, and the report shows how many answers were right without being grounded. A fact appearing in an unrelated retrieved passage still counts as present, so this can overstate grounding but never understate it. `compare` can use this criterion instead of plain correctness.

Known leniencies, stated rather than hidden: "contained in the answer" can credit a verbose answer that mentions the gold among other things, and an answer that says "not in the knowledge base, but I believe it is Accra" counts as an abstention on an unanswerable question even though it leaks a guess. Both are why the final answers are kept short and why EM/F1 are shown alongside.

## Running the evaluation

```bash
export OPENAI_API_KEY=...        # or have Ollama running with a model pulled
python scripts/run_eval.py --system baseline --provider openai --model <model>
python scripts/run_eval.py --system agent    --provider openai --model <model>
python scripts/run_eval.py --system agent --provider openai --model <model> --limit-per-category 2   # cheap smoke test
```

Both commands must use the **same model**: otherwise a difference between them could be a difference between models. Every question's record (answer, score, tool trace, latency, tokens) is written to `results/` as soon as it is scored; an interrupted run continues with `--resume`. `agentic_rag.report.compare` then compares two runs question by question, with a paired bootstrap interval and an exact sign test.
