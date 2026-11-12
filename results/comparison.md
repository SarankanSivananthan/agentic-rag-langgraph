## baseline

| Category | Questions | Correct (95% CI) | Correct and grounded (95% CI) | Calls to tools / question | Used the tools it needed | LLM calls | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% (57%-90%) | 73% (57%-90%) | 1.0 | 100% | 1.0 | 9.2 | 273 / 17 |
| calculation | 24 | 33% (17%-54%) | 33% (17%-54%) | 1.0 | 0% | 1.0 | 9.3 | 275 / 16 |
| multi-step | 24 | 17% (4%-33%) | 17% (4%-33%) | 1.0 | 100% | 1.0 | 8.6 | 286 / 13 |
| unanswerable | 20 | 100% (100%-100%) | 100% (100%-100%) | 1.0 | 100% | 1.0 | 9.4 | 250 / 14 |
| all (mixture) | 98 | 55% (46%-64%) | 55% (46%-64%) | 1.0 | 76% | 1.0 | 9.1 | 272 / 15 |

## agent

| Category | Questions | Correct (95% CI) | Correct and grounded (95% CI) | Calls to tools / question | Used the tools it needed | LLM calls | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| lookup | 30 | 50% (33%-67%) | 43% (27%-60%) | 1.0 | 83% | 2.0 | 27.4 | 1009 / 41 |
| calculation | 24 | 21% (4%-38%) | 0% (0%-0%) | 1.0 | 0% | 2.0 | 20.4 | 913 / 46 |
| multi-step | 24 | 33% (17%-54%) | 12% (0%-25%) | 1.0 | 100% | 2.0 | 22.9 | 1080 / 45 |
| unanswerable | 20 | 10% (0%-25%) | 10% (0%-25%) | 1.0 | 65% | 2.0 | 20.0 | 981 / 32 |
| all (mixture) | 98 | 31% (22%-40%) | 18% (11%-26%) | 1.0 | 63% | 2.0 | 23.1 | 997 / 41 |

## agent against baseline, paired, plain correctness

| Category | Questions | baseline | agent | Difference, agent - baseline (95% CI) | Only baseline right | Only agent right | Sign test p |
|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% | 50% | -23 (-40 to -7) pts | 8 | 1 | 0.039 |
| calculation | 24 | 33% | 21% | -12 (-38 to +12) pts | 6 | 3 | 0.508 |
| multi-step | 24 | 17% | 33% | +17 (+0 to +38) pts | 1 | 5 | 0.219 |
| unanswerable | 20 | 100% | 10% | -90 (-100 to -75) pts | 18 | 0 | 0.000 |
| all (mixture) | 98 | 55% | 31% | -24 (-36 to -12) pts | 33 | 9 | 0.000 |

## agent against baseline, paired, correct AND grounded in what was retrieved

| Category | Questions | baseline | agent | Difference, agent - baseline (95% CI) | Only baseline right | Only agent right | Sign test p |
|---|---|---|---|---|---|---|---|
| lookup | 30 | 73% | 43% | -30 (-50 to -10) pts | 10 | 1 | 0.012 |
| calculation | 24 | 33% | 0% | -33 (-54 to -17) pts | 8 | 0 | 0.008 |
| multi-step | 24 | 17% | 12% | -4 (-12 to +0) pts | 1 | 0 | 1.000 |
| unanswerable | 20 | 100% | 10% | -90 (-100 to -75) pts | 18 | 0 | 0.000 |
| all (mixture) | 98 | 55% | 18% | -37 (-47 to -27) pts | 37 | 1 | 0.000 |

## What each system did: baseline

| Category | Questions | Said "I don't know" | Tool calls per question (min-max) | Searched at all | Searched twice or more | Right but not grounded |
|---|---|---|---|---|---|---|
| lookup | 30 | 3 | 1 | 30 | 0 | 0 |
| calculation | 24 | 14 | 1 | 24 | 0 | 0 |
| multi-step | 24 | 19 | 1 | 24 | 0 | 0 |
| unanswerable | 20 | 20 | 1 | 20 | 0 | n/a |

## What each system did: agent

| Category | Questions | Said "I don't know" | Tool calls per question (min-max) | Searched at all | Searched twice or more | Right but not grounded |
|---|---|---|---|---|---|---|
| lookup | 30 | 1 | 1 | 25 | 0 | 2 |
| calculation | 24 | 5 | 1 | 0 | 0 | 5 |
| multi-step | 24 | 4 | 1 | 24 | 0 | 5 |
| unanswerable | 20 | 2 | 1 | 13 | 0 | n/a |
