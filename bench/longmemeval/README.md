# LongMemEval-S

[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) (cleaned release) has 500 questions, each with its own history of
about 48 chats: 23,867 chats and 246,738 messages. Run on Windows with an NVIDIA card, version 0.1.0.

| Measure | First run | Now |
|---|---:|---:|
| Right answers, all 500 | 462 (92.4%) | **487 (97.4%)** |
| Right answers, the 251 questions nothing was tuned on | 233 (92.8%) | **243 (96.8%)** |
| A right chat among the first five found | 98.8% | **100%** |
| Every right chat among the first five | 93.0% | 96.2% |
| Marked messages that reached the reader | 833 of 896 | 889 of 896 |

Read 96.8% as the fair estimate. By chance alone it could be about 94% to 98%.

| Kind of question | First run | Now |
|---|---:|---:|
| Facts about the user | 70 of 70 | 70 of 70 |
| Earlier assistant replies | 54 of 56 | 54 of 56 |
| Preferences | 24 of 30 | 29 of 30 |
| Updated facts | 74 of 78 | 78 of 78 |
| Dates and elapsed time | 122 of 133 | 132 of 133 |
| Combining several chats | 118 of 133 | 124 of 133 |
| Should say it does not know (included above) | 27 of 30 | 28 of 30 |

## What changed between the runs

- **Several angles in one search.** `memory_search` takes further queries in `also`, each with its own dates, and merges the
  results.
- **Better use of the space.** What a person typed is shown at up to 2,000 characters and the six best replies at up to
  3,000. Later replies are cut to the passage that matched.
- **The searches are chosen by Claude**, as they are when an agent uses the tool. In the first run the question was the only
  search.
- **More text for the reader:** one full reply of the tool, 27,000 characters on average and 40,000 at most. The first run
  stopped at 20 KiB.

The effect of each change was not measured on answers separately.

## How it was measured

- Every history was indexed as a project of its own.
- Claude Sonnet 5.6 saw only the question and its date and wrote one to five searches ([all of them](plans.jsonl)). The
  question and these searches went into one `memory_search` call with 50 hits.
- Claude Sonnet 5.6 answered from that reply alone, without tools, using the benchmark's own reading prompt.
- Claude Sonnet 5.6 also graded, using the benchmark's own grading prompts. When it did not say yes or no, it was asked
  again. The benchmark itself grades with GPT-4o, so scores graded that way may differ.
- `make.py` splits the questions into two halves, even by kind. Changes were tried on the 249 in the first half. The 251 in the
  other half were then run once, with nothing changed afterwards.

## What to keep in mind

- The first run covered all 500 questions, and its totals were known before the halves were made. The changes were worked
  out from the first half's wrong answers only.
- The benchmark is public, so Claude may know some of it from training. Its first searches guessed details that the question
  did not give, such as the scale of a model kit. The planner is now told not to guess any, but this cannot be ruled out. With
  the question as the only search, 427 of 441 marked messages in the first half are found, against 435 with the chosen ones.
- In all 13 wrong answers, every marked message had reached the reader. Some of these are open to argument: for the
  time from 19 January to 10 April the benchmark expects 15 weeks, and it is 11 and a half.
- Other projects used other models, limits and graders, so their scores are not a like-for-like comparison.
- A call with five or six searches took about 8 seconds, with three running at once. Searches have been made faster since.

Every question's result: [first run](2026-12-30.csv), [now](2026-12-30-b.csv).

## Repeat it

In this folder, put `longmemeval_s_cleaned.json` from the dataset as `s.json`, `src/evaluation/evaluate_qa.py` from its
repository, and the program with its libraries in `bin/`. The memory in use is not touched: everything goes to `home/`.
Delete `plans.jsonl` to have the searches written again.

```sh
python make.py                                            # chats as transcripts, with neutral names
AGENTMEMORY_HOME=$PWD/home bin/agentmemory sweep          # 11 minutes on an RTX 5070 Ti
python plan.py all                                        # 500 calls to Claude, about $4 at list prices
python find.py all 0 1 now plans.jsonl && python score.py now
python answer.py now all                                  # 1,000 calls to Claude, about $27
```
