# LongMemEval-S

Run on 2026-12-30 with version 0.1.0, on Windows with an NVIDIA card. [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval)
(cleaned release) has 500 questions, each with its own history of about 48 chats: 23,867 chats and 246,738 messages.

| Measure | Score |
|---|---:|
| Right answers | **462 of 500 (92.4%)** |
| A right chat among the first five found | **98.8%** |
| Every right chat among the first five | 93.0% |
| Every right chat among the first ten | 98.2% |
| Marked messages among the 50 hits | 877 of 896 |
| Marked messages that reached the reader | 833 of 896 |

| Kind of question | Right |
|---|---:|
| Facts about the user | 70 of 70 |
| Earlier assistant replies | 54 of 56 |
| Preferences | 24 of 30 |
| Updated facts | 74 of 78 |
| Dates and elapsed time | 122 of 133 |
| Combining several chats | 118 of 133 |
| Should say it does not know (included above) | 27 of 30 |

When every marked message reached the reader, 424 of 439 answers were right. When one or more were missing, 19 of 40 were.

## How it was measured

- Every history was indexed as a project of its own, and each question was asked once, as written, with `memory_search`
  limited to that project and 50 hits. The default is 15 hits, which can change the order a little.
- Hits were given to the reader in full, best first, until 20 KiB were used, then sorted by date. Hits that no longer fitted
  were left out. An agent in use can search again and open more, so this is one search, not a whole session.
- Claude Sonnet 5.6 answered, without tools, using the benchmark's own reading prompt.
- Claude Sonnet 5.6 also graded, using the benchmark's own grading prompts. The benchmark itself grades with GPT-4o, so
  scores graded that way may differ.
- One run, nothing tuned on these questions. By chance alone the score could be about 90% to 94%.
- Other projects used other models, limits and graders, so their scores are not a like-for-like comparison.

[Every question's result](2026-12-30.csv).

## Repeat it

In this folder, put `longmemeval_s_cleaned.json` from the dataset as `s.json`, `src/evaluation/evaluate_qa.py` from its
repository, and the program with its libraries in `bin/`. The memory in use is not touched: everything goes to `home/`.

```sh
python make.py                                            # chats as transcripts, with neutral names
AGENTMEMORY_HOME=$PWD/home bin/agentmemory sweep          # 14 minutes on an RTX 5070 Ti
python recall.py 0 1 && python score.py                   # no AI calls
python answer.py                                          # 1,000 calls to Claude, about $22 at list prices
```
