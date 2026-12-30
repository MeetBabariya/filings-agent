# Filings agent

A small open model (Qwen3, 1.7B parameters) that answers questions from companies' annual reports. It searches the report, takes the right figures and calculates the answer. If the report does not give the figure, it says so.

**Final test on 45 companies the model had never seen: 286 of 300 standard questions correct, up from 64 before training.** On 100 everyday questions it went from 19 to 91.

**[Open the demo](https://meetbabariya.github.io/filings-agent/)**: all 400 test questions with every step the model took, including its mistakes.

![Demo page showing a question, the search result and the calculation](docs/screenshot.png)

## Results

Both models had the same tools, instructions and questions. The only difference is the training.

| Standard questions | Untrained | Trained |
|---|---|---|
| Single figure | 5 of 60 | 58 of 60 |
| Percentage change | 1 of 60 | 55 of 60 |
| Ratio, such as return on assets | 11 of 60 | 58 of 60 |
| Comparison of two companies | 13 of 60 | 55 of 60 |
| Not in the reports | 34 of 60 | 60 of 60 |
| **All** | **64 of 300** | **286 of 300** |

| Everyday questions | Untrained | Trained |
|---|---|---|
| Single figure | 3 of 18 | 16 of 18 |
| Growth in percent | 0 of 14 | 13 of 14 |
| Difference in dollars | 1 of 13 | 13 of 13 |
| Other calculations, such as free cash flow | 4 of 19 | 15 of 19 |
| Two or three companies compared | 4 of 14 | 13 of 14 |
| Best or worst year | 0 of 10 | 10 of 10 |
| Not in the reports | 7 of 12 | 11 of 12 |
| **All** | **19 of 100** | **91 of 100** |

The trained model missed 23 of 400 questions: 16 wrong answers, 6 replies of "not available" although the figure was there, and 1 without an answer.

## How it works

```
Question → model → search_report(company, words) → 3 passages from that report
             ↑                                          │
             └──────────── repeat, up to 8 turns ───────┘
           model → calculator(expression) → ANSWER: ...
```

- **Search:** keyword search (BM25) inside one company's report. Tables keep their title and header row, and the main financial statements get extra weight.
- **Calculator:** plain arithmetic, so the model does not calculate in its head.
- **Agent loop:** written by hand in [`src/agent.py`](src/agent.py). The same code runs in training and in testing.

## Training

- **Data:** 210 US companies with a 10-K filed in 2026, split by company into 140 for training, 25 for development and 45 for the final test.
- **Examples:** 3,930 worked examples built by code from the training companies. Each one searches with the real tool, reads the figure from a real passage and ends with an answer that is checked against the company's SEC data.
- **Method:** LoRA fine-tuning (rank 16, 2 epochs) in about 5 hours on two free Kaggle T4 GPUs. No reinforcement learning.

| On the 25 development companies | 150 standard questions | 100 everyday questions |
|---|---|---|
| Untrained | 26 | 12 |
| First training, standard wording only | 135 | 56 |
| Same model, better search | 134 | 54 |
| Second training, everyday wording added | 140 | 88 |

The first training worked on questions worded like its examples, but much less on everyday wording. Better search alone did not help. More varied examples did.

## How the test was kept fair

- The 45 test companies were not used for training or for any decision.
- Model, code and questions were frozen before the test. Their fingerprints are in [`results/final/frozen.txt`](results/final/frozen.txt).
- The test ran once, and nothing was changed afterwards.
- Correct answers come from the figures companies report to the SEC as structured data (XBRL).

## Limits

- The standard questions use the same templates as part of the training examples. They show that the method carries over to new companies, not to any question.
- The everyday questions are worded differently, but cover the same kinds of calculation. Each figure they need can be found with the search tool, so failures of the search itself count less here.
- Only figures from US annual reports are covered. Questions about risks or strategy were not tested.
- It still makes mistakes. Asked for O'Reilly's sales in Japan, it gave the total sales instead of saying that the report has no such figure.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/select_filings.py && python src/build_corpus.py   # download reports and SEC figures
python src/make_questions.py                                 # standard questions
python src/make_training.py && python src/make_training_natural.py
python -m pytest tests
```

Training and testing run on Kaggle GPUs with the scripts in [`kaggle/`](kaggle). `kaggle/lora2` trains the model, `kaggle/final` runs the final test. The trained weights are not in this repository.

| Folder | Content |
|---|---|
| `src/` | data, questions, training examples, tools, agent loop, marking |
| `kaggle/` | training and test scripts |
| `data/` | questions, company list and split |
| `docs/` | demo page with the recorded test |
| `results/final/` | scores, all misses and fingerprints |

## Sources

Report text: [KL3M EDGAR 10-K](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-10-k) (CC BY 4.0), cut into passages. Figures: SEC XBRL data. Base model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). Not affiliated with the SEC or the companies. Not investment advice.

Built by [Meet Babariya](https://meetbabariya.github.io).
