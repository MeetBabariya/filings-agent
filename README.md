# Filings agent (work in progress)

A small open model that answers questions about companies from their 2026 annual reports, using a search tool and a calculator.
The goal is to measure what each step adds: tools, fine-tuning, then reinforcement learning.

## Data
- 210 US companies, one 10-K each, all filed in 2026, so the figures are newer than the models' training data.
- Report text: [KL3M EDGAR 10-K](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-10-k) (CC BY 4.0). Figures: SEC XBRL API.
- Text and figures are joined on the SEC accession number. A figure is used only if a matching table row in the same report prints it.

## Questions
Five types: single figure, percentage change, ratio, comparison of two companies, and questions with no answer in the reports.
Companies are split 140 / 25 / 45 into training, validation and test, and no company appears in two splits. The test set stays unused until the end.

## Run
```
python src/select_filings.py && python src/build_corpus.py && python src/make_questions.py
python -m pytest tests && python src/check_search.py val
```
