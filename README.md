# Which customers will order again next month?

A wholesale shop wants to know which past customers will order again next month, so the sales team can call the right people.

<!-- ttrp-story 1138202ec0a9 -->

## My story

### Build the repeat-purchase dataset from the order export

The shop's sales team calls past customers every month, but they choose whom to call from memory. I took the raw order export, kept each order's latest status, and built one clean row per customer and month. Every later step works from this one table.

### Split by time and set a baseline

I split the months in time order: older months to learn from, one month to choose with, and the last month sealed for one final test. I set a baseline that gives every customer the same chance. Any model now has to beat it.

### Try a decision tree and choose a model

I trained a decision tree and checked whether its chances were honest, month by month. I compared it with the baseline on the validation month and wrote down which one to keep and why.

### Score next month's customers with a batch job

I saved the chosen model and wrote a batch job that scores every customer for the coming month. It runs with one command and gives the same file every time. This was my first deployment step: the model now does real work outside a notebook.

### Make training repeatable

I made training repeatable: one command trains the model, saves it, and writes a run record with the data, the settings and the scores. Training twice gives the same model, so anyone can check my work.

### Serve the scores over HTTP

I put the model behind a small web service. It has a health check, answers score requests in JSON, and rejects bad requests with a clear message. Its answers match the batch file exactly.

### Test once and write the model card

At the end, I froze the chosen model and scored it once on the sealed last month. I wrote a model card: what it is for, what data it uses, how well it did, where it can go wrong, and how to run the service.

## What I built

| Backlog | Branch | Commit |
| --- | --- | --- |
| Build the repeat-purchase dataset from the order export | `main` | [bb832da](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/bb832daef78d54a18a84aca17e52b91bc6c8f957) |
| Split by time and set a baseline | `e2e-time-split` | [5b38c8e](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/5b38c8eb487e70b35623ff3dc37ae3ccb0f82f3d) |
| Try a decision tree and choose a model | `e2e-model-tree` | [a72c8b6](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/a72c8b6b44437162c6fd5160facd63eea239a08c) |
| Score next month's customers with a batch job | `e2e-batch-reviewed` | [df2f5de](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/df2f5de1481f065d0ec9b8356862c440dfb7e2cc) |
| Make training repeatable | `e2e-repeatable` | [a6fa564](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/a6fa5647563b21cd39c7ad1ab7b1b8647727df6c) |
| Serve the scores over HTTP | `e2e-service-reviewed` | [52efa9c](https://github.com/sidharthsamanta/ttrp-e2e-s3/commit/52efa9c9ca3e449a6cdc1f3ff313f701bd3b78b8) |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python .ttrp/make_data.py
make data split baseline train score test
make serve                       # then open http://127.0.0.1:8000/health
```

---
Made during a TTRP Tech Residency. My data came from my own seed (8), so my numbers are my own.

