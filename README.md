# BEACON

Code and experimental data for *When the Minority Is Right: BEACON for Behavior-Grounded Code Selection Beyond Consensus*. BEACON generates hybrid tests, clusters candidate programs by execution behavior, and independently judges distinguishing outputs against the task specification.

## Installation

Use Python 3.11.

```bash
python -m pip install -r requirements.txt
```

Set `API_KEY_GEN` to your API key and, if needed, `API_BASE_URL` to your OpenAI-compatible endpoint. Run in an isolated environment because the experiments execute generated programs.

## Experiments

```bash
python run.py --dataset lcb --difficulty hard --model gpt-5.2 --output-dir runs/gpt52-lcb-hard --baselines
```

| Dataset | Split | Difficulty (tasks) |
| --- | --- | --- |
| `lcb` | LiveCodeBench `release_v4` | `easy` (238), `medium` (279), `hard` (196) |
| `codecontest` | CodeContests `test` | `basic` (91), `advanced` (74) |

The main experiments use GPT-5.2, Claude Sonnet 4.6, Claude Sonnet 5, and DeepSeek V4.1 Flash (878 tasks per model). Each run uses the same backbone for candidate generation, LLM-based test generation, and independent judgment.

| Setting | Value |
| --- | --- |
| Candidate generation | K=10, temperature 1.0 |
| BEACON | 100 hybrid test inputs per task (target), filtering and deduplication, LF-2 evidence selection |
| CodeT / SRank | 100 test inputs per task per method (target) |
| Judge | Independent testcase judgment, default temperature 0.3 |
| Evaluation | Pass@1 on official tests; LCB: 6 s; CodeContests: 10 s, 256 MiB |

`--baselines` adds Zero-shot, CodeT, SRank, B4, S* (selection stage), and [ExPairT-LLM](https://github.com/TomYuviler/ExPairT-LLM), adapted to the shared candidate pool. Use `--candidates 50` for the GPT-5.2 experiments on LCB Hard and CodeContests Advanced; this setting includes Zero-shot, CodeT, SRank, and B4.

Use a separate output directory for each experiment configuration. Candidate programs are saved in `pool/candidates.json`, BEACON selections in `beacon/selected_codes.json`, and baseline results in `baselines/`, `b4/`, `sstar/`, and `expairt/` under that directory.

## Data and reproduction

Reproduce Tables I, II, III, VI, VII, VIII, and IX without an API key:

```bash
python reproduce_tables.py
```

| File | Contents |
| --- | --- |
| `data/task_results.jsonl` | Per-task selections, benchmark-correct candidate IDs, and cluster information where applicable; K=10 main experiments, Table VI ablations, and GPT-5.2 K=50 experiments. |
| `data/accuracy.csv` | Pass@1, correct counts, and task counts. |
| `data/candidates/*.zip` | 48,620 original ordered candidate programs across the four K=10 models and GPT-5.2 K=50. |

Candidate archives contain `<dataset>/<difficulty>/candidates.json`. Match records by model, dataset, difficulty, K, and `question_id`. Candidate IDs are 1-based positions in `code_list`. A `null` selection is incorrect; a discriminative task contains both correct and incorrect candidates. The offline script reconstructs the tables from the per-task records and checks them against `data/accuracy.csv`.
