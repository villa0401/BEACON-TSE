# BEACON

Code for *When the Minority Is Right: BEACON for Behavior-Grounded Code Selection Beyond Consensus*. BEACON generates hybrid tests, clusters candidate programs by their execution behavior, and independently judges distinguishing outputs against the task specification.

## Installation

Set up Python 3.11 and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `API_KEY_GEN` to your model API key. Set `API_BASE_URL` if your provider uses a custom OpenAI-compatible endpoint. Use the model ID recognized by that endpoint. Run the experiments in an isolated environment because they execute generated Python programs and test generators.

## Run

```bash
python run.py --dataset lcb --difficulty hard --model gpt-5.2 --output-dir runs/gpt52-lcb-hard --baselines
```

`--baselines` adds Zero-shot, CodeT, SRank, B4, S* (selection stage), and ExPairT-LLM. All methods in a run use the same `pool/candidates.json`. Results are saved under the output directory, with BEACON selections in `beacon/selected_codes.json` and baseline selections under `baselines/`, `b4/`, `sstar/`, and `expairt/`.

Use a separate output directory when changing the model, candidate pool, test inputs, or experiment settings. Checkpoints support resuming the same run; they are not designed to detect edited input files. The archived results and candidate pools are unchanged.

The ExPairT-LLM implementation adapts the original method to this project's fixed candidate pools and program interfaces. [Original ExPairT-LLM repository](https://github.com/TomYuviler/ExPairT-LLM)

| `--dataset` | Benchmark split | `--difficulty` and task counts |
| --- | --- | --- |
| `lcb` | LiveCodeBench `release_v4` | `easy` (238), `medium` (279), `hard` (196) |
| `codecontest` | CodeContests `test` | `basic` (91), `advanced` (74) |

## Paper settings

The main experiment uses GPT-5.2, Claude Sonnet 4.6, Claude Sonnet 5, and DeepSeek V4.1 Flash, with 878 tasks per backbone. Each run uses one backbone for candidate generation, LLM-based test generation, and independent evidence judgment.

| Setting | Value |
| --- | --- |
| Candidate pool | 10 candidates per task, generation temperature 1.0 |
| BEACON test target | 100 inputs per task across both test sources, with filtering and deduplication |
| CodeT and SRank test target | 100 generated inputs per task for each method |
| BEACON judgment | Two length-first greedy passes (LF-2), independent testcase judgment, default temperature 0.3 |
| Benchmark evaluation | Pass@1 on the official tests, with a 6-second timeout for LiveCodeBench and a 10-second timeout and 256 MiB memory limit for CodeContests |

Use `--candidates 50` for the GPT-5.2 larger-pool setting on LiveCodeBench Hard and CodeContests Advanced, with a separate output directory. In this setting, `--baselines` runs CodeT, SRank, and B4 alongside the Zero-shot reference.

## Data and offline reproduction

Use the archived results to reproduce Tables I, II, III, VI, VII, VIII, and IX without an API key.

```bash
python reproduce_tables.py
```

`data/task_results.jsonl` contains K=10 main results for all four backbones, the Table VI ablations for GPT-5.2 and Claude Sonnet 4.6, and the GPT-5.2 K=50 comparison. Each row identifies the task and experiment and gives the selected and benchmark-correct candidate IDs. Where used in the analysis, rows also include observed clusters, representative IDs, unclustered IDs, and a failure category or cluster status. Candidate IDs are 1-based. A `null` selection counts as incorrect. A task is discriminative if its pool contains both correct and incorrect candidates.

`data/accuracy.csv` summarizes Pass@1 as a percentage, with correct and total task counts. The offline script checks this summary against the per-task records and prints the reconstructed tables as JSON.

## Frozen candidate pools

The [candidate archives](data/candidates/) contain the original ordered candidate programs for all four K=10 backbone experiments and the GPT-5.2 K=50 experiment (48,620 candidates in total). Each ZIP is organized as `<dataset>/<difficulty>/candidates.json`. Match records to `data/task_results.jsonl` by model, dataset, difficulty, K, and question_id. Candidate IDs are 1-based positions in each record’s `code_list`; preserve their order. The archives retain the original JSON format and can be extracted with a standard ZIP utility. They allow inspection of the fixed candidate pools without regenerating programs through an API.
