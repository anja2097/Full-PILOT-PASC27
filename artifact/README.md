# Full-PILOT — Artifact for PASC27 Reproducibility Evaluation

**Paper**: *PILOT+: Hardware-Aware Multi-Stage Serial-to-HPC Code Optimization with a Mixture of LLMs*
**Venue**: PASC27 (Platform for Advanced Scientific Computing Conference)

---

## Quick Start

```bash
git clone https://github.com/anja2097/Full-PILOT-PASC27 Full-PILOT-PASC27 && cd Full-PILOT-PASC27
cp .env.example .env
# Edit .env: add your free OpenRouter API key (https://openrouter.ai/settings/keys)
chmod +x ./artifact/reproduce.sh
./artifact/reproduce.sh --init
# If uv was just installed, run "source ~/.bashrc" (or the file that --init names)
./artifact/reproduce.sh --quick
```

Reference runtime of `--quick` on an 8-core desktop CPU (one run each): about
26 minutes with the default free model, almost all of it waiting for the model,
and about 3 minutes with `gpt-oss-120b` (about 110 s of LLM inference). Response
times depend on the load of the provider.

> **`gpt-oss-120b` requires OpenRouter credits.** It is a paid model, so a free API
> key without credits only covers the default `--quick` run. Add credits at
> <https://openrouter.ai/settings/credits> before using `-m gpt-oss-120b` or
> `--full`.

---

## Modes (`reproduce.sh`)

Modes are **mutually exclusive**. There is no default mode — you must pass one flag.

| Mode | Purpose |
|------|---------|
| `--init` | One-time environment setup |
| `--quick` | GEMM benchmark, free model, pipeline without MPI |
| `--full` | 13 benchmarks, 7-stage pipeline with MPI |

### `--init`

```bash
./artifact/reproduce.sh --init
```

1. Checks that `uv` is installed. If it is missing, installs it with the official
   installer (`curl -LsSf https://astral.sh/uv/install.sh | sh`) and adds
   `~/.local/bin` to your shell rc file.
2. Ensures **Python 3.14** (`uv python install 3.14`).
3. Creates `.venv` with `uv venv --clear --python 3.14` and activates it.
4. Installs `requirements.txt`.
5. Pre-flight: platform, `g++` (installed through the system package manager if
   missing; may ask for `sudo`), `lscpu`, AVX2/AVX-512, Open MPI, benchmark
   directory (`test/`), and creates `.env` from `.env.example` if missing
   (warns if there is no API key yet).

### `--quick`

| Property | Value |
|----------|-------|
| Benchmark | `13_gemm` |
| Pipeline | `OptSerial-AVX-OptAVX-OpenMP-OptOpenMP` (5 stages, no MPI) |
| Translator, MoL agent, auditor | `nemotron-3-ultra` (free) |
| Verification | Checksum within relative tolerance 1e-6 |
| Timing | 1 warm-up + median of 11 runs |
| Cost | Zero |

`nemotron-3-ultra` is the default because it is the most capable model available
for free on OpenRouter (as of November 2026).

Requires a prior `--init` and an OpenRouter key. It runs on a single-socket
machine.

OpenRouter limits the rate and the daily number of requests to free models. A
quick run needs roughly 8–10 requests when nothing has to be fixed, and more
otherwise. A free model may also fail a stage that a stronger model solves; if
that happens, a low-cost paid model is an alternative (it requires OpenRouter
credits):

```bash
./artifact/reproduce.sh --quick -m gpt-oss-120b
```

The reference run with this command made 13 requests and cost USD 0.015.

### `--full`

```bash
./artifact/reproduce.sh --init   # if not already done
./artifact/reproduce.sh --full
```

`--full` requires OpenRouter credits: all its models are billed, including the
translator `gpt-oss-120b`.

| Property | Value |
|----------|-------|
| Benchmarks | All 13 in `test/` |
| Pipeline | `OptSerial-AVX-OptAVX-OpenMP-OptOpenMP-MPI-OptMPI` |
| Translator | `gpt-oss-120b` |
| MoL agents (N = 5) | `gpt-oss-120b`, `qwen3-coder`, `nemotron-3-super`, `deepseek-v4-flash`, `muse-spark-1.3` |
| Auditor | `sonnet-5` |
| Time limit | 3 h per benchmark (`BENCH_TIMEOUT`, in seconds) |
| Cost | Paid OpenRouter credits |
| Runtime | Many hours |

**Models.** All are accessed through OpenRouter with their default reasoning
configuration.

| Alias | OpenRouter ID | Role |
|-------|---------------|------|
| `gpt-oss-120b` | `openai/gpt-oss-120b` | Translation stages, MoL agent |
| `qwen3-coder` | `qwen/qwen3-coder` | MoL agent |
| `nemotron-3-super` | `nvidia/nemotron-3-super-120b-a12b` | MoL agent |
| `deepseek-v4-flash` | `deepseek/deepseek-v4.1-flash` (DeepSeek-V4.1-Flash) | MoL agent |
| `muse-spark-1.3` | `meta/muse-spark-1.3` | MoL agent |
| `sonnet-5` | `anthropic/claude-sonnet-5` | Auditor |

**Execution setup.** Every stage is measured with one fixed launch:

| Stages | Launch |
|--------|--------|
| OpenMP | One node, one thread per hardware thread (64 on the reference nodes), `OMP_PLACES=threads`, `OMP_PROC_BIND=close` |
| MPI | One MPI process per socket of each node, each with one OpenMP thread per hardware thread of its socket (32 on the reference nodes), same placement |

Thread counts are read from `lscpu`.

**MPI requirements.** Open MPI (tested target: 4.1.1, `--mca pml ucx`). The
script launches one MPI process on each socket of each node. The nodes are those
of the Slurm allocation (one node outside Slurm), and all of them are assumed to
have the same topology as the one running the script.

Without Open MPI, run the full benchmark set without the MPI stages:

```bash
./artifact/reproduce.sh --full -P OptSerial-AVX-OptAVX-OpenMP-OptOpenMP
```

On a Slurm cluster, submit the script as a job, so that the OpenMP stages run on
a compute node of the allocation and not on the login node:

```bash
sbatch --nodes=2 --exclusive --wrap "./artifact/reproduce.sh --full"
```

The paper uses two nodes; change `--nodes` to use a different number.

### Options for `--quick` / `--full`

| Option | Meaning |
|--------|---------|
| `-m MODEL` | Translator model (in `--quick`, also the default agent and auditor) |
| `-P PIPELINE` | Pipeline directory under `prompts/pipelines/` |
| `--mol-models "A B C"` | MoL agent models |
| `--audit-model MODEL` | Auditor model |
| `--benchmarks-dir DIR` | Serial benchmarks directory (default: `test/`). The mode's file names are looked up there |

`MODEL` is a project alias (`python main.py --list-models`).

---

## System Requirements

| Component | Requirement |
|-----------|-------------|
| OS | Linux |
| Python | **3.14** (provisioned by `--init` through `uv`) |
| C++ | `g++` with OpenMP (gcc 10+) |
| CPU | x86-64 with AVX2 or AVX-512 |
| Tools | `curl`, `lscpu`, `timeout` |
| Internet | Required for the LLM API calls |
| MPI (`--full`) | Open MPI (`mpicxx`, `mpirun`) |

---

## Interpreting Results

Results live under `artifact/results/<mode>_<timestamp>/`:

```text
<benchmark>.log            # complete console output of one pipeline run
generated/<benchmark>/     # serial copy + the source produced by every stage
summary.csv                # one row per benchmark
stages.csv                 # one row per benchmark and stage
```

The files in `test/` are never modified.

### `summary.csv` columns

| Column | Description |
|--------|-------------|
| `benchmark`, `pipeline`, `model` | Run identification (`model` is the translator) |
| `status` | `ok`, `verify_fail`, `stage_fail`, `timeout` or `error` |
| `completed` | Every stage finished and the final check ran |
| `verified` | Final output matches the serial reference |
| `failed_stage` | Stage that exhausted its fix attempts |
| `opt_stages_accepted` / `opt_stages_run` | MoL stages whose variant was accepted |
| `speedup_kernel` | Final speedup from the program's own timer |
| `speedup_wall` | Final speedup of the whole process (startup and initialisation included) |
| `cost_usd`, `cost_is_partial` | LLM cost reported by OpenRouter |

### `stages.csv` columns

| Column | Description |
|--------|-------------|
| `stage` | Pipeline stage |
| `accepted` | `False` when an `Opt*` stage kept its input |
| `iterations` | LLM iterations of a translation stage (empty for `Opt*`) |
| `kernel_ms`, `process_ms` | Median times |
| `speedup_vs_serial`, `speedup_vs_previous` | Kernel speedups (process time if the program prints none) |

### What to expect

- **`n.d.`** in an `Opt*` stage is a normal outcome: no variant improved the
  input by at least 3 % and passed the auditor, so the input was kept.
- A translation stage can be slower than the previous one (speedup below 1).
- Generated code and speedups differ between runs: the models are not
  deterministic and timings depend on the hardware.
- A run is functional when pipelines complete and verify. `reproduce.sh` exits
  with a non-zero status if no pipeline completes.
- The final speedup is measured again on the final binary, so it can differ
  slightly from the last stage column.

Parse an existing results directory again with:

```bash
.venv/bin/python artifact/parse_results.py artifact/results/<mode>_<timestamp>
```

---

## Reference output

[`expected_output/quick_example.log`](expected_output/quick_example.log) is the
complete output of a real `./artifact/reproduce.sh --quick -m gpt-oss-120b` run.
Its kernel speedups over the serial version were:

| OptSerial | AVX | OptAVX | OpenMP | OptOpenMP | Final |
|-----------|-----|--------|--------|-----------|-------|
| 1.03 | 2.46 | 14.92 | 25.65 | n.d. | 23.02 |

The translation stages needed fixes, all visible in the log: one compilation fix
and two execution fixes (checksum outside tolerance) in `AVX`, and one
compilation fix in `OpenMP`.

---

## Troubleshooting

| Symptom | Cause / action |
|---------|----------------|
| `OPENROUTER_API_KEY is not set` | Add the key to `.env` |
| `API: ... (code 429)` | Rate or daily limit; wait or use a paid model |
| `API: ... (code 402)` | Not enough OpenRouter credits for a paid model |
| `Could not compile after 5 iterations` | The model did not solve that stage; run again or change model |
| `needs Open MPI` | Install or load Open MPI, or use the pipeline without MPI |
| `uv: command not found` after `--init` | `source` the rc file that `--init` printed |
