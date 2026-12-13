# Full-PILOT — Serial-to-Hybrid-Parallel Translation and Optimization with LLMs

Automatic translator from **serial** C/C++ to **parallel** implementations using
LLMs through [OpenRouter](https://openrouter.ai/). Multi-stage pipelines chain
paradigms (AVX, OpenMP, MPI) and interleave `Opt*` stages solved with a **Mix of
LLMs (MoL)**: several agents propose variants, and one is accepted only if it is
correct, improves the previous stage by at least 3 % and is approved by an
auditor model.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/deps-requests%20%7C%20pydantic-green)
![PASC27](https://img.shields.io/badge/PASC27-artifact-orange)

**Paper**: *PILOT+: Hardware-Aware Multi-Stage Serial-to-HPC Code Optimization with a Mixture of LLMs* (PASC27)

---

## Quick start

```bash
git clone https://github.com/anja2097/Full-PILOT-PASC27 Full-PILOT-PASC27 && cd Full-PILOT-PASC27
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY (see section below)
chmod +x ./artifact/reproduce.sh
./artifact/reproduce.sh --init
# If uv was just installed, run "source ~/.bashrc" (or the file that --init names)
./artifact/reproduce.sh --quick
```

See [`artifact/README.md`](artifact/README.md) for the full reproducibility guide
(`--init` / `--quick` / `--full`).

---

## Obtaining a Free API Key

1. Create a free account at <https://openrouter.ai/>.
2. Open <https://openrouter.ai/settings/keys> and create a key.
3. Paste it into `.env`:
   ```
   OPENROUTER_API_KEY=sk-or-v1-<your-key>
   ```

By default, `--quick` uses `nemotron-3-ultra`
(`nvidia/nemotron-3-ultra-550b-a55b:free`) because it is the most capable model
available for free on OpenRouter (as of November 2026).

**`gpt-oss-120b` requires OpenRouter credits.** It is a paid model: add credits at
<https://openrouter.ai/settings/credits> before using it. This applies to `--full`
(all its models are billed), to `--quick -m gpt-oss-120b`, and to `main.py` runs
without `-m`, since it is the default model.

---

## Demo (single file)

Pipeline on one benchmark (the stage outputs are written next to the input, so
work on a copy):

```bash
mkdir -p logs/demo && cp test/13_gemm.cpp logs/demo/
uv run main.py logs/demo/13_gemm.cpp \
  --pipeline OptSerial-AVX-OptAVX-OpenMP-OptOpenMP \
  -m nemotron-3-ultra \
  --mol-models nemotron-3-ultra \
  --mol-audit-model nemotron-3-ultra \
  --metrics
```

Single backend:

```bash
uv run main.py logs/demo/13_gemm.cpp -b OpenMP -m nemotron-3-ultra
```

---

## Pipelines

| Pipeline | MoL stages | Needs MPI |
|----------|------------|-----------|
| `OptSerial-AVX-OptAVX-OpenMP-OptOpenMP-MPI-OptMPI` | Yes | Yes |
| `OptSerial-AVX-OptAVX-OpenMP-OptOpenMP` | Yes | No |

The directory name under `prompts/pipelines/` is the order of the stages.

### Flow of an `Opt*` pipeline

1. Compile and time the serial program (1 warm-up + median of 11 runs) and record
   its checksum.
2. **Translation stage**: translate, compile, fix compilation and execution errors
   (up to 5 iterations), verify the checksum and audit the translation.
3. **`Opt*` stage**: MoL agents generate variants in parallel; each one is
   compiled, fixed, verified and timed sequentially. The fastest variant that
   gains at least 3 % and passes the audit is kept; otherwise the input is kept.
4. Print the timing evolution of the whole pipeline.

The accumulated paradigm profile selects the toolchain: once a stage introduces
MPI, later stages are compiled with `mpicc`/`mpicxx` and launched with `mpirun`.

Pipeline stages are measured with one fixed launch:

- **OpenMP**: one node, one thread per hardware thread, `OMP_PLACES=threads`,
  `OMP_PROC_BIND=close`.
- **MPI**: one MPI process per socket of each node, each with one thread per
  hardware thread of its socket. It needs Open MPI (target: 4.1.1). The nodes
  are those of the Slurm allocation (one node outside Slurm).

---

## Requirements

| Component | Requirement |
|-----------|-------------|
| Python | **3.14** (installed by `./artifact/reproduce.sh --init` through `uv`) |
| Package manager | [`uv`](https://github.com/astral-sh/uv) (installed by `--init` if missing) |
| C++ (serial, AVX, OpenMP) | `g++` with OpenMP (gcc 10+), x86-64 with AVX2 or AVX-512 |
| MPI pipelines | Open MPI (`mpicxx`, `mpirun`) |
| Single MPI backend (optional) | MPICH: it is launched with MPICH-style `mpirun` options |
| Go (optional) | Go toolchain (`go build`) |
| Google Highway (optional) | `g++` + `libhwy` |
| API | OpenRouter key |

Python packages (`requirements.txt`): `requests>=2.31.0`, `pydantic>=2`.

---

## Configuration (`.env`)

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | Yes (except with `--hf`) | OpenRouter API key |
| `HF_API_KEY` | With `--hf` | Hugging Face token (single-backend mode only) |
| `MPI_PROCS` | No | Ranks of the single MPI backend (default `4`); pipelines ignore it |

Constants in `translator/config/settings.py`:

- `MAX_RETRIES = 5`
- `BENCHMARK_RUNS = 11`
- `EXECUTION_TIMEOUT_SECONDS = 300`
- `CHECKSUM_RTOL = 1e-6`
- `MOL_MIN_IMPROVEMENT = 0.03`
- `MOL_FIX_ATTEMPTS = 3`
- `DEFAULT_MODEL = "gpt-oss-120b"`
- `DEFAULT_BACKEND_NAME = "OpenMP"`

---

## Usage

```bash
uv run main.py file.cpp                                   # OpenMP + gpt-oss-120b
uv run main.py file.cpp -b AVX -m sonnet-5
uv run main.py file.cpp --pipeline OptSerial-AVX-OptAVX-OpenMP-OptOpenMP -m gpt-oss-120b

uv run main.py file.cpp \
  --pipeline OptSerial-AVX-OptAVX-OpenMP-OptOpenMP-MPI-OptMPI \
  -m gpt-oss-120b \
  --mol-models gpt-oss-120b qwen3-coder nemotron-3-super deepseek-v4-flash muse-spark-1.3 \
  --mol-audit-model sonnet-5 \
  --metrics

uv run main.py --list-backends
uv run main.py --list-pipelines
uv run main.py --list-models
```

Pass `--mol-models` explicitly: the built-in default list contains the short name
`deepseek-v4-flash`, which is only translated to a full model ID when it is given
on the command line.

The availability of models changes over time. In November 2026 the free variants
behind the aliases `nemotron-3-nano` and `kimi-k2.6` were no longer listed by
OpenRouter.

| Flag | Description |
|------|-------------|
| `-b`, `--backend` | Single backend (incompatible with `--pipeline`) |
| `--pipeline` | Multi-stage pipeline |
| `-m`, `--model` | Translator model (alias or known ID) |
| `--mol-models`, `--mol-audit-model` | MoL agents and auditor (pipelines) |
| `--compare` / `--no-compare` | Correctness verification (on by default) |
| `--rtol` | Checksum tolerance (default `1e-6`) |
| `--flags` | Extra compiler flags |
| `--thinking`, `--thinking-effort` | Extended reasoning |
| `--model-provider` | Force an OpenRouter provider |
| `--metrics` | Tokens, inference time and cost |
| `--debug` | Dump API requests and responses; keep MoL variants |
| `--hf` | Hugging Face API (single-backend mode only) |

Program stdout format expected by the parser:

```text
Execution time line:  Tiempo de ejecucion <text>: X.XX ms
Checksum line:        Checksum: X.XXXXXX
```

---

## Project layout

```text
Full-PILOT-PASC27/
├── main.py                     # CLI entry point
├── requirements.txt
├── .env.example
├── test/                       # 13 serial benchmarks
├── artifact/
│   ├── README.md               # Reviewer guide
│   ├── reproduce.sh            # --init / --quick / --full
│   ├── parse_results.py        # Logs → CSV / tables
│   ├── expected_output/        # Reference quick-mode log
│   └── results/                # Generated run logs (gitignored)
├── prompts/
│   ├── backends/               # AVX, GHighway, Go, MPI, OpenMP, Vectorize
│   └── pipelines/              # Per-pipeline, per-stage prompts
└── translator/
    ├── cli/main.py
    ├── config/                 # settings.py, env.py
    ├── domain/                 # backend.py, pipeline.py
    ├── registry.py             # Backend and pipeline discovery
    ├── services/               # translate, stage_runner, pipeline_runner, mol_runner, metrics
    └── infrastructure/
        ├── hardware.py         # lscpu and MPI launch
        ├── llm/                # client, code_extractor, models
        ├── compilation/        # Toolchains per backend
        └── execution/          # process, output_parser, benchmark
```

## Benchmarks

| File | Kernel |
|------|--------|
| `01_stream_triad.cpp` | STREAM triad |
| `02_spmv_csr.cpp` | Sparse matrix–vector product (CSR) |
| `03_jacobi2d.cpp` | 2D Jacobi stencil |
| `04_histogram.cpp` | Histogram |
| `05_transpose.cpp` | Matrix transpose |
| `06_ema_scan.cpp` | Exponential moving average filter |
| `07_nbody.cpp` | N-body simulation |
| `08_black_scholes.cpp` | Black–Scholes pricing |
| `09_polynomial.cpp` | Polynomial evaluation |
| `10_conv2d.cpp` | 2D convolution |
| `11_kde_triangular.cpp` | Kernel density estimation |
| `12_floyd_warshall.cpp` | All-pairs shortest paths |
| `13_gemm.cpp` | Dense matrix multiplication |

---

## License

MIT — see [LICENSE](LICENSE).
