#!/usr/bin/env bash
# =============================================================================
# Full-PILOT — PASC27 Artifact Reproduction Script
# =============================================================================
# Usage:
#   ./artifact/reproduce.sh --init
#   ./artifact/reproduce.sh --quick | --full [-m MODEL] [-P PIPELINE]
#                           [--mol-models "M1 M2 ..."] [--audit-model MODEL]
#                           [--benchmarks-dir DIR]
#
# Modes (mutually exclusive):
#   --init   Install uv (if needed), create .venv, install requirements, then pre-flight checks
#   --quick  GEMM benchmark only, 1 free model, pipeline without MPI — zero cost
#   --full   13 benchmarks, 7-stage pipeline with MPI; needs paid API credits
#
# Typical workflow:
#   ./artifact/reproduce.sh --init
#   ./artifact/reproduce.sh --quick
# =============================================================================

set -uo pipefail

# ── Locate repository root ────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Colour helpers (disabled when stdout is not a TTY) ────────────────────────
if [ -t 1 ]; then
    RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
    CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'
else
    RED=''; GREEN=''; YELLOW=''; CYAN=''; BOLD=''; RESET=''
fi

ok()   { printf "%b[OK]%b  %s\n"   "${GREEN}"  "${RESET}" "$*"; }
fail() { printf "%b[FAIL]%b %s\n"  "${RED}"    "${RESET}" "$*"; }
warn() { printf "%b[WARN]%b %s\n"  "${YELLOW}" "${RESET}" "$*"; }
info() { printf "%b[INFO]%b %s\n"  "${CYAN}"   "${RESET}" "$*"; }
step() { printf "\n%b==> %s%b\n"   "${BOLD}"   "$*"  "${RESET}"; }

# Set by setup_python_env / persist_uv_path when uv is freshly installed
UV_JUST_INSTALLED=0
UV_SHELL_RC=""

# ── Defaults ──────────────────────────────────────────────────────────────────
MODE=""
OVERRIDE_MODEL=""
OVERRIDE_PIPELINE=""
OVERRIDE_MOL_MODELS=""
OVERRIDE_AUDIT_MODEL=""
BENCHMARKS_DIR="${REPO_ROOT}/test"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-10800}"   # wall-clock cap per benchmark (3 h)
RUN_CMD=""
RESULTS_DIR=""

# ── Canonical list of 13 serial benchmarks (explicit to avoid translated variants) ──
SERIAL_BENCHMARKS=(
    "01_stream_triad.cpp"
    "02_spmv_csr.cpp"
    "03_jacobi2d.cpp"
    "04_histogram.cpp"
    "05_transpose.cpp"
    "06_ema_scan.cpp"
    "07_nbody.cpp"
    "08_black_scholes.cpp"
    "09_polynomial.cpp"
    "10_conv2d.cpp"
    "11_kde_triangular.cpp"
    "12_floyd_warshall.cpp"
    "13_gemm.cpp"
)

# Quick mode: the GEMM benchmark only, one free model for every role, and the
# pipeline without MPI so that it also runs on single-socket machines.
QUICK_BENCHMARKS=(
    "13_gemm.cpp"
)
QUICK_MODEL="nemotron-3-ultra"
QUICK_PIPELINE="OptSerial-AVX-OptAVX-OpenMP-OptOpenMP"

# Full mode: 7-stage pipeline, five MoL agents and a separate auditor. All models
# run with their default reasoning configuration (--thinking is not passed).
FULL_MODEL="gpt-oss-120b"
FULL_PIPELINE="OptSerial-AVX-OptAVX-OpenMP-OptOpenMP-MPI-OptMPI"
FULL_MOL_MODELS="gpt-oss-120b qwen3-coder nemotron-3-super deepseek-v4-flash muse-spark-1.3"
FULL_AUDIT_MODEL="sonnet-5"

# ── Argument parsing ──────────────────────────────────────────────────────────
usage() {
    printf "%bFull-PILOT PASC27 Artifact — reproduce.sh%b\n" "${BOLD}" "${RESET}"
    cat <<EOF

Usage: $0 --init | --quick | --full [OPTIONS]

Modes (mutually exclusive):
  --init           Install uv if needed, create .venv, install deps, then run pre-flight checks
  --quick          Run the GEMM benchmark with a free model (no MPI; zero cost)
  --full           Run all 13 benchmarks through the 7-stage pipeline (hours; paid models)

Options (for --quick / --full):
  -m MODEL              Model for the translation stages. In --quick it is also the
                        default MoL agent and auditor
  -P PIPELINE           Pipeline name (a directory under prompts/pipelines/)
  --mol-models "A B"    MoL agent models, space-separated inside one quoted string
  --audit-model MODEL   Auditor model
  --benchmarks-dir DIR  Path to directory containing serial .cpp benchmarks
                        (default: \${REPO_ROOT}/test)
  --help                Show this message and exit

Environment:
  BENCH_TIMEOUT         Wall-clock limit per benchmark in seconds (default: 10800)

Free-tier model with a project alias (no credit card required):
  nemotron-3-ultra

Examples:
  # 1) One-time setup
  ./artifact/reproduce.sh --init

  # 2) Quick evaluation — zero cost
  ./artifact/reproduce.sh --quick

  # Quick with a low-cost paid model
  ./artifact/reproduce.sh --quick -m gpt-oss-120b

  # Full reproduction — requires API credits and two dual-socket nodes
  ./artifact/reproduce.sh --full

  # Full benchmark set on one node (no MPI stages)
  ./artifact/reproduce.sh --full -P OptSerial-AVX-OptAVX-OpenMP-OptOpenMP
EOF
}

need_value() {
    if [[ $# -lt 2 || -z "$2" ]]; then
        fail "Option $1 requires a value"
        exit 1
    fi
}

set_mode() {
    if [[ -n "${MODE}" && "${MODE}" != "$1" ]]; then
        fail "Modes are mutually exclusive: --${MODE} and --$1"
        exit 1
    fi
    MODE="$1"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --init)   set_mode "init";  shift ;;
        --quick)  set_mode "quick"; shift ;;
        --full)   set_mode "full";  shift ;;
        -m)               need_value "$@"; OVERRIDE_MODEL="$2";       shift 2 ;;
        -P|--pipeline)    need_value "$@"; OVERRIDE_PIPELINE="$2";    shift 2 ;;
        --mol-models)     need_value "$@"; OVERRIDE_MOL_MODELS="$2";  shift 2 ;;
        --audit-model)    need_value "$@"; OVERRIDE_AUDIT_MODEL="$2"; shift 2 ;;
        --benchmarks-dir) need_value "$@"; BENCHMARKS_DIR="$2";       shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unknown argument: $1"; usage; exit 1 ;;
    esac
done

if [[ -z "${MODE}" ]]; then
    fail "Please specify a mode: --init, --quick, or --full"
    usage
    exit 1
fi

# ── Resolve the run configuration (mode defaults + overrides) ─────────────────
if [[ "${MODE}" == "full" ]]; then
    MODEL="${OVERRIDE_MODEL:-${FULL_MODEL}}"
    PIPELINE="${OVERRIDE_PIPELINE:-${FULL_PIPELINE}}"
    MOL_MODELS="${OVERRIDE_MOL_MODELS:-${FULL_MOL_MODELS}}"
    AUDIT_MODEL="${OVERRIDE_AUDIT_MODEL:-${FULL_AUDIT_MODEL}}"
else
    MODEL="${OVERRIDE_MODEL:-${QUICK_MODEL}}"
    PIPELINE="${OVERRIDE_PIPELINE:-${QUICK_PIPELINE}}"
    MOL_MODELS="${OVERRIDE_MOL_MODELS:-${MODEL}}"
    AUDIT_MODEL="${OVERRIDE_AUDIT_MODEL:-${MODEL}}"
fi

# ── Trap: clean up stray executables on SIGINT/SIGTERM (execution modes only) ─
remove_executables() {
    # Stage binaries have no extension and live next to the generated sources.
    [[ -n "${RESULTS_DIR}" && -d "${RESULTS_DIR}/generated" ]] || return 0
    find "${RESULTS_DIR}/generated" -type f ! -name "*.*" -delete 2>/dev/null || true
}

cleanup() {
    warn "Interrupted — cleaning up stray executables ..."
    remove_executables
    exit 130
}

# =============================================================================
# Shared helpers
# =============================================================================

check_platform() {
    local os
    os="$(uname -s)"
    case "${os}" in
        Linux) ok "Platform: ${os}" ;;
        *) warn "Platform '${os}' is not tested. Pipelines rely on Linux tools (lscpu, GNU g++)." ;;
    esac
}

ensure_compiler() {
    # Ensure g++ (and ideally gcc) are available for the serial, AVX and OpenMP stages.
    if command -v g++ &>/dev/null; then
        ok "g++: $(g++ --version 2>&1 | head -1)"
        if command -v gcc &>/dev/null; then
            ok "gcc: $(gcc --version 2>&1 | head -1)"
        else
            warn "gcc not found (g++ is present — C++ builds will still work)"
        fi
        return 0
    fi

    warn "g++ not found — required by every pipeline; attempting package-manager install..."

    local os
    os="$(uname -s)"
    local install_cmd=""
    local pkg_label=""

    if [[ "${os}" == "Darwin" ]]; then
        if command -v brew &>/dev/null; then
            install_cmd="brew install gcc"
            pkg_label="Homebrew (gcc)"
        else
            fail "g++ not found and Homebrew is not installed."
            echo "  Install Xcode CLT: xcode-select --install"
            echo "  Or install Homebrew: https://brew.sh/  then: brew install gcc"
            exit 1
        fi
    elif command -v apt-get &>/dev/null; then
        install_cmd="sudo apt-get update -y && sudo apt-get install -y g++"
        pkg_label="apt (g++)"
    elif command -v dnf &>/dev/null; then
        install_cmd="sudo dnf install -y gcc gcc-c++"
        pkg_label="dnf (gcc gcc-c++)"
    elif command -v yum &>/dev/null; then
        install_cmd="sudo yum install -y gcc gcc-c++"
        pkg_label="yum (gcc gcc-c++)"
    elif command -v pacman &>/dev/null; then
        install_cmd="sudo pacman -S --noconfirm gcc"
        pkg_label="pacman (gcc)"
    elif command -v zypper &>/dev/null; then
        install_cmd="sudo zypper install -y gcc gcc-c++"
        pkg_label="zypper (gcc gcc-c++)"
    else
        fail "g++ not found and no supported package manager was detected."
        echo "  Please install gcc/g++ with OpenMP support manually, then re-run --init."
        exit 1
    fi

    info "Installing ${pkg_label} (may prompt for your sudo password)..."
    # shellcheck disable=SC2086
    if ! eval "${install_cmd}"; then
        fail "Package-manager install failed (${pkg_label})."
        echo "  Install g++ manually and re-run ./artifact/reproduce.sh --init"
        exit 1
    fi

    # Refresh PATH / hash after install
    hash -r 2>/dev/null || true

    if command -v g++ &>/dev/null; then
        ok "g++ installed: $(g++ --version 2>&1 | head -1)"
    else
        fail "g++ still not found after package install."
        exit 1
    fi
    if command -v gcc &>/dev/null; then
        ok "gcc installed: $(gcc --version 2>&1 | head -1)"
    fi
}

check_hardware_tools() {
    if command -v lscpu &>/dev/null; then
        ok "lscpu found (hardware description is injected into the prompts)"
    else
        warn "lscpu not found — prompts will lack the target-machine block"
    fi
    if [[ -r /proc/cpuinfo ]]; then
        if grep -qw avx512f /proc/cpuinfo; then
            ok "SIMD: AVX-512 available"
        elif grep -qw avx2 /proc/cpuinfo; then
            ok "SIMD: AVX2 available"
        else
            warn "Neither AVX2 nor AVX-512 detected — AVX stages will likely fail"
        fi
    fi
}

openmpi_available() {
    command -v mpicxx &>/dev/null && command -v mpirun &>/dev/null \
        && mpirun --version 2>&1 | grep -qi "open[ -]\?mpi\|open-rte"
}

check_optional_toolchains() {
    if openmpi_available; then
        ok "Open MPI: $(mpirun --version 2>&1 | head -1)"
    elif command -v mpirun &>/dev/null; then
        warn "mpirun is not Open MPI (or mpicxx is missing) — MPI pipelines need Open MPI (tested target: 4.1.1)"
    else
        warn "mpicxx/mpirun not found — MPI pipelines (--full default) cannot run"
    fi
}

check_benchmarks_dir() {
    if [[ ! -d "${BENCHMARKS_DIR}" ]]; then
        fail "Benchmarks directory not found: ${BENCHMARKS_DIR}"
        echo "  Expected serial .cpp kernels under test/ (or pass --benchmarks-dir DIR)."
        echo "  Mirror: https://github.com/anja2097/Full-PILOT-Benchmarks"
        exit 1
    fi
    BENCHMARKS_DIR="$(cd "${BENCHMARKS_DIR}" && pwd)"
    ok "Benchmarks directory: ${BENCHMARKS_DIR}"
}

ensure_env_file() {
    local env_file="${REPO_ROOT}/.env"
    local example="${REPO_ROOT}/.env.example"
    if [[ ! -f "${env_file}" ]]; then
        if [[ -f "${example}" ]]; then
            cp "${example}" "${env_file}"
            warn ".env was missing — created from .env.example"
            warn "Edit ${env_file} and set OPENROUTER_API_KEY before running --quick/--full"
        else
            fail ".env file not found and .env.example is missing at ${REPO_ROOT}"
            exit 1
        fi
    else
        ok ".env found: ${env_file}"
    fi
}

read_env_key() {
    grep -E "^$1=" "${REPO_ROOT}/.env" 2>/dev/null | tail -1 | cut -d'=' -f2- | tr -d "[:space:]\"'" || true
}

require_api_key() {
    local env_file="${REPO_ROOT}/.env"

    if [[ ! -f "${env_file}" ]]; then
        fail ".env file not found at ${env_file}"
        echo "  Run first: ./artifact/reproduce.sh --init"
        exit 1
    fi

    if [[ -z "$(read_env_key OPENROUTER_API_KEY)" ]]; then
        fail "OPENROUTER_API_KEY is not set in ${env_file}"
        echo ""
        echo "  Edit ${env_file} and add your API key:"
        echo "    OPENROUTER_API_KEY=sk-or-v1-<your-key>"
        echo "  Get a free key at: https://openrouter.ai/settings/keys"
        exit 1
    fi
    ok "OPENROUTER_API_KEY found in .env"
}

persist_uv_path() {
    # Make ~/.local/bin permanent in the user's interactive shell rc (idempotent).
    # Sets UV_SHELL_RC to the rc file path for a follow-up [INFO] in do_init.
    local export_line='export PATH="$HOME/.local/bin:$PATH"'
    local rc_file=""
    local shell_name
    shell_name="$(basename "${SHELL:-/bin/bash}")"
    local os
    os="$(uname -s)"

    case "${shell_name}" in
        zsh)  rc_file="${HOME}/.zshrc" ;;
        fish)
            rc_file="${HOME}/.config/fish/config.fish"
            export_line='fish_add_path "$HOME/.local/bin"'
            ;;
        bash)
            if [[ "${os}" == "Darwin" ]]; then
                # macOS bash typically reads ~/.bash_profile for login shells
                rc_file="${HOME}/.bash_profile"
            else
                rc_file="${HOME}/.bashrc"
            fi
            ;;
        *)
            if [[ "${os}" == "Darwin" ]]; then
                rc_file="${HOME}/.zshrc"
            else
                rc_file="${HOME}/.bashrc"
            fi
            ;;
    esac

    UV_SHELL_RC="${rc_file}"

    mkdir -p "$(dirname "${rc_file}")"
    touch "${rc_file}"
    if grep -qE '(^|[^[:alnum:]_])\.local/bin([^[:alnum:]_]|$)' "${rc_file}" 2>/dev/null; then
        ok "PATH already persists ~/.local/bin in ${rc_file}"
        return 0
    fi

    {
        printf '\n# Added by Full-PILOT artifact/reproduce.sh so uv remains on PATH\n'
        printf '%s\n' "${export_line}"
    } >> "${rc_file}"
    ok "Persisted uv PATH in ${rc_file}"
}

setup_python_env() {
    # Ensure uv is available, create a Python 3.14 project venv, activate it, install deps.
    export PATH="${HOME}/.local/bin:${PATH}"
    local py_version="3.14"
    UV_JUST_INSTALLED=0
    UV_SHELL_RC=""

    if command -v uv &>/dev/null; then
        ok "uv found: $(uv --version)"
    else
        info "uv not found on PATH."
        info "Downloading and installing uv (this may take a minute; please wait)..."
        info "Fetching installer from https://astral.sh/uv/install.sh ..."
        if ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
            fail "Failed to install uv from https://astral.sh/uv/install.sh"
            exit 1
        fi
        info "Extracting / finalizing uv install..."
        export PATH="${HOME}/.local/bin:${PATH}"
        if ! command -v uv &>/dev/null; then
            fail "uv was installed but is not on PATH (expected under ${HOME}/.local/bin)"
            exit 1
        fi
        ok "uv installed: $(uv --version)"
        UV_JUST_INSTALLED=1
    fi

    if [[ "${UV_JUST_INSTALLED}" -eq 1 ]]; then
        persist_uv_path
    fi

    info "Ensuring Python ${py_version} is available via uv (may download ~30–40 MiB)..."
    if ! uv python install "${py_version}"; then
        fail "Could not install/find Python ${py_version} with uv"
        exit 1
    fi
    ok "Python ${py_version} ready"

    local venv_dir="${REPO_ROOT}/.venv"
    info "Creating virtual environment with Python ${py_version}: ${venv_dir}"
    if ! (cd "${REPO_ROOT}" && uv venv --clear --python "${py_version}" "${venv_dir}"); then
        fail "Failed to create .venv with Python ${py_version}"
        exit 1
    fi
    # shellcheck source=/dev/null
    source "${venv_dir}/bin/activate"

    local active_ver
    active_ver="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [[ "${active_ver}" != "${py_version}" ]]; then
        fail "Expected Python ${py_version} in .venv, but got ${active_ver}"
        exit 1
    fi
    ok "Virtual environment activated (Python ${active_ver})"

    info "Installing requirements.txt ..."
    if ! (cd "${REPO_ROOT}" && uv pip install -r requirements.txt); then
        fail "Could not install the Python dependencies"
        exit 1
    fi
    ok "Python dependencies installed"

    RUN_CMD="python"
    ok "Run command: ${RUN_CMD} main.py"
}

resolve_run_cmd() {
    # Prefer the uv-managed project venv created by --init.
    export PATH="${HOME}/.local/bin:${PATH}"
    local venv_dir="${REPO_ROOT}/.venv"

    if [[ -x "${venv_dir}/bin/python" ]]; then
        # shellcheck source=/dev/null
        source "${venv_dir}/bin/activate"
        RUN_CMD="python"
    elif command -v uv &>/dev/null; then
        warn ".venv missing — falling back to 'uv run'; re-run --init if imports fail"
        RUN_CMD="uv run --with-requirements requirements.txt python"
    else
        fail "No project virtualenv found. Run first: ./artifact/reproduce.sh --init"
        exit 1
    fi
    ok "Run command: ${RUN_CMD} main.py"
}

check_pipeline() {
    # Resolve the pipeline and, if it has MPI stages, verify that this machine can
    # launch them. Done before any LLM call so that no credits are wasted.
    if ! (cd "${REPO_ROOT}" && ${RUN_CMD} -c \
        'import sys; from translator.registry import resolve_pipeline; resolve_pipeline(sys.argv[1])' \
        "${PIPELINE}"); then
        fail "Invalid pipeline: ${PIPELINE}"
        echo "  List them with: ${RUN_CMD} main.py --list-pipelines"
        exit 1
    fi
    ok "Pipeline: ${PIPELINE}"

    case "-${PIPELINE}-" in
        *-[Mm][Pp][Ii]-*) ;;
        *) return 0 ;;
    esac

    local hint="  To run without MPI: ./artifact/reproduce.sh --${MODE} -P ${QUICK_PIPELINE}"
    if ! openmpi_available; then
        fail "Pipeline ${PIPELINE} needs Open MPI (mpicxx and Open MPI's mpirun)."
        echo "${hint}"
        exit 1
    fi
    if ! (cd "${REPO_ROOT}" && ${RUN_CMD} -c \
        'import sys
from translator.infrastructure.hardware import capture_hardware_info, decide_mpi_launch
launch = decide_mpi_launch(capture_hardware_info())
sys.exit(0 if launch.supported else 1)'); then
        fail "MPI pipelines need a Slurm allocation of exactly 2 nodes with 2 sockets each (4 ranks)."
        echo "${hint}"
        exit 1
    fi
    ok "Machine supports the MPI launch"
}

print_mode_summary() {
    local n_bench="$1"
    echo ""
    echo "  Repository root : ${REPO_ROOT}"
    echo "  Mode            : ${MODE}"
    echo "  Pipeline        : ${PIPELINE}"
    echo "  Translator      : ${MODEL}"
    echo "  MoL agents      : ${MOL_MODELS}"
    echo "  Auditor         : ${AUDIT_MODEL}"
    echo "  Provider        : OpenRouter"
    echo "  Benchmarks      : ${n_bench}"
    echo "  Time limit      : ${BENCH_TIMEOUT} s per benchmark"
    echo ""
}

run_one() {
    local bench_path="$1"

    local bench_name
    bench_name="$(basename "${bench_path}" .cpp)"
    local log_file="${RESULTS_DIR}/${bench_name}.log"

    # The translator writes every stage next to its input, so work on a copy and
    # keep the benchmarks directory untouched.
    local work_dir="${RESULTS_DIR}/generated/${bench_name}"
    mkdir -p "${work_dir}"
    cp "${bench_path}" "${work_dir}/"

    info "Running ${bench_name} through ${PIPELINE}"

    local -a limit=()
    if command -v timeout &>/dev/null; then
        limit=(timeout --foreground -k 30 "${BENCH_TIMEOUT}")
    fi

    local -a mol_args
    read -r -a mol_args <<< "${MOL_MODELS}"

    # A pipeline failure is an expected outcome: record it and continue.
    (cd "${REPO_ROOT}" && PYTHONUNBUFFERED=1 ${limit[@]+"${limit[@]}"} \
        ${RUN_CMD} main.py "${work_dir}/${bench_name}.cpp" \
        --pipeline "${PIPELINE}" -m "${MODEL}" \
        --mol-models "${mol_args[@]}" --mol-audit-model "${AUDIT_MODEL}" \
        --metrics 2>&1) | tee "${log_file}"
    local exit_code="${PIPESTATUS[0]}"

    # 124: stopped by timeout; 137: it had to be killed after the grace period.
    if [[ ${#limit[@]} -gt 0 && ( "${exit_code}" -eq 124 || "${exit_code}" -eq 137 ) ]]; then
        echo "[ERROR] Benchmark time limit reached (${BENCH_TIMEOUT} s)" >> "${log_file}"
        # Only the translator is signalled; stop any binary it left running.
        if command -v pkill &>/dev/null; then
            pkill -f "${work_dir}/" 2>/dev/null || true
        fi
    fi
    remove_executables

    TOTAL=$(( TOTAL + 1 ))
    # The final verification section only appears once every stage has finished.
    local final_check
    final_check="$(awk '/^ *Correctness check *$/ {seen=1} seen' "${log_file}")"
    if [[ "${exit_code}" -eq 0 && -n "${final_check}" ]]; then
        COMPLETED=$(( COMPLETED + 1 ))
        ok "    Pipeline completed"
        if grep -qE "outside tolerance|stdout differs" <<< "${final_check}"; then
            warn "    Final verification FAILED (output mismatch)"
        elif grep -qE "within tolerance|Identical output" <<< "${final_check}"; then
            VERIFIED=$(( VERIFIED + 1 ))
            ok "    Final verification OK"
        fi
    else
        warn "    Pipeline did NOT complete (exit ${exit_code}) — see ${log_file}"
    fi
}

aggregate_results() {
    step "Aggregating results"

    local parser="${REPO_ROOT}/artifact/parse_results.py"
    if [[ -f "${parser}" ]]; then
        if ! ${RUN_CMD} "${parser}" "${RESULTS_DIR}"; then
            warn "Parser exited with an error"
        fi
    else
        warn "Parser not found: ${parser} — skipping aggregation"
    fi
}

print_summary() {
    echo ""
    printf "%b========================================%b\n" "${BOLD}" "${RESET}"
    printf "%b  Full-PILOT Artifact — Execution Summary%b\n" "${BOLD}" "${RESET}"
    printf "%b========================================%b\n" "${BOLD}" "${RESET}"
    printf "  Mode       : %s\n" "${MODE}"
    printf "  Pipeline   : %s\n" "${PIPELINE}"
    printf "  Total runs : %d\n" "${TOTAL}"
    printf "  Completed  : %d / %d\n" "${COMPLETED}" "${TOTAL}"
    printf "  Verified   : %d / %d\n" "${VERIFIED}" "${TOTAL}"
    printf "  Results    : %s\n" "${RESULTS_DIR}"
    if [[ -f "${RESULTS_DIR}/summary.csv" ]]; then
        printf "  CSV        : %s\n" "${RESULTS_DIR}/summary.csv"
        printf "  Stage CSV  : %s\n" "${RESULTS_DIR}/stages.csv"
    fi
    printf "%b========================================%b\n\n" "${BOLD}" "${RESET}"

    if [[ "${MODE}" == "quick" ]]; then
        echo "Compare your output with the reference log:"
        echo "  ${REPO_ROOT}/artifact/expected_output/quick_example.log"
        echo ""
        echo "Note: LLM-generated code may differ across runs (non-deterministic),"
        echo "and timings depend on your hardware."
        echo "Completed + verified pipelines confirm that the artifact is functional."
    fi
}

# =============================================================================
# --init
# =============================================================================
do_init() {
    step "Init: Python environment (uv)"
    setup_python_env

    step "Init: Pre-flight checks"
    check_platform
    ensure_compiler
    check_hardware_tools
    check_optional_toolchains
    check_benchmarks_dir
    ensure_env_file

    # Soft check: warn if key empty, but do not fail --init
    if [[ -n "$(read_env_key OPENROUTER_API_KEY)" ]]; then
        ok "OPENROUTER_API_KEY is set"
    else
        warn "No API key set yet — add OPENROUTER_API_KEY to .env before --quick/--full"
        echo "  Free OpenRouter key: https://openrouter.ai/settings/keys"
    fi

    echo ""
    ok "Environment ready."
    if [[ "${UV_JUST_INSTALLED}" -eq 1 ]]; then
        local rc="${UV_SHELL_RC:-${HOME}/.bashrc}"
        info "uv was just installed — load it in this shell before continuing:"
        info "  source ${rc}"
    fi
    info "Next: ./artifact/reproduce.sh --quick"
    info "  or: ./artifact/reproduce.sh --full"
}

# =============================================================================
# --quick / --full
# =============================================================================
do_run() {
    trap cleanup SIGINT SIGTERM

    step "Pre-run checks"
    check_platform
    ensure_compiler
    check_hardware_tools
    check_benchmarks_dir
    require_api_key
    resolve_run_cmd
    check_pipeline

    local -a benchmarks
    if [[ "${MODE}" == "quick" ]]; then
        benchmarks=("${QUICK_BENCHMARKS[@]}")
    else
        benchmarks=("${SERIAL_BENCHMARKS[@]}")
    fi
    print_mode_summary "${#benchmarks[@]}"

    if [[ "${MODE}" == "full" ]]; then
        warn "Full mode: this may take many hours and spends paid API credits."
        warn "Press Ctrl+C within 10 seconds to cancel."
        sleep 10
    fi

    step "Running experiments"

    local timestamp
    timestamp="$(date +%Y%m%d_%H%M%S)"
    RESULTS_DIR="${REPO_ROOT}/artifact/results/${MODE}_${timestamp}"
    mkdir -p "${RESULTS_DIR}"
    info "Results directory: ${RESULTS_DIR}"

    TOTAL=0; COMPLETED=0; VERIFIED=0

    local bench bench_path
    for bench in "${benchmarks[@]}"; do
        bench_path="${BENCHMARKS_DIR}/${bench}"
        if [[ ! -f "${bench_path}" ]]; then
            warn "Benchmark not found, skipping: ${bench_path}"
            continue
        fi
        run_one "${bench_path}"
    done

    aggregate_results
    print_summary

    if [[ "${COMPLETED}" -eq 0 ]]; then
        fail "No pipeline completed."
        exit 1
    fi
}

# =============================================================================
# Dispatch
# =============================================================================
case "${MODE}" in
    init)  do_init ;;
    quick|full) do_run ;;
    *) fail "Unknown mode: ${MODE}"; exit 1 ;;
esac
