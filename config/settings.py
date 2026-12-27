import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load `.env` first if present, then `data/keys.env` (without overriding explicit shell env vars)
ROOT_ENV_PATH = BASE_DIR / ".env"
KEYS_ENV_PATH = BASE_DIR / "data" / "keys.env"
for _env_file in (ROOT_ENV_PATH, KEYS_ENV_PATH):
    if _env_file.exists():
        load_dotenv(_env_file, override=False)

REGISTRY_DIR = BASE_DIR / "data" / "registry"
BENCHMARKS_DIR = BASE_DIR / "data" / "benchmarks"

# Public registry keeps JSON examples only.
INSTRUMENTS_EN_PATH = REGISTRY_DIR / "instruments_en.json"
CONSUMABLES_EN_PATH = REGISTRY_DIR / "consumables_en.json"
INSTRUMENTS_PATH = INSTRUMENTS_EN_PATH
CONSUMABLES_PATH = CONSUMABLES_EN_PATH


def _optional_path(env_name: str) -> Optional[Path]:
    raw = os.getenv(env_name, "").strip()
    return Path(raw).expanduser() if raw else None


# Retrieval assets are optional in the public release.
DATABASE_DIR = _optional_path("DATABASE_DIR")
FAISS_INDEX_PATH = _optional_path("FAISS_INDEX_PATH")
CHUNKS_JSON_PATH = _optional_path("CHUNKS_JSON_PATH")

TEST_SETS_DIR = BENCHMARKS_DIR
SUBSET_A_PATH = TEST_SETS_DIR / "ProAgent-SubsetA.json"
SUBSET_B_PATH = TEST_SETS_DIR / "ProAgent-SubsetB.json"
SUBSET_C_PATH = TEST_SETS_DIR / "ProAgent-SubsetC.json"
SUBSET_D_PATH = TEST_SETS_DIR / "ProAgent-SubsetD.json"

OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
RESULTS_DIR = OUTPUTS_DIR / "results"
EVAL_RESULTS_DIR = OUTPUTS_DIR / "evaluation"
for p in [OUTPUTS_DIR, LOGS_DIR, RESULTS_DIR, EVAL_RESULTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Support standard OPENAI_API_KEY / OPENAI_BASE_URL as zero-config fallbacks
MODEL_NAME = os.getenv("MODEL_NAME") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
MODEL_API_KEY = os.getenv("MODEL_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
MODEL_BASE_URL = os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
MODEL_TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "0"))
MODEL_MAX_TOKENS = int(os.getenv("MODEL_MAX_TOKENS", "8000"))

# Role models are optional user extensions; default to MODEL_NAME when blank.
FAST_MODEL_NAME = os.getenv("FAST_MODEL_NAME") or MODEL_NAME
GENERAL_MODEL_NAME = os.getenv("GENERAL_MODEL_NAME") or MODEL_NAME
QUALITY_MODEL_NAME = os.getenv("QUALITY_MODEL_NAME") or MODEL_NAME
LONG_CONTEXT_MODEL_NAME = os.getenv("LONG_CONTEXT_MODEL_NAME") or MODEL_NAME

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "")

MEMORY_MODEL_NAME = os.getenv("MEMORY_MODEL_NAME") or MODEL_NAME

# Non-interactive mode flag (automatically enabled during batch evaluation)
NON_INTERACTIVE = os.getenv("BIOPROAGENT_NON_INTERACTIVE", "0").lower() in {"1", "true", "yes"}
ENABLE_LIVE_PUBMED = os.getenv("BIOPROAGENT_LIVE_PUBMED", "0").lower() in {"1", "true", "yes"}

EVAL_CONFIG = {
    "max_retries": 3,
    "timeout_seconds": 120,
    "save_intermediate": True,
    "verbose": True,
}

# Public shell: 22-device concept retained, enhanced with BioProBench wet-lab safety & DAG topology checks.
RULE_PROFILE = "public22_bioprobench_hybrid"

# Keep IDs configurable without exposing private constraints.
VALID_INSTRUMENT_IDS: set[int] = set()
VALID_CONSUMABLE_IDS: set[int] = set()
