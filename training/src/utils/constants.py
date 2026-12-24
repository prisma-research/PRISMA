from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1].resolve().parents[0]

DATA_DIR = PROJECT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = str(DATA_DIR)

OUTPUT_DIR = PROJECT_DIR / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = str(OUTPUT_DIR)

CFG_DIR = PROJECT_DIR / "cfg"
