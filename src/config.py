from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR=BASE_DIR / "data" / "raw"

MOBILENET_MODEL = BASE_DIR / "models" / "best_mobilenet.keras"
EFFICIENTNET_MODEL= BASE_DIR / "models" / "best_efficientnet.keras"
CNN_MODEL = BASE_DIR / "models" / "best_cnn.keras"

