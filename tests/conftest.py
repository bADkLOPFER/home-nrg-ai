import os
from pathlib import Path


os.environ["HOME_ENERGY_CONFIG_DIR"] = str(Path(__file__).resolve().parents[1] / "config")
