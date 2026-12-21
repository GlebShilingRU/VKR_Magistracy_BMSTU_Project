from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("VKR_DATA", ROOT / "data")).resolve()
DEMO = os.getenv("VKR_DEMO") == "1"
BASE = ROOT / "demo_run" if DEMO else ROOT
META, MODELS, OUT = (BASE / x for x in ("metadata", "models", "results"))
FIG, TABLE = OUT / "figures", OUT / "tables"
for path in (META, MODELS, FIG, TABLE):
    path.mkdir(parents=True, exist_ok=True)

# Профиль для RTX 4060 Ti 8 ГБ. На CPU допустимо уменьшить BATCH и WORKERS.
SEEDS = (42,)                    # для повторов можно задать (42, 43, 44)
EPOCHS = 2 if DEMO else 20
BATCH = 4 if DEMO else 8
CHANNELS = 4 if DEMO else 32
LR = 0.0002
LAMBDA = 100.
WORKERS = int(os.getenv("VKR_WORKERS", "0" if DEMO else "4"))
THREADS = min(os.cpu_count() or 4, 8)
VAL_SHARE = 0.15
SPLIT_SEED = 2026
LIMIT = 60 * 10**9
# Можно явно указать непредсказуемые имена корневых папок относительно data.
ALIASES = {}  # пример {"мои снимки": "SEANet"}
SETS = ["KAIST", "LLVIP", "M3FD", "NII-CU", "SEANet"]
SCENES = ["Кампус", "Дорога", "Центр"]
LIGHT = ["День", "Ночь"]
METHODS = ["Gray", "Inversion", "U-Net Gray", "U-Net RGB", "Pix2pix"]
METRICS = ["SSIM", "PSNR", "MAE"]
PALETTE = ["#708695", "#d9a035", "#6f58aa", "#008577", "#cb4c4c"]


ML_METHODS = ["Linear", "Random Forest", "XGBoost"]
METHODS += ML_METHODS
PALETTE += ["#3973b7", "#91466e", "#669735"]
