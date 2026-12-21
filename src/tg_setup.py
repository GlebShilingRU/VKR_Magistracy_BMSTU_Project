"""Локальные зависимости инференса. Не заменяем torch, numpy или scipy в окружении."""
import importlib
from importlib.metadata import version, PackageNotFoundError
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import torch
from . import config as C

REPO = "xjh19972/ThermalGen-L-2-concat"
REV = "16b4865f6ca330d247a6ed4ce01cbc4d45a1bcb2"
WEIGHT_SHA = "c5331aabf58e9f2864a1d3430dea7e96601750dcca8eb53f6b2a2f463a7a4ccc"
VENDOR = Path(__file__).parent / "vendor" / "thermalgen"
VERSIONS = {"timm":"1.0.20", "diffusers":"0.35.2", "torchdiffeq":"0.2.5",
            "huggingface_hub":"0.36.0", "safetensors":"0.8.0"}

def setup():
    import scipy.sparse.linalg
    cuda = torch.version.cuda
    flavor = "cu"+cuda.replace(".","") if cuda else "cpu"
    torch_ver = torch.__version__.split("+")[0]
    cache = C.MODELS / "tg_deps" / f"{sys.implementation.cache_tag}-{torch_ver}-{flavor}"
    if str(cache) not in sys.path:
        sys.path.insert(0,str(cache))
    def install(args):
        cache.mkdir(parents=True,exist_ok=True)
        print("Пакеты ThermalGen", *args, flush=True)
        subprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check",
                               "--only-binary=:all:","--target",str(cache),"--no-deps","--upgrade",*args])
        importlib.invalidate_caches()
    if find_spec("torchvision") is None:
        major,minor,patch = map(int,torch_ver.split(".")[:3])
        if major!=2 or minor<4:
            raise RuntimeError("Нужен torchvision, совместимый с установленным PyTorch.")
        install(["--index-url",f"https://download.pytorch.org/whl/{flavor}",f"torchvision==0.{minor+15}.{patch}"])
    needed=[]
    for name,v in VERSIONS.items():
        try:
            if version(name)==v:
                continue
        except PackageNotFoundError:
            pass
        needed.append(name+"=="+v)
    for name in ("importlib_metadata","zipp","pyyaml","requests","charset-normalizer","idna","certifi",
                 "urllib3","regex","filelock","fsspec","packaging","typing-extensions","hf-xet"):
        try:
            version(name)
        except PackageNotFoundError:
            needed.append(name)
    if needed:
        install(needed)
    for name,v in VERSIONS.items():
        if name in sys.modules and getattr(sys.modules[name],"__version__",v)!=v:
            raise RuntimeError(f"В памяти прежняя версия {name}. Перезапустите ядро 07 и повторите раздел ThermalGen.")
    print("PyTorch", torch.__version__, "· torchvision",version("torchvision"),"·", VERSIONS)

def load_net(device):
    import hashlib
    import json
    from tqdm import tqdm
    setup()
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_model
    from .vendor.thermalgen import ThermalGenSIT
    # Единый кэш HF, без второй копии файла в каталоге проекта.
    weights=Path(hf_hub_download(REPO,"model.safetensors",revision=REV))
    sha=hashlib.sha256()
    with weights.open("rb") as f, tqdm(total=weights.stat().st_size,unit="B",unit_scale=True,
                                       desc="Проверка весов") as bar:
        for chunk in iter(lambda:f.read(8*1024**2), b""):
            sha.update(chunk)
            bar.update(len(chunk))
    if sha.hexdigest()!=WEIGHT_SHA:
        raise ValueError("Весам ThermalGen не соответствует контрольная сумма указанной ревизии.")
    cfg=json.loads((VENDOR/"config.json").read_text(encoding="utf-8"))["model_config"]
    net=ThermalGenSIT(cfg).requires_grad_(False).eval()
    load_model(net,str(weights),strict=True,device="cpu")
    print(REPO, "·", REV, "· параметров",sum(p.numel() for p in net.parameters()))
    return net.to(device)
