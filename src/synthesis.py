"""Получение синтетических кадров без эталона после выбора метода в 06."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from tqdm import tqdm
from src import config as C
from .index import EXT,usage
from .engine import get_models,signature
from .models import predict,DEVICE

def crop(path):
    img=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim!=3 or img.dtype!=np.uint8:
        raise ValueError(f"Ожидается восьмибитный цветной кадр {path}")
    h,w=img.shape[:2]
    s=min(h,w)
    i,j=(h-s)//2,(w-s)//2
    roi=img[i:i+s,j:j+s]
    return cv2.resize(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),(256,256),interpolation=cv2.INTER_AREA)

@torch.inference_mode()
def synthesize(input_dir,output_dir):
    base,out=Path(input_dir).resolve(),Path(output_dir).resolve()
    if not base.is_dir() or out.exists() or out.is_relative_to(C.DATA) or out.is_relative_to(base):
        raise ValueError("Нужны каталог RGB и новая выходная папка вне исходных данных.")
    files=sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    if not files:
        raise ValueError("Изображения не найдены")
    decision=json.loads((C.OUT/"selection.json").read_text(encoding="utf-8"))
    method=decision["winner"]
    sig=signature()
    if decision["signature"]!=sig:
        raise ValueError("Проверьте версию эксперимента")
    net=get_models([method],C.SEEDS[0],sig)[method]
    if out.is_relative_to(C.ROOT) and usage()+len(files)*70000>C.LIMIT:
        raise RuntimeError("Выход может превысить бюджет проекта. Укажите другой диск.")
    print("Метод",method,"· seed",C.SEEDS[0],"· кадров",len(files))
    out.mkdir(parents=True)
    (out/"method.json").write_text(json.dumps({"method":method,"seed":C.SEEDS[0],"signature":sig,
                          "crop":"center square 256x256","synthetic":True},indent=2),encoding="utf-8")
    it=iter(files)
    with ThreadPoolExecutor(max(1,C.WORKERS)) as pool,tqdm(total=len(files),desc="Синтез") as bar:
        while part:=list(islice(it,2*C.BATCH)):
            x=torch.from_numpy(np.stack(list(pool.map(crop,part)))).to(DEVICE).permute(0,3,1,2).float()/255
            images=(predict(method,x,net)[:,0]*255).round().byte().cpu().numpy()
            for path,img in zip(part,images):
                dst=out/path.relative_to(base)
                dst.parent.mkdir(parents=True,exist_ok=True)
                dst.with_name(dst.name+".png").write_bytes(cv2.imencode(".png",img)[1].tobytes())
                bar.update()
    return out
