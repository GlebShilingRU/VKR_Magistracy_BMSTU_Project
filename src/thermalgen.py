"""07–08: внешняя модель. Стратифицированная выборка, воспроизводимые пакеты, возобновление."""
from pathlib import Path
from contextlib import closing
import hashlib
import json
import sqlite3
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from . import config as C
from .data import splits, loader, read_pair, prepare
from .engine import signature
from .models import CUDA, DEVICE, batch_xy, scores
from .plots import sample, grid, table
from .tg_setup import load_net, REPO, REV, WEIGHT_SHA, VENDOR, VERSIONS

NAME = "ThermalGen"
STYLE = 1000  # метка без привязки к датасету (демо авторов)
BATCH = 4 if CUDA else 1
SEED = 42
KEYS = ["pair_id","dataset","series","scene","light","split"]
ROOT = C.OUT/"thermalgen_sample"

def protocol():
    source=hashlib.sha256()
    for path in [Path(__file__),Path(__file__).with_name("tg_setup.py"),
                 *sorted(VENDOR.rglob("*.py")),*sorted(VENDOR.glob("*.json"))]:
        source.update(path.read_bytes())
    return dict(packages=VERSIONS,base=signature(),code=source.hexdigest(),weights=WEIGHT_SHA,
        repository=REPO,revision=REV,style=STYLE,cfg=1.0,solver="dopri5",seed=SEED,
        batch=BATCH,torch=str(torch.__version__),device=str(DEVICE),
        precision="SiT fp16 autocast, VAE fp32" if CUDA else "fp32")

def full_test():
    df=splits()
    d=df.loc[df.split.isin(["test","external"])].reset_index(drop=True)
    if d.pair_id.duplicated().any() or set(d.dataset)!=set(C.SETS):
        raise ValueError("Проверьте состав test и external в splits.csv")
    return d

def select_pairs(full):
    """Фиксированная выборка без обращения к метрикам, с покрытием всех серий."""
    rng=np.random.default_rng(SEED)
    parts=[]
    def select(group,budget):
        series=[g.sort_values("pair_id").index.to_numpy()
                for _,g in group.groupby("series",sort=True)]
        # По одному кадру на серию за круг, короткие серии исчерпываются раньше.
        sizes=np.array(list(map(len,series)))
        take=np.zeros(len(series),dtype=int)
        left=min(len(group),max(budget,len(series)))
        while left:
            ids=rng.permutation(np.flatnonzero(take<sizes))[:left]
            take[ids]+=1
            left-=len(ids)
        for indices,count in zip(series,take):
            # Одна случайная пара из каждого непересекающегося блока по ID.
            for block in np.array_split(indices,count):
                parts.append(rng.choice(block))
    kaist=full[full.dataset=="KAIST"]
    for scene in C.SCENES:
        for light in C.LIGHT:
            g=kaist[(kaist.scene==scene)&(kaist.light==light)]
            if g.empty:
                raise ValueError(f"Нет тестовых кадров KAIST для {scene}, {light}")
            select(g,128)
    for name in sorted(set(C.SETS)-{"KAIST"}):
        select(full[full.dataset==name],192)
    result=full.loc[parts].reset_index(drop=True)
    if result.pair_id.duplicated().any() or set(zip(result.dataset,result.series))!=set(zip(full.dataset,full.series)):
        raise ValueError("Ошибка отбора серий.")
    return result

def subset():
    return select_pairs(full_test())

def matched(base,tg):
    sampled=base[base.pair_id.isin(tg.pair_id)].copy()
    check_base(sampled,tg)
    return sampled

def examples(d):
    return [("tg_sample_sets",sample(d)),
            ("tg_sample_conditions",sample(d[d.dataset=="KAIST"],["scene","light"]))]

def verify(data,d):
    if not data[KEYS].reset_index(drop=True).equals(d[KEYS].reset_index(drop=True)):
        raise ValueError("Состав или порядок пар ThermalGen отличается от splits.csv.")
    if not data.method.eq(NAME).all() or not data.seed.eq(SEED).all():
        raise ValueError("Не совпадают метод или seed.")
    if not (data.SSIM.between(-1,1)&data.MAE.between(0,1)&data.PSNR.ge(-1e-5)).all():
        raise ValueError("Некорректные метрики ThermalGen.")

def check_base(base,d):
    if (C.OUT/"test_signature.txt").read_text()!=signature():
        raise ValueError("Нужны завершённые тесты основных методов из 07.")
    expected=pd.MultiIndex.from_product([C.SEEDS,C.METHODS,d.pair_id])
    actual=pd.MultiIndex.from_frame(base[["seed","method","pair_id"]])
    if not actual.is_unique or len(expected)!=len(actual) or not actual.isin(expected).all():
        raise ValueError("Неполный набор измерений основных методов.")
    meta=base[KEYS].drop_duplicates().set_index("pair_id")
    if not meta.index.is_unique or not meta.reindex(d.pair_id).equals(d[KEYS].set_index("pair_id")):
        raise ValueError("Ошибка разметки тестовых пар.")

def export_csv(data,path):
    tmp=path.with_suffix(".tmp")
    data.to_csv(tmp,index=False)
    tmp.replace(path)

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_extra(base):
    from .index import read_csv
    full=full_test()
    check_base(base,full)
    d=select_pairs(full)
    path=ROOT/"metrics.csv"
    info=json.loads((ROOT/"completed.json").read_text(encoding="utf-8"))
    p=protocol()
    for key in ["base","code","weights","revision","seed","style","cfg","solver"]:
        if p[key]!=info[key]:
            raise ValueError("Изменился протокол ThermalGen. Повторите раздел 07.")
    if info["csv_sha256"]!=file_hash(path):
        raise ValueError("Проверка контрольной суммы ThermalGen не пройдена.")
    data=read_csv(path)
    verify(data,d)
    return data

class MixedSiT(torch.nn.Module):
    """Только трансформер использует FP16. Интегратор и автоэнкодеры работают в FP32."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.half()

    def forward(self,*args,**kwargs):
        with torch.autocast("cuda",dtype=torch.float16):
            out = self.backbone(*args,**kwargs)
        return out.float()

def infer(d,db,done,preview):
    if CUDA:
        torch.cuda.empty_cache()
    net=load_net(DEVICE)
    if CUDA:
        net.ema=MixedSiT(net.model)
    stream=loader(d.iloc[done:])
    stream.size=BATCH
    start=time.monotonic()
    pos=done
    with torch.no_grad(),torch.random.fork_rng(devices=[DEVICE.index or 0] if CUDA else []), \
         tqdm(total=len(d),initial=done,desc="ThermalGen",unit="пар",mininterval=1) as progress:
        for batch in stream:
            n=len(batch)
            torch.manual_seed(SEED+pos)
            x,y=batch_xy(batch)
            labels=torch.full((n,),STYLE,dtype=torch.long,device=DEVICE)
            pred=net(2*x-1,labels).float()
            if pred.shape!=y.shape or not torch.isfinite(pred).all():
                raise ValueError(f"Недопустимый прогноз, позиция {pos}.")
            pred=pred.mul_(.5).add_(.5).clamp_(0,1)
            values=scores(pred,y).cpu().tolist()
            with db:
                for j,(ssim,psnr,mae) in enumerate(values):
                    key=d.pair_id.iat[pos+j]
                    picture=pred[j,0].cpu().numpy().tobytes() if key in preview else None
                    db.execute("INSERT INTO results VALUES (?,?,?,?,?,?)",
                               (pos+j,key,ssim,psnr,mae,picture))
            pos+=n
            progress.update(n)
            if pos-done==n or (pos-done)%(BATCH*10)==0 or pos==len(d):
                eta=(time.monotonic()-start)*(len(d)-pos)/(pos-done)
                progress.set_postfix_str(f"{d.dataset.iat[pos-1]} · осталось ≈ {eta/3600:.2f} ч")
    del net

def run(base):
    full=full_test()
    check_base(base,full)
    d=select_pairs(full)
    settings=protocol()
    settings.update(sample_sha256=hashlib.sha256(d.pair_id.str.cat(sep="\n").encode()).hexdigest())
    print(REPO,"· стиль",STYLE,"· seed",SEED,"· batch",BATCH,"· пар",len(d))
    token=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
    ROOT.mkdir(exist_ok=True,parents=True)
    export_csv(d[KEYS],ROOT/"sample.csv")
    print("Подвыборка по наборам",d.dataset.value_counts().to_dict(),flush=True)
    file=ROOT/(token+".sqlite")
    preview=set(k for _,part in examples(d) for k in part.pair_id)
    with closing(sqlite3.connect(file)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS results
            (pos INTEGER PRIMARY KEY, pair_id TEXT UNIQUE, SSIM REAL NOT NULL,
             PSNR REAL NOT NULL, MAE REAL NOT NULL, image BLOB)""")
        old=db.execute("SELECT pos,pair_id FROM results ORDER BY pos").fetchall()
        done=len(old)
        if old!=list(enumerate(d.pair_id.iloc[:done])) or (done<len(d) and done%BATCH):
            raise ValueError("Нарушена последовательность сохранённых пакетов ThermalGen.")
        print(f"Готово {done} из {len(d)}. Прогресс хранится в {file.name}")
        if done<len(d):
            infer(d,db,done,preview)
        data=d[KEYS].copy()
        data["method"]=NAME
        data[C.METRICS]=pd.read_sql_query("SELECT SSIM,PSNR,MAE FROM results ORDER BY pos",db)
        data["seed"]=SEED
        verify(data,d)
        pictures={k:np.frombuffer(blob,dtype=np.float32).reshape(256,256) for k,blob in
                  db.execute("SELECT pair_id,image FROM results WHERE image IS NOT NULL")}
    if CUDA:
        torch.cuda.empty_cache()
    if set(pictures)!=preview:
        raise ValueError("Не все иллюстрации сохранились.")
    path=ROOT/"metrics.csv"
    export_csv(data,path)
    settings.update(csv_sha256=file_hash(path),pairs=len(d),cache=file.name)
    tmp=ROOT/"completed.tmp"
    tmp.write_text(json.dumps(settings,indent=2),encoding="utf-8")
    tmp.replace(ROOT/"completed.json")
    return data,pictures

def show_predictions(pictures):
    for name,part in examples(subset()):
        images=[]
        for r in part.itertuples():
            pair=prepare(*read_pair(r)).numpy()/255.
            truth=pair[:,:,3]
            pred=pictures[r.pair_id]
            images.append([pair[:,:,:3],truth,pred,np.abs(truth-pred)])
        labels=part.dataset if name.endswith("sets") else part.scene+" · "+part.light
        grid(images,["RGB","Эталон ИК",NAME,"Ошибка |Δ|"],list(labels),name)
        table(part.set_index("pair_id")[["dataset","scene","light"]],"frames_"+name)
