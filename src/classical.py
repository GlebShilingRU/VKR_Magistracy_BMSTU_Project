"""Попиксельная регрессия RGB → яркость ИК. Входные кадры 8 бит."""
from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from . import config as C
from .data import loader
from .models import CUDA, DEVICE

PIXELS = 32
LEVELS = 256
STEP = 2**18

def file(method,seed):
    return C.MODELS / (method.replace(" ","_").lower()+f"_{seed}_rgb.pt")

def version(sig):
    return hashlib.sha256(sig.encode()+Path(__file__).read_bytes()).hexdigest()[:16]

def sample_pixels(df,seed):
    train=df.loc[df.split.eq("train")]
    rng=np.random.default_rng(seed)
    values=np.empty((len(train),PIXELS,4),dtype=np.uint8)
    pos=0
    for batch in tqdm(loader(train),desc="Пиксели из train",mininterval=1):
        a=batch.numpy().reshape(len(batch),-1,4)
        col=rng.integers(a.shape[1],size=(len(a),PIXELS))
        values[pos:pos+len(a)]=a[np.arange(len(a))[:,None],col]
        pos+=len(a)
    assert pos==len(train)
    data=values.reshape(-1,4).astype(np.float32)/255
    return np.ascontiguousarray(data[:,:3]),data[:,3].copy()

def fit_model(name,x,y,seed):
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor
    if name=="Linear":
        return LinearRegression().fit(x,y)
    if name=="Random Forest":
        rf=RandomForestRegressor(n_estimators=1,max_depth=12,min_samples_leaf=16,
            max_samples=min(120000,len(y)),warm_start=True,random_state=seed,n_jobs=C.THREADS)
        for size in tqdm(range(8,49,8),desc="Random Forest · по 8 деревьев"):
            rf.set_params(n_estimators=size).fit(x,y)
        return rf
    if name!="XGBoost":
        raise KeyError(name)
    import xgboost as xgb
    rounds=100
    with tqdm(total=rounds,desc="XGBoost") as bar:
        class Progress(xgb.callback.TrainingCallback):
            def after_iteration(self,model,epoch,evals_log):
                bar.update()
                return False
        gpu=CUDA and xgb.build_info().get("USE_CUDA",False)
        model=XGBRegressor(n_estimators=rounds, max_depth=7, learning_rate=.08,
            objective="reg:squarederror",tree_method="hist",device="cuda" if gpu else "cpu",
            n_jobs=C.THREADS,random_state=seed,callbacks=[Progress()])
        model.fit(x,y)
        model.set_params(device="cpu",callbacks=None)
        return model

def make_lookup(model,name):
    # Все 256³ кода RGB. Результат модели вычисляется один раз для каждого цвета.
    size=LEVELS**3
    lut=np.empty(size,dtype=np.float32)
    for begin in tqdm(range(0,size,STEP),desc=name+" · таблица RGB",mininterval=1):
        code=np.arange(begin,begin+STEP,dtype=np.int32)
        rgb=np.stack([code>>16,(code>>8)&255,code&255],axis=1).astype(np.float32)/255
        lut[begin:begin+STEP]=model.predict(rgb)
    if not np.isfinite(lut).all():
        raise ValueError("Некорректный результат регрессии")
    return torch.from_numpy(lut.clip(0,1))

class RGBLookup:
    def __init__(self,lut):
        self.lut=lut.to(DEVICE)

    def __call__(self,z):
        # Адаптер к интерфейсу генераторов проекта, вход и выход в [-1,1].
        r,g,b=((z.float()+1)*127.5).round().clamp_(0,255).int().unbind(1)
        code=(r<<16)+(g<<8)+b
        return (2*self.lut[code]-1).unsqueeze(1)

def read_state(name,seed,sig):
    path=file(name,seed)
    if not path.exists():
        raise RuntimeError(f"Выполните classical_ml. Отсутствует {path.name}")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["version"]!=version(sig) or state["method"]!=name or state["seed"]!=seed:
        raise RuntimeError("Устарел результат ML. Повторите classical_ml.")
    return state

def load_lookup(name,seed,sig):
    return RGBLookup(read_state(name,seed,sig)["lut"])

def train_ml(df):
    from .engine import atomic,signature
    sig=signature()
    records=[]
    for seed in C.SEEDS:
        x=y=None
        for name in C.ML_METHODS:
            path=file(name,seed)
            if path.exists():
                try:
                    records.append(read_state(name,seed,sig)["summary"])
                    print("Готовая таблица",path.name)
                    continue
                except RuntimeError:
                    print("Изменился протокол. Пересчёт",name)
            if x is None:
                x,y=sample_pixels(df,seed)
            start=time.perf_counter()
            model=fit_model(name,x,y,seed)
            fitted=time.perf_counter()
            lut=make_lookup(model,name)
            ids=np.arange(0,len(x),max(1,len(x)//512))
            rgb=np.rint(x[ids]*255).astype(np.int32)
            code=rgb@np.array([65536,256,1])
            err=np.max(np.abs(lut.numpy()[code]-np.clip(model.predict(x[ids]),0,1)))
            if err>1e-5:
                raise RuntimeError(f"Ошибка проверки таблицы {err}")
            summary=dict(method=name,seed=seed,pixels=len(y),fit_s=round(fitted-start,2),
                         lookup_s=round(time.perf_counter()-fitted,2),max_diff=float(err))
            if name=="Linear":
                print("Коэффициенты R, G, B",model.coef_,"· свободный член",model.intercept_)
            atomic(dict(method=name,seed=seed,version=version(sig),lut=lut,summary=summary),path)
            records.append(summary)
            del model,lut
    return pd.DataFrame(records).set_index(["method","seed"])
