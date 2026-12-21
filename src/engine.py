"""Обучение, возобновление, выбор метода и независимая оценка."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm
from . import config as C
from .data import loader
from .vendor.pix2pix.networks import GANLoss
from .models import (CUDA,DEVICE,UNet,discriminator,gpu_model,amp,source,batch_xy,predict,scores)

def signature():
    h=hashlib.sha256()
    for path in [C.META/"splits.csv", *[C.ROOT/"src"/n for n in ("models.py","data.py","engine.py","index.py","vendor/pix2pix/networks.py")]]:
        # BEGIN ML INFERENCE
        if path.name=="engine.py":
            import re
            # Блоки, относящиеся только к выводу ML, не меняют обучение U-Net.
            code=re.sub(rb"(?ms)^ +# BEGIN ML INFERENCE\r?\n.*?^ +# END ML INFERENCE\r?\n",b"",path.read_bytes())
            h.update(code)
            continue
        # END ML INFERENCE
        h.update(path.read_bytes())
    h.update(str((C.CHANNELS,C.BATCH,C.EPOCHS,C.LR,C.LAMBDA,C.SEEDS)).encode())
    return h.hexdigest()[:16]

def atomic(obj,path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def files(method,seed):
    key=method.lower().replace(" ","_")+f"_{seed}"
    return C.MODELS/(key+".pt"),C.MODELS/(key+"_resume.pt"),C.OUT/(key+".csv")

def load_model(method,seed,sig):
    # BEGIN ML INFERENCE
    if method in C.ML_METHODS:
        from .classical import load_lookup
        return load_lookup(method,seed,sig)
    # END ML INFERENCE
    best=files(method,seed)[0]
    state=torch.load(best,map_location="cpu",weights_only=True)
    if state["signature"]!=sig or not state.get("complete",False):
        raise RuntimeError(f"Модель {best.name} не соответствует текущему протоколу или обучение не завершено.")
    net=UNet()
    net.load_state_dict(state["weights"])
    return gpu_model(net).eval()

def pooled(rows):
    by_series=rows.groupby(["method","dataset","series"],sort=False)[C.METRICS].mean()
    return by_series.groupby(["method","dataset"],sort=False).mean()

def rank(rows):
    return pooled(rows).groupby("method").mean().sort_values(["SSIM","MAE"],ascending=[False,True])

@torch.inference_mode()
def measure(df,models,desc,batches=None):
    if batches is None:
        batches=loader(df)
    arrays={k:[] for k in models}
    for batch in tqdm(batches,desc=desc,mininterval=1,leave=False):
        x,y=batch_xy(batch)
        for k,net in models.items():
            arrays[k].append(scores(predict(k,x,net),y))
    meta=df[["pair_id","dataset","series","scene","light","split"]].reset_index(drop=True)
    results=[]
    for name,parts in arrays.items():
        v=torch.cat(parts,dim=0).cpu().numpy()
        if len(v)!=len(df) or not np.isfinite(v[:,[0,2]]).all() or np.isnan(v[:,1]).any():
            raise ValueError(f"Проблема с метриками: {name}")
        rows=meta.assign(method=name)
        rows[C.METRICS]=v
        results.append(rows)
    return pd.concat(results,ignore_index=True)

gan_loss=GANLoss("vanilla").to(DEVICE)

def train_epoch(method,modules,opts,scaler,batches,epoch,seed):
    gen=modules["G"].train()
    disc=modules.get("D")
    batches.sampler.epoch=epoch
    torch.manual_seed(seed+epoch)
    total=torch.zeros(3,device=DEVICE)
    seen=0
    bar=tqdm(batches,desc=f"{method} · {epoch}/{C.EPOCHS}",mininterval=1,leave=False)
    for i,batch in enumerate(bar):
        x,y=batch_xy(batch)
        inp,target=source(x,method),y*2-1
        opts["G"].zero_grad(set_to_none=True)
        with amp():
            fake=gen(inp)
        dloss=y.new_zeros(())
        if disc is not None:
            disc.requires_grad_(True)
            opts["D"].zero_grad(set_to_none=True)
            with amp():
                pos=disc(torch.cat([inp,target],1))
                neg=disc(torch.cat([inp,fake.detach()],1))
                dloss=(gan_loss(pos,True)+gan_loss(neg,False))/2
            scaler.scale(dloss).backward()
            scaler.step(opts["D"])
            disc.requires_grad_(False)
        with amp():
            l1=F.l1_loss(fake,target)
            loss=l1 if disc is None else C.LAMBDA*l1+gan_loss(disc(torch.cat([inp,fake],1)),True)
        scaler.scale(loss).backward()
        scaler.step(opts["G"])
        scaler.update()
        total += torch.stack([l1.detach()/2,loss.detach(),dloss.detach()])*len(x)
        seen+=len(x)
        if i%100==0:
            bar.set_postfix(MAE=f"{float(total[0]/seen):.4f}",refresh=False)
    result=(total/seen).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Потери нечисловые. Проверьте данные, обучение и AMP.")
    return [float(x) for x in result]

def fit(df,method,seed):
    sig=signature()
    best,resume,log=files(method,seed)
    if best.exists():
        state=torch.load(best,map_location="cpu",weights_only=True)
        if state["signature"]!=sig:
            raise RuntimeError(f"{best.name}: изменился протокол. Для нового опыта переместите старые models и results.")
        if state.get("complete",False):
            print("Завершённое обучение найдено:",best.name)
            return pd.read_csv(log)
        del state
    torch.manual_seed(seed)
    nets={"G":gpu_model(UNet())}
    if method=="Pix2pix":
        nets["D"]=gpu_model(discriminator())
    opts={k:torch.optim.Adam(m.parameters(),lr=C.LR,betas=(0.5,0.999),fused=CUDA) for k,m in nets.items()}
    scaler=torch.amp.GradScaler("cuda",enabled=CUDA)
    history=[]
    if resume.exists():
        old=torch.load(resume,map_location="cpu",weights_only=True)
        if old["signature"]!=sig:
            raise ValueError("Конфигурация отличается от сохранённой контрольной точки")
        history=old["history"]
        for k in nets:
            nets[k].load_state_dict(old[k])
            opts[k].load_state_dict(old["opt"+k])
        scaler.load_state_dict(old["amp"])
        del old
        print("Количество завершённых эпох",len(history))
    train=loader(df[df.split=="train"],True,seed)
    valid=df[df.split=="val"]
    val=loader(valid,workers=min(2,C.WORKERS))
    print(method, "· seed",seed,"· параметров G",sum(p.numel() for p in nets["G"].parameters()))
    for epoch in range(len(history)+1,C.EPOCHS+1):
        t=time.perf_counter()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        lr=C.LR*min(1,(C.EPOCHS-epoch+1)/max(1,C.EPOCHS-C.EPOCHS//2))
        for opt in opts.values():
            opt.param_groups[0]["lr"]=lr
        mae,g,d=train_epoch(method,nets,opts,scaler,train,epoch,seed)
        res=measure(valid,{method:nets["G"].eval()},"Проверка",val)
        quality=rank(res).iloc[0].to_dict()
        improved=not history or quality["SSIM"]>max(row["SSIM"] for row in history)
        row=dict(epoch=epoch,seed=seed,method=method,lr=lr,train_MAE=mae,G=g,D=d,**quality,
                 seconds=round(time.perf_counter()-t,2),
                 peak_MB=round(torch.cuda.max_memory_allocated()/1e6) if CUDA else 0)
        history.append(row)
        print(f'{epoch:02}/{C.EPOCHS}  MAE train {mae:.4f}  SSIM val {row["SSIM"]:.4f}  {row["seconds"]:.1f} с', "★" if improved else "")
        if improved:
            atomic(dict(weights=nets["G"].state_dict(),signature=sig,epoch=epoch,ssim=row["SSIM"]),best)
        pd.DataFrame(history).to_csv(log,index=False)
        atomic(dict(signature=sig,history=history,amp=scaler.state_dict(),
                    **{k:m.state_dict() for k,m in nets.items()},
                    **{"opt"+k:o.state_dict() for k,o in opts.items()}),resume)
    winner=torch.load(best,map_location="cpu",weights_only=True)
    winner["complete"]=True
    atomic(winner,best)
    resume.unlink(missing_ok=True)
    return pd.DataFrame(history)

def train_all(df,names):
    logs=[]
    for name in names:
        for seed in C.SEEDS:
            logs.append(fit(df,name,seed))
            if CUDA:
                torch.cuda.empty_cache()
    return pd.concat(logs,ignore_index=True)

def get_models(names,seed,sig):
    return {m:(None if m in C.METHODS[:2] else load_model(m,seed,sig)) for m in names}

def evaluate(df,part):
    assert part in ("validation","test")
    sig=signature()
    decision=C.OUT/"selection.json"
    if part=="test":
        if json.loads(decision.read_text(encoding="utf-8"))["signature"]!=sig:
            raise RuntimeError("Сначала повторите выбор на validation")
        subset=df[df.split.isin(["test","external"])]
    else:
        subset=df[df.split=="val"]
    batches=loader(subset)
    parts=[]
    for seed in C.SEEDS:
        models=get_models(C.METHODS,seed,sig)
        result=measure(subset,models,part+" · "+str(seed),batches)
        result["seed"]=seed
        parts.append(result)
        del models
    rows=pd.concat(parts,ignore_index=True)
    path=C.OUT/("validation.csv" if part=="validation" else "metrics.csv")
    tmp=path.with_suffix(".tmp")
    rows.to_csv(tmp,index=False)
    tmp.replace(path)
    if part=="validation":
        tab=rank(rows)
        decision.write_text(json.dumps({"signature":sig,"winner":tab.index[0],"scores":tab.to_dict("index")},
                            ensure_ascii=False,indent=2),encoding="utf-8")
    else:
        (C.OUT/"test_signature.txt").write_text(sig)
    return rows

