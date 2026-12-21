"""Одинаковое оформление иллюстраций в ноутбуках и на диске."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from . import config as C
from .data import read_pair, prepare

plt.rcParams.update({"figure.dpi":100,"font.family":"DejaVu Sans","axes.spines.top":False,
    "axes.spines.right":False,"axes.titleweight":"bold","axes.titlecolor":"#19354a",
    "axes.grid":False,"axes.labelcolor":"#19354a","axes.facecolor":"#fafbfd"})
def save(fig,name):
    if C.DEMO:
        fig.suptitle("ТЕСТОВЫЙ ПРОГОН · искусственные данные",color="darkred",fontsize=11)
    fig.savefig(C.FIG/(name+".png"),dpi=300,bbox_inches="tight")
    plt.show()
    plt.close(fig)

def table(df,name):
    df.to_csv(C.TABLE/(name+".csv"),encoding="utf-8-sig")
    display(df.round(5))

def sample(df,by="dataset"):
    return df.groupby(by,sort=True).sample(1,random_state=42).sort_values(by)

def grid(rows,titles,labels,name,scale=2.3):
    fig,ax=plt.subplots(len(rows),len(titles),figsize=(scale*len(titles)+1,scale*len(rows)),
                        layout="constrained",squeeze=False)
    for i,items in enumerate(rows):
        for j,img in enumerate(items):
            a=ax[i,j]
            a.imshow(img,cmap="inferno" if "ошиб" in titles[j].lower() else "gray",vmin=0,vmax=1)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if i==0:
                a.set_title(titles[j],fontsize=10)
            if j==0:
                a.set_ylabel(labels[i],fontsize=9)
    save(fig,name)

def examples(df,stage):
    chosen=sample(df)
    rows=[]
    for record in chosen.itertuples():
        x,y=read_pair(record)
        z=prepare(x,y).numpy()/255.
        if stage=="raw":
            v=x.astype(float) @ np.array([.299,.587,.114])/255
            t=y/255.
            rows.append([x,t,np.stack([v,t,t],-1)])
            titles=["RGB","Тепловизор","Совмещение R / GB"]
        else:
            u=prepare(x,y,42).numpy()/255.
            rows.append([z[:,:,:3],z[:,:,3],u[:,:,:3],u[:,:,3]])
            titles=["Центр RGB","Центр ИК","Фрагмент RGB","Фрагмент ИК"]
    grid(rows,titles,list(chosen.dataset),stage,2.1)
    table(chosen.set_index("dataset")[["rgb","ir"]],"pairs_"+stage)

def comparison(df,methods,name,by="dataset",errors=False):
    import torch
    from .models import batch_xy,predict
    from .engine import get_models,signature
    chosen=sample(df,by)
    batch=torch.stack([prepare(*read_pair(r)) for r in chosen.itertuples()])
    x,y=batch_xy(batch)
    nets=get_models(methods,C.SEEDS[0],signature())
    pred=[predict(m,x,nets[m]) for m in methods]
    rows=[]
    for i in range(len(chosen)):
        rows.append([x[i].permute(1,2,0).cpu().numpy(),y[i,0].cpu().numpy()]+
                    [v[i,0].cpu().numpy() for v in pred])
    labels=list(chosen.dataset if by=="dataset" else chosen.scene+" · "+chosen.light)
    grid(rows,["RGB","Эталон ИК"]+methods,labels,name,1.9 if len(methods)>3 else 2.3)
    if errors:
        err=[[np.abs(a-row[1]) for a in row[2:]] for row in rows]
        grid(err,["Ошибка\n"+m for m in methods],labels,name+"_errors",2.)
    table(chosen.set_index("pair_id")[["dataset","scene","light"]],"frames_"+name)

def curves(hist,name):
    keys=["train_MAE","MAE","SSIM","PSNR"]
    names=["MAE, обучение","MAE, проверка","SSIM, проверка","PSNR, дБ"]
    if name=="pix2pix":
        keys+=["G","D"]
        names+=["Потери генератора","Потери дискриминатора"]
    fig,axes=plt.subplots(len(keys)//2,2,figsize=(10,3*len(keys)//2),layout="constrained")
    for a,key,title in zip(axes.flat,keys,names):
        for (m,seed),part in hist.groupby(["method","seed"]):
            a.plot(part.epoch,part[key],".-",color=C.PALETTE[C.METHODS.index(m)],label=f"{m} · {seed}")
        a.set(title=title,xlabel="Эпоха")
        a.grid(alpha=.22)
        a.legend(fontsize=8)
    save(fig,name+"_history")
    best=hist.loc[hist.groupby(["method","seed"]).SSIM.idxmax()]
    table(best.set_index(["method","seed"]),name+"_best")
    table(hist.groupby(["method","seed"]).agg(epochs=("epoch","max"),total_s=("seconds","sum"),
                        max_GPU_MB=("peak_MB","max")),name+"_runtime")
    if len(hist)<=65:
        display(hist.round(5))
    else:
        display(hist.tail(10).round(5))

def heat(matrix,name,title):
    fig,a=plt.subplots(figsize=(10,3.8),layout="constrained")
    values=matrix.to_numpy(float)
    im=a.imshow(values,cmap="YlGnBu_r" if name.endswith("MAE") else "YlGnBu",aspect="auto")
    a.set_xticks(range(len(matrix.columns)),matrix.columns)
    a.set_yticks(range(len(matrix)),matrix.index)
    a.set_title(title,pad=14)
    for (i,j),v in np.ndenumerate(values):
        a.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if (im.norm(v)<.44 if name.endswith("MAE") else im.norm(v)>.56) else "#102c40")
    fig.colorbar(im,ax=a,shrink=.8)
    save(fig,name)

