"""Парные эффекты и точная геометрия областей оптимальности для трёх групп."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from . import config as C
from .index import read_csv
from .engine import signature
from .plots import save

def load_test():
    decision=json.loads((C.OUT/"selection.json").read_text(encoding="utf-8"))
    if decision["signature"]!=signature() or (C.OUT/"test_signature.txt").read_text()!=signature():
        raise ValueError("Разные версии выборок или алгоритмов. Повторите оценку.")
    d=read_csv(C.OUT/"metrics.csv")
    if d.duplicated(["seed","method","pair_id"]).any() or set(d.method)!=set(C.METHODS):
        raise ValueError("Нарушена структура metrics.csv")
    if not d.groupby("pair_id").size().eq(len(C.METHODS)*len(C.SEEDS)).all():
        raise ValueError("Неполные результаты")
    return d,decision["winner"]

def series_table(d,methods=None):
    methods = C.METHODS if methods is None else list(methods)
    x=d[(d.dataset=="KAIST")&(d.split=="test")].copy()
    x["unit"]=x.series
    template=C.META/"kaist_units_template.csv"
    keys=x[["series","scene","light"]].drop_duplicates().sort_values("series")
    keys.assign(unit="").to_csv(template,index=False,encoding="utf-8-sig")
    path=C.META/"kaist_units.csv"
    verified=path.exists()
    if verified:
        units=pd.read_csv(path,dtype=str,keep_default_na=False)
        if units.series.duplicated().any() or set(units.series)!=set(keys.series) or units.unit.str.strip().eq("").any():
            raise ValueError("Для каждой серии укажите ровно одну подтверждённую запись в kaist_units.csv")
        x["unit"]=x.series.map(units.set_index("series").unit.str.strip())
        if x.groupby("unit")[["scene","light"]].nunique().max().max()>1:
            raise ValueError("Одна единица наблюдения попала в разные группы. Требуется другой дизайн проверки.")
    # Повторные запуски не увеличивают число независимых записей.
    z=x.groupby(["scene","light","unit","pair_id","method"]).SSIM.mean().unstack()
    if z.isna().any().any():
        raise ValueError("Есть непарные результаты")
    s=z.groupby(level=[0,1,2]).mean()[methods]
    counts=x.groupby(["scene","light"]).agg(frames=("pair_id","nunique"),clips=("series","nunique"),units=("unit","nunique"))
    if len(counts)!=6:
        raise ValueError("Для полного сравнения нужны все шесть сочетаний условий KAIST.")
    return s,counts,verified

def effects(s):
    cells=s.groupby(level=[0,1]).mean().reindex(pd.MultiIndex.from_product(
        [C.SCENES,C.LIGHT],names=["scene","light"]))
    matrix=cells.T.copy()
    matrix.columns=[a+"\n"+b for a,b in matrix.columns]
    q=cells.groupby(level=0,sort=False).mean().T
    h1=q.loc[["U-Net RGB","Pix2pix"]].T.copy()
    h1["Δ SSIM"]=h1["Pix2pix"]-h1["U-Net RGB"]
    h2=(cells["U-Net RGB"]-cells["U-Net Gray"]).unstack().reindex(index=C.SCENES,columns=C.LIGHT)
    h2["День − ночь"]=h2["День"]-h2["Ночь"]
    h2.loc["Среднее"]=h2.mean()
    return matrix,q,h1,h2

def bootstrap(s,repeats=10000):
    """Перевыборка целых независимых записей внутри 6 групп, методы сопряжены."""
    rng=np.random.default_rng(42)
    obs,draws=[],[]
    from tqdm import tqdm
    for place in tqdm(C.SCENES,desc="Бутстрэп",leave=False):
        for period in C.LIGHT:
            t=s.xs((place,period),level=(0,1))
            v=t[C.METHODS].to_numpy(dtype=float)
            if len(v)<2:
                raise ValueError("Недостаточно повторных записей")
            obs.append(v.mean(0))
            draws.append(v[rng.integers(len(v),size=(repeats,len(v)))].mean(axis=1))
    def contrast(x):
        arr=x.reshape(-1,3,2,len(C.METHODS))
        m=arr.mean(axis=2)
        a=m[:,:,:,None]-m[:,:,None,:]
        color=arr[:,:,:,3]-arr[:,:,:,2]
        b=(color[:,:,0]-color[:,:,1]).mean(axis=1)
        return a,b
    a,b=contrast(np.array(obs))
    aa,bb=contrast(np.stack(draws,axis=1))
    # H1 — размах трёх эффектов. H2 — модуль разности эффектов.
    stats=[np.ptp(a,axis=1).max(),abs(b.item())]
    null=[np.ptp(aa-a,axis=1).max(axis=(1,2)),abs(bb-b)]
    p=np.array([(1+(u>=v).sum())/(repeats+1) for u,v in zip(null,stats)])
    order=np.argsort(p)
    adj=np.empty(2)
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
    tests=pd.DataFrame({"статистика":stats,"p":p,"p Holm":adj,
               "решение при 0,05":np.where(adj<.05,"отвергается H₀","нет оснований отвергнуть H₀")},
               index=["№ 1 · размах","№ 2 · |D|"])
    ci=np.quantile(np.column_stack([aa[:,:,4,3],bb]),[.025,.975],axis=0).T
    intervals=pd.DataFrame(ci,index=C.SCENES+["D цвета"],columns=["2,5%","97,5%"])
    intervals.insert(0,"оценка",np.r_[a[0,:,4,3],b])
    return tests,intervals

def effect_plot(h1,h2):
    fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    idx=np.arange(3)
    v=h1["Δ SSIM"].values
    ax[0].bar(idx,v,color=np.where(v>=0,C.PALETTE[4],C.PALETTE[3]))
    ax[0].set_title("Pix2pix минус U-Net RGB")
    for j,key in enumerate(C.LIGHT):
        ax[1].bar(idx+(j-.5)*.37,h2[key].values[:3],width=.36,label=key,color=C.PALETTE[1+j])
    ax[1].set_title("U-Net RGB минус U-Net Gray")
    ax[1].legend()
    for a in ax:
        a.axhline(0,color="black",lw=.8)
        a.set_xticks(idx,C.SCENES)
        a.set_ylabel("Разность SSIM")
        a.grid(axis="y",alpha=.2)
    save(fig,"effects")

def clip(poly,d):
    result=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        u,v=a@d,b@d
        if u>=0:
            result.append(a)
        if (u>=0)!=(v>=0):
            result.append(a+(b-a)*u/(u-v))
    return result

def sensitivity(q,winner,n=100,suffix=""):
    methods=list(q.index)
    m=q[C.SCENES].to_numpy(dtype=float)
    if not np.isfinite(m).all():
        raise ValueError("Неполные значения SSIM")
    corners=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    regions=[]
    for i,row in enumerate(m):
        poly=list(np.eye(3))
        for j,other in enumerate(m):
            if j<i and np.array_equal(row,other):
                poly=[]
            if i!=j:
                poly=clip(poly,row-other)
        regions.append(np.array(poly).reshape(-1,3))
    def fraction(poly):
        if len(poly)<3:
            return 0.
        x,y=poly[:,:2].T
        return float(abs(x@np.roll(y,1)-y@np.roll(x,1)))
    area=np.array([fraction(p) for p in regions])
    assert np.isclose(area.sum(),1,atol=1e-6)
    idx=methods.index(winner)
    worst=m.max(0)-m[idx]
    # Точный максимум выпуклой функции на симплексе достигается в вершине.
    weights=np.array([[i,j,n-i-j] for i in range(n+1) for j in range(n-i+1)])/n
    values=weights@m.T
    gap=values.max(1)-values[:,idx]
    winners=values.argmax(1)
    mix=pd.DataFrame(weights,columns=C.SCENES)
    mix[methods]=values
    mix["лидер"]=np.array(methods)[winners]
    mix["потеря"]=gap
    mix.to_csv(C.TABLE/("mixtures"+suffix+".csv"),index=False,encoding="utf-8-sig")
    colors=C.PALETTE+["#ba3978"]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    fig.subplots_adjust(bottom=.24,top=.88,wspace=.22)
    for i,p in enumerate(regions):
        if len(p)>2:
            axes[0].fill(*(p@corners).T,color=colors[i],ec="white",lw=.8)
    xy=weights@corners
    handle=axes[1].tripcolor(*xy.T,gap,shading="gouraud",cmap="magma",
                             vmin=0,vmax=max(float(gap.max()),1e-8))
    if gap.max()>1e-10:
        fig.colorbar(handle,ax=axes[1],fraction=.04,pad=.03,label="Потеря SSIM")
    else:
        axes[1].text(.5,.3,"Потеря равна нулю",ha="center",color="white")
    for ax,title in zip(axes,["Лидер при разных долях сцен",f"Потеря при выборе {winner}"]):
        ax.set_aspect("equal")
        ax.set(xlim=(-.12,1.12),ylim=(-.08,1.0))
        ax.axis("off")
        ax.plot(*corners[[0,1,2,0]].T,color="#243749",lw=.8)
        for k,(x,y) in enumerate(corners):
            ax.text(x,y+(.045 if k==2 else -.05),C.SCENES[k],ha="center",va="center")
        ax.set_title(title,fontsize=12)
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,methods)],loc="lower center",
               ncol=5 if len(methods)>8 else 4,frameon=False,bbox_to_anchor=(.5,.01))
    save(fig,"sensitivity"+suffix)
    result=q.copy()
    result["SSIM при равных долях"]=m.mean(1)
    result["Площадь области, %"]=area*100
    print(f"Выбран {winner}. Максимальная потеря SSIM {worst.max():.6f}.")
    if worst.max()>1e-10:
        print("Максимум достигается в том числе в вершине",C.SCENES[worst.argmax()])
    print("Число составов для иллюстрации",len(weights))
    return result,mix

