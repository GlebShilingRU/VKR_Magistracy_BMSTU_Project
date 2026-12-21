"""Совместное чтение пары, масштабирование и синхронные аугментации."""
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from . import config as C
from .index import decode, read_csv, check_geometry

def splits():
    return read_csv(C.META/"splits.csv")

def read_pair(row):
    return read_paths(row.rgb, row.ir)

def read_paths(rgb, ir):
    x = cv2.cvtColor(decode(rgb)[0],cv2.COLOR_BGR2RGB)
    y = decode(ir)[0]
    if x.shape[:2] != y.shape[:2]:
        # Приводим только RGB к сетке тепловизора до общей обрезки и аугментации.
        check_geometry(rgb,ir,x,y)
        x=cv2.resize(x,(y.shape[1],y.shape[0]),interpolation=cv2.INTER_AREA)
    if y.ndim==3:
        y = cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)
    return x,y

def prepare(x,y,aug_seed=None):
    # Сохраняем пропорции, в том числе у вертикальных кадров SEANet.
    h,w = y.shape
    side = min(h,w)
    top,left,flip = (h-side)//2,(w-side)//2,False
    if aug_seed is not None:
        rng = random.Random(aug_seed)
        top,left,flip = rng.randrange(h-side+1),rng.randrange(w-side+1),rng.random()<0.5
    def crop(im):
        return cv2.resize(im[top:top+side,left:left+side],(256,256),interpolation=cv2.INTER_AREA)
    xy = np.concatenate((crop(x), crop(y)[:,:,None]),axis=2)
    if flip:
        xy = xy[:,::-1].copy()
    return torch.from_numpy(xy)

class Pairs(Dataset):
    def __init__(self,frame):
        self.paths = list(frame[["rgb","ir"]].itertuples(index=False,name=None))
    def __len__(self):
        return len(self.paths)
    def __getitem__(self,idx):
        seed = None
        if isinstance(idx,tuple):
            idx,seed=idx
        return prepare(*read_paths(*self.paths[idx]),seed)

class EpochSampler(Sampler):
    """Порядок и аугментации зависят от номера эпохи и seed, а не от числа рабочих процессов."""
    def __init__(self,n,seed):
        self.n,self.seed,self.epoch = n,seed,0
    def __len__(self):
        return self.n
    def __iter__(self):
        base = self.seed*1_000_000_000+self.epoch*1_000_000
        for i in np.random.default_rng(base).permutation(self.n):
            yield int(i),base+int(i)

class BatchStream:
    """Очередь на 3 батча. Потоки декодируют снимки параллельно с вычислениями."""
    def __init__(self,frame,training,seed,workers):
        self.pairs=Pairs(frame)
        self.sampler=EpochSampler(len(frame),seed) if training else range(len(frame))
        self.size=C.BATCH if training else 2*C.BATCH
        self.workers=workers
        self.pin=torch.cuda.is_available()
    def __len__(self):
        return (len(self.sampler)+self.size-1)//self.size
    def _images(self):
        if self.workers==0:
            yield from map(self.pairs.__getitem__,self.sampler)
            return
        it=iter(self.sampler)
        with ThreadPoolExecutor(self.workers) as pool:
            submit=lambda i:pool.submit(self.pairs.__getitem__,i)
            queue=deque(map(submit,islice(it,3*self.size)))
            for key in it:
                queue.append(submit(key))
                yield queue.popleft().result()
            for item in queue:
                yield item.result()
    def __iter__(self):
        it=self._images()
        while images:=list(islice(it,self.size)):
            batch=torch.empty((len(images),*images[0].shape),dtype=torch.uint8,pin_memory=self.pin)
            yield torch.stack(images,out=batch)

def loader(frame,training=False,seed=42,workers=None):
    w=C.WORKERS if workers is None else workers
    if len(frame)==0:
        raise ValueError("Пустая выборка")
    return BatchStream(frame,training,seed,w)
