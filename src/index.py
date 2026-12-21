"""Ключ пары строится по имени кадра, камере и расположению в исходной коллекции."""
import hashlib
import os
import re
import shutil
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from . import config as C

cv2.setNumThreads(1)
EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".ppm", ".pgm"}
RGB = {"visible", "vis", "vi", "rgb", "color", "colour", "v"}
IR = {"lwir", "infrared", "ir", "thermal", "fir", "tir"}
SKIP = {"annotations", "annotation", "labels", "label", "masks", "segmentation", "__macosx",
        "annotations-xml", "annotations_paired", "panoptic_train", "panoptic_val"}
NORM = {"training": "train", "testing": "test", "valid": "val", "validation": "val"}
KSET = re.compile(r"set[_-]?(\d{1,2})$")
VS = re.compile(r"v\d+$")
def compact(s):
    return re.sub("[^a-z0-9]", "", s.casefold())

def dataset(parts):
    names = [compact(s) for s in parts]
    for folder, name in C.ALIASES.items():
        if folder.casefold() in parts:
            if name not in C.SETS:
                raise ValueError(f"Проверьте ALIASES: {name}")
            return name
    if "4channel" in names or any("niicu" in x or "mapd" in x for x in names):
        return "NII-CU"
    if any("m3fd" in x for x in names):
        return "M3FD"
    if any("seanet" in x or x in ("seaai", "seads") for x in names):
        return "SEANet"
    if any("llvip" in x for x in names):
        return "LLVIP"
    if any(KSET.fullmatch(x) or "kaist" in x for x in parts):
        return "KAIST"
    if set(parts) & {"vis", "vi", "ir"}:
        return "M3FD"
    if "visible" in parts or "infrared" in parts:
        return "LLVIP"
    if "images" in parts and ("thermal" in parts or "rgb" in parts):
        return "SEANet"
    return ""

def folder_info(parts):
    p = tuple(NORM.get(x.lower(), x.lower()) for x in parts)
    ds = dataset(p)
    if not ds or any(x in SKIP for x in p):
        return None
    if ds == "NII-CU" and not any(compact(s) == "4channel" for s in p):
        return None
    if ds == "M3FD" and any(compact(s) in {"m3fdfusion", "roadscene", "tno", "fusion"} for s in p):
        return None
    side = next(("rgb" if x in RGB else "ir" for x in reversed(p) if x in RGB | IR), "")
    split = next((x for x in reversed(p) if x in ("train", "test", "val")), "unknown")
    block = next((int(m[1]) for x in p if (m := KSET.fullmatch(x))), -1)
    clip = next((x.upper() for x in p if VS.fullmatch(x)), "")
    return ds, side, split, block, clip

def identify(info, stem):
    ds, side, split, block, clip = info
    stem = stem.lower()
    # В SEANet 12867694_l_l и 12867694_l обозначают одну левую камеру.
    if ds == "SEANet":
        stem = re.sub(r"_([lr])_\1$", r"_\1", stem)
    if ds == "KAIST":
        m = re.match(r"set(\d{2})[_-](v\d+)[_-](.+)", stem)
        if m:
            block, clip, stem = int(m[1]), m[2].upper(), m[3]
    tokens = stem.replace("-", "_").split("_")
    for pos in (0,-1):
        if len(tokens)>1 and tokens[pos] in RGB | IR:
            flag = "rgb" if tokens[pos] in RGB else "ir"
            if side and side != flag:
                return None
            side = flag
            tokens.pop(pos)
    if not side:
        return None
    frame = "_".join(tokens)
    scene = light = "-"
    if ds == "KAIST":
        if block not in range(12) or not clip:
            return None
        series = f"set{block:02}/{clip}"
        split = "train" if block < 6 else "test"
        scene, light = C.SCENES[block%3], C.LIGHT[(block//3)%2]
    elif ds == "LLVIP":
        # Префикс — техническая группа для разбиения, не подтверждение независимости.
        series = frame[:-4] if frame.isdigit() and len(frame)>4 else frame.split("_")[0]
    elif ds == "NII-CU":
        series = frame.split("_frame")[0] if "_frame" in frame else split
    else:
        series = "collection"
    key = f"{ds}/{split}/{series}/{frame}"
    return key, side, (ds, split, series, scene, light)

def inventory():
    if not C.DATA.is_dir():
        raise FileNotFoundError(f"Нет каталога {C.DATA}. Укажите VKR_DATA или поместите папку data рядом с ноутбуками.")
    slots, tags, issues = {}, {}, []
    sizes, unknown = Counter(), Counter()
    for folder, dirs, files in tqdm(os.walk(C.DATA), desc="Каталоги", mininterval=1):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in SKIP)
        rel = Path(folder).relative_to(C.DATA)
        info = folder_info(rel.parts)
        for file in sorted(files):
            ext = os.path.splitext(file)[1].lower()
            if file.startswith(".") or ext not in EXT:
                continue
            path = (rel / file).as_posix()
            tag = identify(info, Path(file).stem) if info else None
            if tag is None:
                unknown[rel.as_posix()] += 1
                continue
            key, side, meta = tag
            sizes[(meta[0],side)] += 1
            tags[key] = meta
            row = slots.setdefault(key, {})
            if side in row:
                issues.append((key,"Повтор ключа "+side, path))
                row["ambiguous"] = True
            else:
                row[side] = path
    jobs = []
    for key in sorted(slots):
        row = slots[key]
        if set(row) != {"rgb","ir"}:
            issues.append((key,"Нет однозначной пары",str(row)))
        else:
            jobs.append((key,*tags[key],row["rgb"],row["ir"]))
    pd.DataFrame(unknown.items(),columns=["folder","images"]).to_csv(C.META/"unmatched_folders.csv", index=False)
    return jobs, issues, sizes

def decode(path):
    raw = (C.DATA/path).read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or min(img.shape[:2]) < 8:
        raise ValueError("Файл не читается или слишком мал")
    return img, raw

def check_geometry(rgb_path, ir_path, x, y):
    """Проверка общей сетки. Для NII-CU учитывается штатное разрешение 4-channel."""
    if x.shape[:2] == y.shape[:2]:
        return
    if x.shape[:2] == (1980,2706) and y.shape[:2] == (513,701):
        rgb_info=folder_info(Path(rgb_path).parent.parts)
        ir_info=folder_info(Path(ir_path).parent.parts)
        if (rgb_info and ir_info and rgb_info[:2]==("NII-CU","rgb")
                and ir_info[:2]==("NII-CU","ir") and rgb_info[2]==ir_info[2]
                and Path(rgb_path).stem.lower()==Path(ir_path).stem.lower()):
            return
    raise ValueError(f"Размеры не совпали {x.shape}, {y.shape}")

def inspect(job):
    try:
        # Идентичность после декодирования, без влияния EXIF и имени.
        def one(path):
            im, _ = decode(path)
            if im.dtype != np.uint8:
                raise ValueError(f"{im.dtype}: требуется проверка шкалы")
            if im.ndim == 3 and im.shape[2] not in (3,4):
                raise ValueError("Неподдерживаемые каналы")
            token = hashlib.blake2b(im, digest_size=16).hexdigest()
            return im, token
        x, hx = one(job[-2])
        y, hy = one(job[-1])
        if x.ndim != 3:
            raise ValueError("Одноканальный файл в RGB")
        check_geometry(job[-2],job[-1],x,y)
        if hx == hy and x.shape == y.shape:
            raise ValueError("Копия RGB вместо ИК")
        return (*job,x.shape[1],x.shape[0],y.shape[1],y.shape[0],x.shape[2],1 if y.ndim==2 else y.shape[2],8,
                hx,hy,bool(np.array_equal(x[::8,::8,0],x[::8,::8,1]) and
                           np.array_equal(x[::8,::8,1],x[::8,::8,2])))
    except Exception as e:
        return job[0],str(e),str(job[-2:])

COLS = "pair_id dataset original series scene light rgb ir width height ir_width ir_height rgb_channels ir_channels bits hash_rgb hash_ir gray_rgb".split()
def read_csv(path):
    return pd.read_csv(path,keep_default_na=False,dtype={"series":str, "pair_id":str})

def recover_index(jobs):
    """Один раз используем ранее проверенные пары после отказа по размеру NII-CU."""
    path=C.META/"dataset_index.csv"
    log=C.META/"issues.csv"
    if not path.exists() or not log.exists():
        return [],jobs
    old=read_csv(path)
    errors=read_csv(log)
    if ("ir_width" in old or set(old.dataset)!=set(C.SETS)-{"NII-CU"}
            or errors.empty or not errors.pair_id.str.startswith("NII-CU/").all()
            or not errors.reason.str.startswith("Размеры не совпали").all()):
        return [],jobs
    # В прежней версии все принятые пары имели одинаковый размер каналов.
    old["ir_width"]=old.width
    old["ir_height"]=old.height
    stamps=path.stat().st_mtime_ns
    records={r[0]:r for r in old[COLS].itertuples(index=False,name=None)}
    ready, pending=[],[]
    for job in tqdm(jobs,desc="Проверка прежнего индекса",mininterval=1):
        previous=records.get(job[0])
        if (previous and previous[:8]==job and
                all((C.DATA/f).stat().st_mtime_ns<=stamps for f in job[-2:])):
            ready.append(previous)
        else:
            pending.append(job)
    print("Из прежнего индекса",len(ready),"· к проверке",len(pending))
    return ready,pending

def scan(reuse_previous=True):
    jobs, issues, counts = inventory()
    rows, jobs = recover_index(jobs) if reuse_previous else ([],jobs)
    with ThreadPoolExecutor(C.THREADS) as pool, tqdm(total=len(jobs),desc="Проверка пар",mininterval=1) as bar:
        it = iter(jobs)
        while chunk := list(islice(it, 512)):
            for result in pool.map(inspect, chunk):
                (issues if len(result)==3 else rows).append(result)
                bar.update()
    df = pd.DataFrame(rows,columns=COLS)
    df=df.sort_values("pair_id").reset_index(drop=True)
    df["duplicate"] = df.duplicated(["hash_rgb","hash_ir"],keep=False)
    tmp=C.META/"dataset_index.csv.tmp"
    df.to_csv(tmp,index=False)
    tmp.replace(C.META/"dataset_index.csv")
    problems = pd.DataFrame(issues,columns=["pair_id","reason","details"])
    problems.to_csv(C.META/"issues.csv",index=False)
    summary = pd.DataFrame([dict(dataset=d,RGB=counts[d,"rgb"],IR=counts[d,"ir"],pairs=len(g),
        repeated=int(g.duplicate.sum()),gray_rgb=int(g.gray_rgb.sum()),groups=g.series.nunique(),
        RGB_size=", ".join(f"{w}×{h}" for w,h in g[["width","height"]].drop_duplicates().values[:8]),
        IR_size=", ".join(f"{w}×{h}" for w,h in g[["ir_width","ir_height"]].drop_duplicates().values[:8]))
        for d in C.SETS for g in [df[df.dataset==d]]])
    summary.to_csv(C.TABLE/"inventory.csv",index=False)
    return df,summary,problems

def usage():
    paths = [C.ROOT] if C.DATA.is_relative_to(C.ROOT) else [C.ROOT,C.DATA]
    total = 0
    for base in paths:
        for folder,dirs,files in tqdm(os.walk(base),desc="Объём проекта",mininterval=1):
            for name in files:
                try:
                    total += (Path(folder)/name).stat().st_size
                except FileNotFoundError:
                    pass
    print(f"Проект {total/1e9:.2f} ГБ. Остаток бюджета {(C.LIMIT-total)/1e9:.2f} ГБ. На диске проекта свободно {shutil.disk_usage(C.ROOT).free/1e9:.1f} ГБ.")
    if total > C.LIMIT-1_500_000_000:
        print("Внимание! Проверьте копии архивов и запас для весов, таблиц и контрольной точки.")
    return total


def validate_index(df):
    absent = set(C.SETS) - set(df.dataset)
    if absent:
        raise ValueError(f"Нет пригодных пар {sorted(absent)}. Смотрите metadata/issues.csv, "
                         "unmatched_folders.csv и инструкцию по структуре в README.")
    print("КАИСТ и LLVIP разделены авторами на train/test. Проверяем наличие обеих частей.")
    for d in C.SETS[:2]:
        if set(df.loc[df.dataset==d,"original"]) != {"train","test"}:
            raise ValueError(f"{d}: не найдены однозначные train/test. Проверьте вложенность папок.")
    ka = df[df.dataset=="KAIST"].series.str.split("/").str[0]
    missing = {f"set{i:02}" for i in range(12)} - set(ka)
    if missing:
        raise ValueError("Нет серий KAIST: "+str(sorted(missing)))

def split_data(df):
    validate_index(df)
    x = df.copy()
    x["split"] = np.where(x.dataset.isin(C.SETS[:2]), x.original, "external")
    # При совпадении технического префикса LLVIP у train и test закрепляем test.
    fixed=set(x.loc[(x.dataset=="LLVIP")&(x.split=="test"),"series"])
    shared=(x.dataset=="LLVIP")&(x.split=="train")&x.series.isin(fixed)
    x.loc[shared].to_csv(C.META/"excluded_prefix.csv",index=False)
    if shared.any():
        print("Исключены пересекающиеся с тестом префиксы LLVIP, пар",int(shared.sum()))
    x=x.loc[~shared].copy()
    rng = np.random.default_rng(C.SPLIT_SEED)
    for ds in C.SETS[:2]:
        subset = x[(x.dataset==ds)&(x.split=="train")]
        strata = ["scene","light"] if ds=="KAIST" else ["dataset"]
        for _, g in subset.groupby(strata):
            groups = sorted(g.series.unique())
            if len(groups) < 2:
                print(ds, groups, "Единственная серия оставлена в обучении.")
                continue
            n = min(len(groups)-1,max(1, round(len(groups)*C.VAL_SHARE)))
            chosen = rng.choice(groups,n,replace=False)
            x.loc[g[g.series.isin(chosen)].index,"split"]="val"
    # Сначала закрепляем тестовые примеры. Источники файлов не изменяются.
    x["priority"] = x.split.map({"test":0,"external":1,"val":2,"train":3})
    x = x.sort_values(["priority","pair_id"])
    both = x.duplicated(["hash_rgb","hash_ir"])
    cross = x.groupby("hash_rgb").priority.transform("min") < x.priority
    cross |= x.groupby("hash_ir").priority.transform("min") < x.priority
    x.loc[both|cross].to_csv(C.META/"excluded_duplicates.csv",index=False)
    x = x[~(both|cross)].drop(columns="priority").sort_values("pair_id").reset_index(drop=True)
    for key in ["hash_rgb","hash_ir"]:
        assert x.groupby(key).split.nunique().max()==1
    for ds in C.SETS[:2]:
        g = x[x.dataset==ds]
        if set(g.split)!={"train","val","test"}:
            raise ValueError(f"{ds}: проверьте число доступных групп для валидации.")
        if g.groupby("series").split.nunique().max()>1:
            raise ValueError(f"{ds}: ключ серии пересекает выборки. Проверьте series и исходные каталоги.")
    validate_index(x)
    x.to_csv(C.META/"splits.csv",index=False)
    return x

