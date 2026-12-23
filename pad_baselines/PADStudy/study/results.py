"""Recount decisions using the calibrated threshold and track the same attempts."""
import json
from collections import Counter
import numpy as np
from vein_pad.experiment import save_csv
from vein_pad.metrics import evaluate, select_threshold
from . import METHODS, PRIMARY, STAGES
from .runner import group_scores, dump, digest, read

PAIRS = (("full","raw"),("raw","norm"),("raw","frozen"),
         ("frozen","recalibrated"),("recalibrated","norm"))


def audit_decisions(rows):
    groups = {}
    subjects = {}
    for r in rows:
        stage,i = r["stage"], int(r["item"])
        who,part = r["subject"], r["split"]
        y = int(r["bona_fide"])
        if (stage not in STAGES or METHODS.get(i)!=r["method"] or part not in ("dev","test")
                or not who or not r["presentation"] or y not in (0,1)
                or bool(r["attack_type"])!=(y==0)
                or subjects.setdefault(who,part)!=part):
            raise ValueError("Разметка или разбиение нарушены")
        cell = groups.setdefault((stage,i),{})
        z, t = float(r["score"]), float(r["threshold"])
        if not np.isfinite([z,t]).all() or int(r["accepted"])!=int(z>=t):
            raise ValueError("Решение не соответствует порогу")
        if r["presentation"] in cell:
            raise ValueError("Повтор предъявления")
        cell[r["presentation"]] = r
    if set(groups)!={(s,i) for s in STAGES for i in METHODS}:
        raise ValueError("Неполный набор методов или стадий")
    reference = None
    for (stage,i),cell in groups.items():
        labels = {p:(r["subject"],r["split"],int(r["bona_fide"]),r["attack_type"]) for p,r in cell.items()}
        if reference is None:
            reference = labels
        if reference!=labels:
            raise ValueError("Непарные предъявления")
        base = groups["raw",i] if stage=="frozen" else cell
        dev = [r for r in base.values() if r["split"]=="dev"]
        t = select_threshold([int(r["bona_fide"]) for r in dev],[float(r["score"]) for r in dev])
        if any(float(r["threshold"])!=t for r in cell.values()):
            raise ValueError("Порог отличается от зафиксированного на dev")
        if stage=="recalibrated" and any(float(r["score"])!=float(groups["frozen",i][p]["score"])
                                          for p,r in cell.items()):
            raise ValueError("Изменились оценки при замене порога")
    return groups


def summarize(decisions, known):
    cells = audit_decisions(decisions)
    metrics, per_kind, paired = [], [], []
    for i, method in METHODS.items():
        mistakes = {}
        for stage in STAGES:
            rows = [r for r in cells[stage,i].values() if r["split"]=="test"]
            y = [int(r["bona_fide"]) for r in rows]
            a = evaluate(y,[float(r["score"]) for r in rows],float(rows[0]["threshold"]),
                         [r["attack_type"] for r in rows])
            c = a["confusion"]
            metrics.append(dict(item=i, method=method, stage=stage, threshold=a["threshold"],
                attacks=a["n_attack"],bona_fide=a["n_bona_fide"],blocked=c[0][0],missed=c[0][1],
                rejected=c[1][0],accepted_genuine=c[1][1],apcer=a["apcer_pooled"],
                worst_apcer=a["apcer_worst"],bpcer=a["bpcer"],acer=a["hter"],eer=a["eer"]))
            for attack, values in a["apcer_by_type"].items():
                per_kind.append(dict(item=i,method=method,stage=stage,attack_type=attack,
                                     unseen=int(attack not in known),**values))
            mistakes[stage] = {r["presentation"]:int(r["accepted"])!=int(r["bona_fide"]) for r in rows}
        for left,right in PAIRS:
            for label, name in [(0,"attack"), (1,"bona_fide")]:
                ids = [p for p in mistakes[left] if int(cells[left,i][p]["bona_fide"])==label]
                transitions = Counter((mistakes[left][p],mistakes[right][p]) for p in ids)
                new = transitions[False,True]
                fixed = transitions[True,False]
                paired.append(dict(item=i,method=method,before=left,after=right,label=name,n=len(ids),
                                   both_correct=transitions[False,False],both_wrong=transitions[True,True],
                                   fixed=fixed,new_errors=new,delta_pp=100*(new-fixed)/len(ids)))
    return metrics,per_kind,paired


def publish(samples, views, hashes, out, dataset, source, centroid, synthetic):
    rows = []
    for stage in STAGES:
        for i,name in METHODS.items():
            scores,threshold = views[stage][i]
            reps,z,_ = group_scores(samples,scores)
            for s,v in zip(reps,z):
                if s.split=="train":
                    continue
                rows.append(dict(item=i,method=name,stage=stage,split=s.split,
                                 subject=s.subject,presentation=s.presentation,
                                 bona_fide=s.label,attack_type=s.attack_type,score=float(v),
                                 threshold=float(threshold),accepted=int(v>=threshold)))
    known = sorted({s.attack_type for s in samples if s.split!="test" and s.label==0})
    counts = {}
    for split in ("train","dev","test"):
        part = [s for s in samples if s.split==split]
        counts[split]=dict(people=len({s.subject for s in part}), frames=len(part),
            bona_fide=len({s.presentation for s in part if s.label}),
            attacks=len({s.presentation for s in part if not s.label}))
    metrics,attacks,paired = summarize(rows,known)
    targets={"decisions.csv":rows,"comparison.csv":[m for m in metrics if m["stage"] in PRIMARY],
             "diagnostics.csv":metrics,"by_attack.csv":attacks,"transitions.csv":paired}
    for path,table in targets.items():
        save_csv(out/path,table)
    if summarize(read(out/"decisions.csv"),known)!=(metrics,attacks,paired):
        raise ValueError("Повторное чтение изменило метрики")
    geometry = read(out/"inputs"/"geometry.csv")
    details = dict(dataset=dataset, synthetic=synthetic, counts=counts,methods=METHODS,
                   known=known,unseen=sorted({r["attack_type"] for r in attacks if r["unseen"]}),
                   views=list(PRIMARY), unit="presentation",positive="bona_fide",
                   scores="mean per presentation",rule="eer on dev", rates="fractions",
                   roi="coordinates" if centroid is None else f"intensity centroid {centroid}",
                   nonidentical_crops=sum(int(r["changed_pixels"])>0 for r in geometry),
                   padded_crops=sum(int(r["edge_padding"]) for r in geometry),
                   manifest_sha256=source,inputs=hashes,sha256={p:digest(out/p) for p in targets})
    dump(out/"run.json",details)
    return details


def verify(folder):
    run = json.loads((folder/"run.json").read_text("utf8"))
    tables = ["decisions.csv","comparison.csv","diagnostics.csv","by_attack.csv","transitions.csv"]
    if {k:digest(folder/k) for k in tables}!=run["sha256"]:
        raise ValueError("Изменены контрольные суммы сводных файлов")
    decisions = read(folder/"decisions.csv")
    for sp in ("dev","test"):
        sub = [r for r in decisions if r["split"]==sp and r["stage"]=="full" and int(r["item"])==1]
        info = run["counts"][sp]
        if (len({r["subject"] for r in sub})!=info["people"] or
             sum(int(r["bona_fide"]) for r in sub)!=info["bona_fide"] or
             len(sub)!=info["attacks"]+info["bona_fide"]):
            raise ValueError("Число предъявлений не соответствует протоколу")
    metrics,attacks,paired = summarize(decisions,run["known"])
    for filename, values in zip(tables[1:],([r for r in metrics if r["stage"] in PRIMARY],
                                              metrics,attacks,paired)):
        if read(folder/filename)!=[{k:str(v) for k,v in row.items()} for row in values]:
            raise ValueError(f"{filename}: не совпал независимый пересчёт")
    return run
