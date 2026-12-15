"""ENS491 participant-grouped validation of 3-state FMS transition models.

No external dependencies. Source ZIP has timestamp,FMS in CSV columns 1,2.
No network effects are estimated from this dataset.
"""
import argparse
import csv
import io
import math
import random
import re
import zipfile
from collections import defaultdict

STATES = ("Comfortable", "Mild", "High")

def state_of(fms):
    if not math.isfinite(fms) or fms < 0 or fms > 20:
        return None
    return 0 if fms == 0 else (1 if fms <= 6 else 2)

def extract_participant(filepath):
    match = re.match(r"^(PA\d+)_", filepath.rsplit("/", 1)[-1], flags=re.I)
    return match.group(1).upper() if match else None

def session_pairs(content, interval, tolerance=2.0, max_t=180):
    observations = []
    for row in csv.reader(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", errors="replace")):
        if len(row) < 2:
            continue
        try:
            t, fms = float(row[0]), float(row[1])
        except ValueError:
            continue
        state = state_of(fms)
        if math.isfinite(t) and t >= 0 and state is not None:
            observations.append((t, state))
    if not observations:
        return []
    observations.sort()
    labels = []
    for target in range(0, max_t + 1, interval):
        t, state = min(observations, key=lambda x: abs(x[0] - target))
        labels.append(state if abs(t - target) <= tolerance else None)
    return [(a,b) for a,b in zip(labels, labels[1:]) if a is not None and b is not None]

def load_sessions(zip_path, interval):
    sessions = defaultdict(list)
    missing_ids = []
    with zipfile.ZipFile(zip_path) as z:
        files = [n for n in z.namelist() if n.lower().endswith(".csv") and "/dataset/" in n.lower()]
        for name in files:
            pid = extract_participant(name)
            if not pid:
                missing_ids.append(name)
                continue
            pairs = session_pairs(z.read(name), interval)
            if pairs:
                sessions[pid].append(pairs)
    if missing_ids:
        raise ValueError("Cannot reliably group these CSVs by participant: " + repr(missing_ids[:5]))
    return sessions, len(files)

def count_pairs(sessions, pids):
    counts = [[0]*3 for _ in range(3)]
    for pid in pids:
        for pairs in sessions[pid]:
            for a,b in pairs:
                counts[a][b]+=1
    return counts

def model_markov(counts, alpha=0.5):
    return [[(n+alpha)/(sum(row)+3*alpha) for n in row] for row in counts]

def model_independent(counts, alpha=0.5):
    totals = [sum(counts[i][j] for i in range(3)) for j in range(3)]
    s=sum(totals)+3*alpha
    probabilities=[(n+alpha)/s for n in totals]
    return [probabilities[:] for _ in range(3)]

def model_persistence(counts, alpha=0.5):
    # Simple baseline that always predicts current state (not smooth log loss);
    # evaluate only accuracy, not probabilistic log loss.
    return [[int(i==j) for j in range(3)] for i in range(3)]

def evaluate(model, counts):
    n=sum(sum(row) for row in counts)
    if not n:
        raise ValueError("No test transitions")
    nll=-sum(counts[i][j]*math.log(max(model[i][j],1e-15))
             for i in range(3) for j in range(3))/n
    correct=sum(counts[i][max(range(3), key=lambda j:model[i][j])]
                for i in range(3))
    brier=sum(counts[i][j]*sum((model[i][k]-(1 if j==k else 0))**2 for k in range(3))
              for i in range(3) for j in range(3))/n
    return n, nll, correct/n, brier

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset_zip")
    p.add_argument("--interval", type=int, choices=(30,60,90), default=60)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--seed",type=int,default=2026)
    args=p.parse_args()
    sessions, total_csv = load_sessions(args.dataset_zip,args.interval)
    ids=sorted(sessions)
    if len(ids)<args.folds: raise ValueError("Fewer participants than folds")
    rng=random.Random(args.seed);rng.shuffle(ids)
    fold_ids=[ids[i::args.folds] for i in range(args.folds)]
    aggregate={n:{"count":0,"nll":0.,"accuracy":0.,"brier":0.} for n in ("Markov","Unconditional")}
    persist_correct=persist_total=0
    for k,test_ids in enumerate(fold_ids):
        train_ids=[pid for foldidx,group in enumerate(fold_ids) if foldidx!=k for pid in group]
        assert set(test_ids).isdisjoint(train_ids)
        tr=count_pairs(sessions,train_ids);te=count_pairs(sessions,test_ids)
        for name,model in (("Markov",model_markov(tr)),
                           ("Unconditional",model_independent(tr))):
            n,ll,acc,br=evaluate(model,te)
            a=aggregate[name]
            a["count"]+=n;a["nll"]+=n*ll;a["accuracy"]+=n*acc;a["brier"]+=n*br
        n,_,acc,_=evaluate(model_persistence(tr),te)
        persist_total+=n;persist_correct+=n*acc
        print("Fold {}: train IDs={}, test IDs={}, held-out pairs={}".format(
            k+1,len(train_ids),len(test_ids),sum(sum(row) for row in te)))
    print("\nTOTAL CSVs:",total_csv)
    print("USABLE PARTICIPANTS:",len(ids))
    print("USABLE SESSIONS:",sum(map(len,sessions.values())))
    print("INTERVAL:",args.interval,"s")
    print("HELD-OUT TRANSITIONS:",aggregate["Markov"]["count"])
    print("\nModel                  Mean NLL     Accuracy   Brier")
    for name,a in aggregate.items():
        n=a["count"]
        print("{:<21} {:8.4f}    {:7.2%}   {:8.4f}".format(
            name,a["nll"]/n,a["accuracy"]/n,a["brier"]/n))
    print("Persistence           (N/A)        {:7.2%}   (N/A)".format(persist_correct/persist_total))
    print("\nCAUTION: This evaluates within-session transitions on held-out participants,")
    print("not externally validated network-induced sickness effects.")

if __name__=="__main__":
    main()
