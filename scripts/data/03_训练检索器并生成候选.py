#!/usr/bin/env python3
"""Build leakage-aware retriever and shared top-50 reranking impressions.

Input: datasets/raw from 02_下载并核验公开数据.py
Output: datasets/processed/{ml-1m,grocery}/{train,dev,test}.csv
Columns: user_id, item_id, time, label, impression_id, retriever_score, candidate_rank
Requires NumPy only.
"""
import ast, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
OUT = ROOT / "datasets" / "processed"
SEED = 20261209
DIM = 128
EPOCHS = 5
BATCH = 4096
LR = 0.04
REG = 1e-4
NEG_POOL = 99
CANDIDATES = 50

class BPRMF:
    def __init__(self, n_users, n_items, dim=DIM, seed=SEED):
        rng = np.random.default_rng(seed)
        self.user = (0.01 * rng.standard_normal((n_users, dim))).astype(np.float32)
        self.item = (0.01 * rng.standard_normal((n_items, dim))).astype(np.float32)
        self.user_acc = np.full_like(self.user, 1e-8)
        self.item_acc = np.full_like(self.item, 1e-8)
    def fit(self, pairs, positives_by_user, seed=SEED):
        rng = np.random.default_rng(seed)
        pairs = np.asarray(pairs, dtype=np.int32)
        for epoch in range(EPOCHS):
            order = rng.permutation(len(pairs))
            total = 0.0
            for start in range(0, len(order), BATCH):
                batch = pairs[order[start:start+BATCH]]
                u, pos = batch[:,0], batch[:,1]
                neg = rng.integers(0, self.item.shape[0], size=len(u), dtype=np.int32)
                # Reject known positive items to avoid false-negative training pairs.
                for j in range(len(neg)):
                    seen = positives_by_user.get(int(u[j]), set())
                    while int(neg[j]) in seen:
                        neg[j] = rng.integers(0, self.item.shape[0])
                pu, qi, qj = self.user[u].copy(), self.item[pos].copy(), self.item[neg].copy()
                diff = np.sum(pu * (qi-qj), axis=1)
                coeff = (1.0 / (1.0 + np.exp(np.clip(diff, -30, 30)))).astype(np.float32)
                gu = -coeff[:,None]*(qi-qj) + REG*pu
                gi = -coeff[:,None]*pu + REG*qi
                gj = coeff[:,None]*pu + REG*qj
                np.add.at(self.user_acc, u, gu*gu)
                np.add.at(self.item_acc, pos, gi*gi)
                np.add.at(self.item_acc, neg, gj*gj)
                np.add.at(self.user, u, -LR*gu/np.sqrt(self.user_acc[u]))
                np.add.at(self.item, pos, -LR*gi/np.sqrt(self.item_acc[pos]))
                np.add.at(self.item, neg, -LR*gj/np.sqrt(self.item_acc[neg]))
                total += float(np.logaddexp(0, -diff).sum())
            print(f"epoch {epoch+1}/{EPOCHS}, mean_bpr_loss={total/max(len(pairs),1):.6f}")
        return self
    def scores(self, user, items):
        return self.user[int(user)] @ self.item[np.asarray(items, dtype=np.int32)].T

def group_by_user(events):
    result = defaultdict(list)
    for row in events:
        result[int(row[0])].append(row)
    for u in result:
        result[u].sort(key=lambda r:(int(r[2]),int(r[1])))
    return result

def read_ml1m():
    all_rows=[]
    with (RAW/'ml-1m'/'ratings.dat').open(encoding='latin-1') as f:
        for line in f:
            u,i,r,t=line.rstrip('\n').split('::')
            all_rows.append((int(u),int(i),int(t),float(r)))
    pos=[r for r in all_rows if r[3]>=4]
    # ReChorus MovieLens tutorial applies iterative 5-core filtering on positive feedback.
    changed=True
    while changed:
        uc=defaultdict(int); ic=defaultdict(int)
        for u,i,_,_ in pos: uc[u]+=1; ic[i]+=1
        keep_u={u for u,n in uc.items() if n>=5}; keep_i={i for i,n in ic.items() if n>=5}
        nxt=[r for r in pos if r[0] in keep_u and r[1] in keep_i]
        changed=len(nxt)!=len(pos); pos=nxt
    users=sorted({r[0] for r in pos}); items=sorted({r[1] for r in pos})
    um={u:j for j,u in enumerate(users)}; im={i:j for j,i in enumerate(items)}
    events=[(um[u],im[i],t) for u,i,t,_ in pos]
    return events,users,items

def read_grocery():
    events=[]
    with (RAW/'grocery_train.tsv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            events.append((int(r['user_id'])-1,int(r['item_id'])-1,int(r['time'])))
    # Use the fixed ID universe represented in metadata and all splits.
    users=set(u for u,_,_ in events); items=set(i for _,i,_ in events)
    for split in ('dev','test'):
        with (RAW/f'grocery_{split}.tsv').open(encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                users.add(int(r['user_id'])-1); items.add(int(r['item_id'])-1)
    nu=max(users)+1; ni=max(items)+1
    return events,nu,ni

def make_split(user_events):
    retriever=[]; rerank_train=[]; dev=[]; test=[]
    for u,seq in user_events.items():
        n=len(seq)
        if n<5: continue
        cut_train=max(3,int(math.floor(n*0.8)))
        cut_dev=max(cut_train+1,int(math.floor(n*0.9)))
        cut_dev=min(cut_dev,n-1)
        train_seq=seq[:cut_train]
        cut_ret=max(1,int(math.floor(len(train_seq)*0.8)))
        if cut_ret>=len(train_seq): cut_ret=len(train_seq)-1
        retriever.extend((u,int(row[1])) for row in train_seq[:cut_ret])
        rerank_train.extend((u,int(row[1]),int(row[2])) for row in train_seq[cut_ret:])
        dev.extend((u,int(row[1]),int(row[2])) for row in seq[cut_train:cut_dev])
        test.extend((u,int(row[1]),int(row[2])) for row in seq[cut_dev:])
    return retriever,rerank_train,dev,test

def read_grocery_eval(split):
    rows=[]
    with (RAW/f'grocery_{split}.tsv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            rows.append((int(r['user_id'])-1,int(r['item_id'])-1,int(r['time']),[int(x)-1 for x in ast.literal_eval(r['neg_items'])]))
    return rows

def write_impressions(path, queries, model, positives_by_user, n_items, split, rng):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['user_id','item_id','time','label','impression_id','retriever_score','candidate_rank'])
        for imp,(u,target,t,provided_neg) in enumerate(queries, start=1):
            if provided_neg is None:
                seen=positives_by_user.get(u,set())
                pool=[]
                while len(pool)<NEG_POOL:
                    cand=int(rng.integers(0,n_items))
                    if cand!=target and cand not in seen and cand not in pool: pool.append(cand)
                negatives=pool
            else:
                negatives=[i for i in provided_neg if i!=target and i not in positives_by_user.get(u,set())]
                if len(negatives)<CANDIDATES-1:
                    # Use reproducible sampled unseen items to fill only when needed.
                    seen=positives_by_user.get(u,set())|set(negatives)|{target}
                    while len(negatives)<CANDIDATES-1:
                        cand=int(rng.integers(0,n_items))
                        if cand not in seen: negatives.append(cand); seen.add(cand)
            scores=model.scores(u,negatives)
            order=np.argsort(-scores)[:CANDIDATES-1]
            selected=[(int(negatives[j]),float(scores[j]),0) for j in order]
            target_score=float(model.scores(u,[target])[0])
            selected.append((target,target_score,1))
            selected.sort(key=lambda x:(-x[1],x[0]))
            raw=np.asarray([x[1] for x in selected],dtype=np.float64)
            lo,hi=float(raw.min()),float(raw.max())
            norm=(raw-lo)/(hi-lo) if hi>lo else np.full_like(raw,0.5)
            for rank,((item,_,label),score) in enumerate(zip(selected,norm),start=1):
                w.writerow([u+1,item+1,t,label,imp,f'{score:.8f}',rank])

def run_dataset(name, events, n_users, n_items, external_eval=None):
    by_user=group_by_user(events)
    retrieval_pairs, train_q, dev_q, test_q=make_split(by_user)
    positives=defaultdict(set)
    for u,i,_ in events: positives[u].add(i)
    print(f"{name}: users={n_users}, items={n_items}, retrieval_pairs={len(retrieval_pairs)}, rerank_train={len(train_q)}, dev={len(dev_q)}, test={len(test_q)}")
    model=BPRMF(n_users,n_items,seed=SEED+(1 if name=='ml-1m' else 2)).fit(retrieval_pairs,positives,SEED)
    if external_eval:
        dev_q=read_grocery_eval('dev'); test_q=read_grocery_eval('test')
    rngs={s:np.random.default_rng(SEED+k) for s,k in [('train',11),('dev',12),('test',13)]}
    base=OUT/name
    write_impressions(base/'train.csv',[(u,i,t,None) for u,i,t in train_q],model,positives,n_items,'train',rngs['train'])
    write_impressions(base/'dev.csv',[(u,i,t,neg) for u,i,t,*rest in dev_q for neg in ([rest[0]] if rest else [None])],model,positives,n_items,'dev',rngs['dev'])
    write_impressions(base/'test.csv',[(u,i,t,neg) for u,i,t,*rest in test_q for neg in ([rest[0]] if rest else [None])],model,positives,n_items,'test',rngs['test'])
    np.savez_compressed(base/'retriever_bprmf.npz',user_embedding=model.user,item_embedding=model.item)
    summary={"users":n_users,"items":n_items,"retriever_train_interactions":len(retrieval_pairs),"impression_queries":{"train":len(train_q),"dev":len(dev_q),"test":len(test_q)},"candidates_per_impression":CANDIDATES,"noise_negative_pool":NEG_POOL,"mf_dimension":DIM,"epochs":EPOCHS,"seed":SEED,"split_protocol":"per-user chronological; first 80% of train-period positives fit retriever, remaining 20% train reranker; final 20% held out 10% dev and 10% test (Grocery uses framework dev/test targets)"}
    (base/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    ml,ml_users,ml_items=read_ml1m()
    run_dataset('ml-1m',ml,len(ml_users),len(ml_items))
    grocery,nu,ni=read_grocery()
    run_dataset('grocery',grocery,nu,ni,external_eval=True)
    print('Processed files written under',OUT)

if __name__=='__main__': main()
