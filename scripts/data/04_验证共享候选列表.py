#!/usr/bin/env python3
"""Validate impression sizes, labels, scores, and chronological splits."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]/'datasets'/'processed'
result={}
for dataset in ('ml-1m','grocery'):
    result[dataset]={}; bounds={}
    for split in ('train','dev','test'):
        path=ROOT/dataset/f'{split}.csv'
        sizes={}; positives={}; user_bounds={}; rows=0
        for chunk in pd.read_csv(path,sep='\t',chunksize=500000):
            rows+=len(chunk)
            for key,value in chunk.groupby('impression_id',sort=False).size().items(): sizes[key]=sizes.get(key,0)+int(value)
            for key,value in chunk.groupby('impression_id',sort=False)['label'].sum().items(): positives[key]=positives.get(key,0)+int(value)
            if chunk['retriever_score'].min()<0 or chunk['retriever_score'].max()>1:
                raise ValueError(f'{dataset}/{split}: retriever_score outside [0,1]')
            for user,row in chunk.groupby('user_id')['time'].agg(['min','max']).iterrows():
                if user not in user_bounds: user_bounds[user]=[int(row['min']),int(row['max'])]
                else:
                    user_bounds[user][0]=min(user_bounds[user][0],int(row['min']))
                    user_bounds[user][1]=max(user_bounds[user][1],int(row['max']))
        if not sizes or set(sizes.values())!={50} or set(positives.values())!={1}:
            raise ValueError(f'{dataset}/{split}: invalid impression sizes or labels')
        bounds[split]=user_bounds
        result[dataset][split]={'rows':rows,'impressions':len(sizes),'candidates_per_impression':50,'positive_per_impression':1}
    td=set(bounds['train'])&set(bounds['dev']); dt=set(bounds['dev'])&set(bounds['test'])
    train_dev=sum(bounds['train'][u][1]>bounds['dev'][u][0] for u in td)
    dev_test=sum(bounds['dev'][u][1]>bounds['test'][u][0] for u in dt)
    if train_dev or dev_test:
        raise ValueError(f'{dataset}: chronological split violation: train/dev={train_dev}, dev/test={dev_test}')
    result[dataset]['temporal_check']={'users_in_train_and_dev':len(td),'users_in_dev_and_test':len(dt),'train_after_dev_violations':train_dev,'dev_after_test_violations':dev_test}
output=ROOT/'candidate_validation.json'
output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
