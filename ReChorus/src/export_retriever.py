import argparse
from pathlib import Path
import numpy as np
import torch
parser=argparse.ArgumentParser()
parser.add_argument('--project_root',required=True)
parser.add_argument('--dataset',choices=['ml-1m','grocery'],required=True)
args=parser.parse_args()
root=Path(args.project_root)
source=np.load(root/'datasets'/'processed'/args.dataset/'retriever_bprmf.npz')
u=source['user_embedding']; i=source['item_embedding']
user_weight=np.zeros((u.shape[0]+1,u.shape[1]),dtype=np.float32); user_weight[1:]=u
item_weight=np.zeros((i.shape[0]+1,i.shape[1]),dtype=np.float32); item_weight[1:]=i
out=Path('model')/'BPRMFImpression';out.mkdir(parents=True,exist_ok=True)
torch.save({'u_embeddings.weight':torch.from_numpy(user_weight),'i_embeddings.weight':torch.from_numpy(item_weight)},out/('BPRMF_'+args.dataset+'.pt'))
print('saved',out/('BPRMF_'+args.dataset+'.pt'),'shapes',user_weight.shape,item_weight.shape)
