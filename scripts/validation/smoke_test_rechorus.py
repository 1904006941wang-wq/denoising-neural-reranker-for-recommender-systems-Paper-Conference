import argparse, csv, shutil, tempfile, subprocess, sys, os
from pathlib import Path
import torch
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'ReChorus'/'src'))
from helpers.DNRReader import DNRReader
from helpers.DNRRunner import DNRRunner
from models.reranker.DNR import DNRGeneral
from models.reranker.PRM import PRMGeneral
from models.reranker.SetRank import SetRankGeneral

TMP=Path(tempfile.mkdtemp(prefix='dnr_smoke_',dir=PROJECT))
os.chdir(PROJECT/'ReChorus'/'src')
smoke_model_dir=PROJECT/'ReChorus'/'src'/'model'/'BPRMFImpression'
smoke_weights=smoke_model_dir/'BPRMF_smoke.pt'; smoke_config=smoke_model_dir/'smoke.yaml'
try:
    data_root=TMP/'data'; data_dir=data_root/'smoke'; data_dir.mkdir(parents=True)
    for split, offset in [('train',0),('dev',10),('test',20)]:
        with (data_dir/f'{split}.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f,delimiter='\t'); w.writerow(['user_id','item_id','time','label','impression_id','retriever_score','candidate_rank'])
            for user in (1,2):
                imp=offset+user; target=100+offset*2+user
                for rank in range(1,51):
                    item=target if rank==5 else 300+offset*2+(user-1)*50+(rank if rank<5 else rank-1)
                    score=1.0-(rank-1)/49
                    w.writerow([user,item,offset*100+user,int(rank==5),imp,score,rank])
    reader_args=argparse.Namespace(path=str(data_root),dataset='smoke',sep='\t',impression_idkey='impression_id')
    corpus=DNRReader(reader_args)
    model_args=argparse.Namespace(device=torch.device('cpu'),model_path=str(TMP/'smoke.pt'),buffer=0,num_neg=1,dropout=0.0,test_all=0,
      loss_n='BPR',train_max_pos_item=1,train_max_neg_item=49,test_max_pos_item=1,test_max_neg_item=49,
      d_model=16,num_heads=4,num_layers=1,lambda_c=0.3,lambda_m=0.4,lambda_e=1,lambda_adv=0.1,lambda_x=0.1,max_candidates=50)
    model=DNRGeneral(model_args,corpus)
    train=model.Dataset(model,corpus,'train'); train.prepare()
    dev=model.Dataset(model,corpus,'dev'); dev.prepare()
    runner_args=argparse.Namespace(train=1,epoch=2,check_epoch=1,test_epoch=-1,early_stop=1,lr=1e-3,l2=1e-5,
      batch_size=1,eval_batch_size=2,optimizer='Adam',num_workers=0,pin_memory=0,topk='5,6',metric='NDCG,HR',main_metric='NDCG@6',log_file=str(TMP/'smoke.log'))
    runner=DNRRunner(runner_args)
    loss_warm=runner.fit(train,epoch=1)
    loss_adv=runner.fit(train,epoch=2)
    metrics=runner.evaluate(dev,[5,6],['NDCG','HR'])
    # Smoke-test the built-in PRM and SetRank baseline constructors and forward passes.
    torch.save({'u_embeddings.weight':torch.zeros(corpus.n_users,16),
                'i_embeddings.weight':torch.zeros(corpus.n_items,16)},smoke_weights)
    smoke_config.write_text('emb_size: 16\ntrain_max_pos_item: 1\ntrain_max_neg_item: 49\ntest_max_pos_item: 1\ntest_max_neg_item: 49\nloss_n: BPR\n',encoding='utf-8')
    common=dict(device=torch.device('cpu'),model_path=str(TMP/'base.pt'),buffer=0,num_neg=1,dropout=0.0,test_all=0,
      loss_n='BPR',train_max_pos_item=1,train_max_neg_item=49,test_max_pos_item=1,test_max_neg_item=49,
      ranker_name='BPRMF',ranker_config_file='smoke.yaml',ranker_model_file='BPRMF_smoke.pt',tuneranker=0,
      emb_size=16,n_blocks=1,num_heads=4,num_hidden_unit=16,setrank_type='IMSAB')
    baseline_shapes={}
    for cls in (PRMGeneral,SetRankGeneral):
      base_model=cls(argparse.Namespace(**common),corpus)
      base_data=base_model.Dataset(base_model,corpus,'dev')
      batch=base_data.collate_batch([base_data[0],base_data[1]])
      pred=base_model(batch)['prediction']
      assert pred.shape==(2,50) and torch.isfinite(pred).all()
      baseline_shapes[cls.__name__]=tuple(pred.shape)
    # Exercise ReChorus main.py's dynamic model/reader/runner registration too.
    src=PROJECT/'ReChorus'/'src'
    cmd=[sys.executable,'main.py','--model_name','DNR','--model_mode','General','--path',str(data_root),
      '--dataset','smoke','--sep','\t','--impression_idkey','impression_id','--train_max_pos_item','1',
      '--train_max_neg_item','49','--test_max_pos_item','1','--test_max_neg_item','49','--d_model','16',
      '--num_heads','4','--num_layers','1','--lambda_e','0','--max_candidates','50','--epoch','1',
      '--early_stop','1','--batch_size','2','--eval_batch_size','2','--num_workers','0','--buffer','0',
      '--topk','5,6','--metric','NDCG,HR','--main_metric','NDCG@6','--save_final_results','0',
      '--model_path',str(TMP/'cli.pt'),'--log_file',str(TMP/'cli.log')]
    cli=subprocess.run(cmd,cwd=src,text=True,capture_output=True,timeout=120)
    if cli.returncode!=0: raise RuntimeError('ReChorus main.py smoke failed\n'+cli.stdout+'\n'+cli.stderr)
    assert loss_warm>0 and loss_adv>0 and all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    print({'reader_groups':len(corpus.data_df['train']),'train_loss_warmup':loss_warm,'train_loss_adversarial':loss_adv,'metrics':metrics,'baseline_forward_shapes':baseline_shapes,'main_cli_exit':cli.returncode})
finally:
    for path in (smoke_weights,smoke_config):
      if path.exists(): path.unlink()
    shutil.rmtree(TMP,ignore_errors=True)
