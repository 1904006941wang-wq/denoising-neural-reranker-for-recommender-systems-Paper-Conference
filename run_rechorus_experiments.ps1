$ErrorActionPreference = 'Stop'
$src = Join-Path $PSScriptRoot 'ReChorus\src'
$python = Join-Path $PSScriptRoot 'ReChorus\.venv\Scripts\python.exe'
$tab = [char]9
Push-Location $src
try {
  & $python -c 'import torch, pandas, numpy'
  if ($LASTEXITCODE -ne 0) { throw 'Install the ReChorus Python/PyTorch environment before running experiments' }
  foreach ($dataset in @('ml-1m','grocery')) {
    & $python 'export_retriever.py' --project_root (Join-Path $src '..\..') --dataset $dataset
    if ($LASTEXITCODE -ne 0) { throw "Retriever checkpoint export failed for $dataset" }
    $common = @('--path','../../datasets/processed','--dataset',$dataset,'--sep',"$tab",'--impression_idkey','impression_id',
      '--train_max_pos_item','1','--train_max_neg_item','49','--test_max_pos_item','1','--test_max_neg_item','49',
      '--epoch','2','--early_stop','1','--batch_size','256','--eval_batch_size','512','--num_workers','0','--buffer','0',
      '--metric','NDCG,HR,MAP','--topk','5,6,10','--main_metric','NDCG@6','--random_seed','20261209','--save_final_results','0')
    & $python 'main.py' --model_name DNR --model_mode General @common --d_model 128 --num_heads 4 --num_layers 2 --lambda_c 0.3 --lambda_m 0.4 --lambda_e 1 --lambda_adv 0.1 --lambda_x 0.1 --lr 0.001 --l2 0.0001
    if ($LASTEXITCODE -ne 0) { throw "DNR run failed for $dataset" }
    foreach ($model in @('PRM','SetRank')) {
      & $python 'main.py' --model_name $model --model_mode General @common --ranker_name BPRMF --ranker_config_file dnr_bprmf.yaml --ranker_model_file ("BPRMF_{0}.pt" -f $dataset) --emb_size 128 --n_blocks 2 --num_heads 4 --num_hidden_unit 128 --lr 0.001 --l2 0.0001
      if ($LASTEXITCODE -ne 0) { throw "$model run failed for $dataset" }
    }
  }
} finally { Pop-Location }
