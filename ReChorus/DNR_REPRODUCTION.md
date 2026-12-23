# DNR 在 ReChorus 中的适配记录

我将 ICLR 2026 论文中的 Denoising Neural Reranker（DNR）接入 ReChorus 2.0 的 impression 排序接口。处理后的每条 impression 包含 1 个正例和 49 个负例；DNR、PRM、SetRank 使用相同的 BPR 检索分数和候选排名。

## 运行实验

先按项目根目录 `README.md` 创建 Python 环境并安装 `ReChorus/requirements-reproduction.lock`。如果要从原始文件重新生成处理数据，我按以下顺序运行脚本：

```powershell
$python = '.\ReChorus\.venv\Scripts\python.exe'
& $python '.\scripts\data\02_下载并核验公开数据.py'
& $python '.\scripts\data\03_训练检索器并生成候选.py'
& $python '.\scripts\data\04_验证共享候选列表.py'
```

运行 MovieLens-1M 和 Grocery 上的六组实验：

```powershell
.\run_rechorus_experiments.ps1
```

运行接口检查：

```powershell
.\ReChorus\.venv\Scripts\python.exe .\scripts\validation\smoke_test_rechorus.py
```

## 数据与结果

我没有把原始数据和大型处理文件提交到 GitHub 仓库。克隆后先运行上面的三个数据脚本，公开原始文件会下载到 `datasets/raw/`，候选 impressions 会生成到 `datasets/processed/`。数据来源和文件摘要记录在 `datasets/source_manifest.json`，候选列表检查结果保存在 `datasets/processed/candidate_validation.json`。

生成候选列表时，我把目标正例加入每条列表。因此，HR、NDCG 和 MAP 反映的是给定候选集中的排序表现，不能说明检索器从完整商品库中召回目标商品的能力。本次每组最多训练两轮，使用一个随机种子；结果是 ReChorus 上的方法适配实验，不覆盖原论文的全部数据集和实验表格。
