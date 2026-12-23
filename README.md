# DNR 论文复现项目

我选择 ICLR 2026 论文《Denoising Neural Reranker for Recommender Systems》（DNR）作为机器学习课程期末作业，尝试把论文中的去噪重排方法接入 ReChorus，并在相同候选列表上比较 DNR、PRM 和 SetRank。

## 作业内容

| 内容 | 对应文件或实现 |
|---|---|
| 推荐系统背景 | 多阶段推荐中的候选列表重排 |
| 近年机器学习会议论文 | ICLR 2026 DNR 论文，见 `paper/` |
| 采用 ReChorus 框架 | `ReChorus/src/` 中集成 DNR 模型、Reader 和 Runner |
| 至少两个同类算法 | DNR、PRM、SetRank |
| 至少两个框架数据集 | MovieLens-1M、Grocery |
| 实验结果和分析 | `results/`、`ReChorus/log/` 和 `reports/` |
| 项目说明 | 本文件 |
| 复现报告与代码仓库 | 报告见 `reports/`；GitHub 仓库：[denoising-neural-reranker-for-recommender-systems-Paper-Conference](https://github.com/1904006941wang-wq/denoising-neural-reranker-for-recommender-systems-Paper-Conference) |

课程要求中的报告篇幅为 3000 至 5000 字，并需包含背景、建模、实验分析、结论和小组分工。我已把代码仓库发布到 GitHub；提交前还要按实际分工补充组员信息，并核对篇幅和压缩包命名。

## 目录结构

```text
.
├── README.md
├── run_rechorus_experiments.ps1
├── datasets/
│   ├── raw/
│   └── processed/
├── models/
├── paper/                 论文 PDF
├── reports/               Word 报告
├── results/               指标结果和运行参数
├── scripts/
│   ├── data/              数据获取、候选生成和检查脚本
│   ├── report/            Word 报告生成脚本
│   └── validation/        模型接口冒烟脚本
└── ReChorus/
    ├── src/               框架源码及 DNR 扩展
    ├── data/              框架数据文档和示例
    ├── docs/
    ├── log/               训练文本日志
    ├── model/             训练检查点及检索器权重
    └── requirements-reproduction.lock
```

项目已包含公开原始数据和处理后的候选数据，处理数据约 2.2 GB。数据来源、文件大小和 SHA-256 校验值在 `datasets/source_manifest.json`。候选数量、标签和时间顺序检查结果在 `datasets/processed/candidate_validation.json`。

## 环境安装

已验证环境为 Windows、Python 3.11.15、CPU PyTorch 2.5.1。项目没有复制 `.venv`，需在本目录创建环境。

```powershell
py -3.11 -m venv ReChorus\.venv
.\ReChorus\.venv\Scripts\python.exe -m pip install --upgrade pip
.\ReChorus\.venv\Scripts\python.exe -m pip install -r ReChorus\requirements-reproduction.lock
```

生成 Word 报告的脚本另需 `python-docx`，可用以下命令安装：

```powershell
.\ReChorus\.venv\Scripts\python.exe -m pip install python-docx
```

如 pip 源无法解析 `torch==2.5.1+cpu`，请先按 PyTorch 官方 CPU 安装指引安装对应轮子，再安装其余锁定依赖。

## 运行流程

### 准备数据并运行实验

先从公开来源下载原始数据，训练 BPRMF 检索器并生成候选列表：

```powershell
$python = '.\ReChorus\.venv\Scripts\python.exe'
& $python '.\scripts\data\02_下载并核验公开数据.py'
& $python '.\scripts\data\03_训练检索器并生成候选.py'
& $python '.\scripts\data\04_验证共享候选列表.py'
```

数据准备完成后，启动六组实验：

```powershell
.\run_rechorus_experiments.ps1
```

### 单独重建候选集

如果只需要重建数据而暂时不运行模型，可以执行：

```powershell
$python = '.\ReChorus\.venv\Scripts\python.exe'
& $python '.\scripts\data\02_下载并核验公开数据.py'
& $python '.\scripts\data\03_训练检索器并生成候选.py'
& $python '.\scripts\data\04_验证共享候选列表.py'
```

### 运行接口冒烟检查

```powershell
.\ReChorus\.venv\Scripts\python.exe .\scripts\validation\smoke_test_rechorus.py
```

### 重新生成 Word 报告

```powershell
.\ReChorus\.venv\Scripts\python.exe .\scripts\report\08_生成规范版复现报告.py
```

Word 输出到 `reports/DNR论文复现报告_规范版.docx`。简化的 PowerShell 训练入口在项目根目录，参数清单在 `results/experiment_manifest_step6.json`。

## 实验设置与结果

所有模型共用同一候选列表、同一 BPRMF 检索器和随机种子 20261209。训练最多 2 轮，按验证集 NDCG@6 选择检查点，评价指标包括 HR、NDCG、MAP。完整参数见 `results/experiment_manifest_step6.json`，汇总表见 `results/results_step6.csv`。完整模型日志在 `ReChorus/log/`，模型检查点在 `ReChorus/model/`。

| 数据集 | 模型 | HR@6 | NDCG@6 | MAP@6 |
|---|---|---:|---:|---:|
| MovieLens-1M | DNR | 0.4121 | 0.2673 | 0.2208 |
| MovieLens-1M | PRM | 0.3117 | 0.1917 | 0.1532 |
| MovieLens-1M | SetRank | 0.3108 | 0.1905 | 0.1520 |
| Grocery | DNR | 0.6158 | 0.5516 | 0.5309 |
| Grocery | PRM | 0.3084 | 0.1936 | 0.1568 |
| Grocery | SetRank | 0.2994 | 0.1894 | 0.1540 |

## 复现范围与限制

这次结果属于在课程框架上进行的方法适配实验。每组最多训练 2 轮，且只使用一个随机种子，没有覆盖论文原实验中的全部数据、完整基线、消融、参数搜索或工业线上数据。每个 50 项候选列表都强制加入目标正例，因此指标衡量给定候选集上的重排质量，不衡量全商品库召回能力。引用结果时应同时说明这些条件。

## 主要来源

- 论文作者代码仓库：https://github.com/maowenyu-11/DNR
- ReChorus 框架及 Grocery 数据：https://github.com/THUwangcy/ReChorus
- MovieLens-1M 公共镜像：https://github.com/RecoHut-Datasets/movielens_1m
