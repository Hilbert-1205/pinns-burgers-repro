# PINNs 复现：Burgers 方程的连续时间 Forward 与 Inverse 问题

本仓库复现 Raissi, Perdikaris, Karniadakis (2019) *Physics-informed neural
networks* 中连续时间 Burgers 方程的两个实验：

- **Forward**：在给定初边值条件下求解 \(u(t,x)\)；
- **Inverse**：从 2000 个 \(u(t,x)\) 观测中恢复方程系数
  \(\lambda_1,\lambda_2\)。

复现基于 [`rezaakb/pinns-torch`](https://github.com/rezaakb/pinns-torch)
的固定快照（commit `372f10b`），并提供一个依赖较少的独立 PyTorch
实现 [`src/minimal_pinn.py`](src/minimal_pinn.py)，用于补齐原论文使用的
L-BFGS 训练阶段。

## 结果摘要

| 实验 | 方法 | 相对 L2 误差 | 参数 / 备注 |
|---|---|---|---|
| Forward | 上游示例，Adam 30,000 步 | 2.535e-2 | val/loss = 2.426e-4，249.5 s |
| Forward | L-BFGS 从零训练（本仓库） | **1.552e-3** | 2444 次迭代，69.0 s |
| Forward | 原论文报告 | 6.7e-4 | L-BFGS-B |
| Inverse | 上游示例，Adam 40,000 步 | \(u\): 1.004e-2 | \(\lambda_1=0.996277\)，\(\lambda_2=0.003738\)，191.7 s |
| Inverse | L-BFGS 精修（本仓库） | \(u\): **1.463e-3** | \(\lambda_1=0.999270\)，\(\lambda_2=0.0031859\)，26.8 s |

Inverse 真值：\(\lambda_1=1\)，
\(\lambda_2=0.01/\pi\approx 0.00318310\)。精修后两个参数的相对误差分别为
0.073% 和 0.087%。

> 本仓库最好 forward 结果仍比原论文报告的 \(6.7\times 10^{-4}\) 高约
> 2.3 倍；原因、差异和限制见 [report.md](report.md)。

Forward 解场（精确解、L-BFGS 预测、绝对误差）：

![Burgers forward](results/burgers_forward_lbfgs/solution_fields.png)

Inverse 精修结果：

![Burgers inverse](results/burgers_inverse_lbfgs/solution_fields.png)

## 仓库结构

```text
pinns-repro/
├─ src/minimal_pinn.py        # 独立 PyTorch 实现（Adam / L-BFGS / 论文式采样）
├─ scripts/
│  ├─ setup_env.ps1           # 创建 .venv 并安装固定版本依赖
│  ├─ download_data.py        # 下载 Burgers 数据并校验 SHA256
│  ├─ run_experiment.py       # 运行上游 pinns-torch 示例
│  ├─ evaluate_burgers.py     # 上游结果 → 图表 / 指标
│  ├─ evaluate_minimal.py     # 最小实现结果 → 图表 / 指标
│  ├─ check_env.py            # 环境检查
│  └─ reproduce_all.ps1       # 完整复现流水线
├─ upstream/pinns-torch/      # 固定上游源码快照（含其 BSD-3 LICENSE）
├─ results/                   # 图表、指标、预测数组、配置
├─ report.md                  # 详细复现报告
├─ ATTRIBUTION.md             # 来源、上游 commit、数据与许可证
└─ environment/               # 固定依赖清单与基础环境记录
```

## 复现步骤

### 1. 环境

基础 Python 环境需提供带 CUDA 的 PyTorch，以及其他基础科学计算包。
本仓库实际使用的版本列在
[`environment/base-packages.txt`](environment/base-packages.txt)。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
.\.venv\Scripts\python.exe .\scripts\download_data.py
.\.venv\Scripts\python.exe .\scripts\check_env.py
```

`setup_env.ps1` 使用
[`environment/requirements.txt`](environment/requirements.txt) 中的固定版本，
优先使用 `uv`，没有 `uv` 时退回 `pip`。它不会覆盖基础环境中的 PyTorch。

### 2. 上游示例基线

```powershell
# Forward: Adam 30,000 步
.\.venv\Scripts\python.exe .\scripts\run_experiment.py `
    --experiment burgers_forward --run-name burgers_forward --epochs 30000
.\.venv\Scripts\python.exe .\scripts\evaluate_burgers.py `
    --run-dir runs\burgers_forward --results-dir results\burgers_forward `
    --mode forward

# Inverse: Adam 40,000 步
.\.venv\Scripts\python.exe .\scripts\run_experiment.py `
    --experiment burgers_inverse --run-name burgers_inverse --epochs 40000
.\.venv\Scripts\python.exe .\scripts\evaluate_burgers.py `
    --run-dir runs\burgers_inverse --results-dir results\burgers_inverse `
    --mode inverse
```

> `run_experiment.py` 不会覆盖已存在的 `runs/<run-name>`；重跑时请换一个
> run name。

### 3. L-BFGS 精修（本仓库的主要结果）

Forward 使用独立实现从头训练；Inverse 从上游 Adam checkpoint 继续。

```powershell
# Forward: L-BFGS 从零训练
.\.venv\Scripts\python.exe .\src\minimal_pinn.py --mode forward `
    --steps 0 --lbfgs-steps 20000 --sampling legacy --init xavier_uniform `
    --seed 1234 --output results\burgers_forward_lbfgs
.\.venv\Scripts\python.exe .\scripts\evaluate_minimal.py `
    --result-dir results\burgers_forward_lbfgs --mode forward

# Inverse: 从 runs\burgers_inverse 的 checkpoint 继续
.\.venv\Scripts\python.exe .\src\minimal_pinn.py --mode inverse `
    --steps 0 --lbfgs-steps 20000 `
    --init-checkpoint runs\burgers_inverse\checkpoints\last.ckpt `
    --seed 1234 --output results\burgers_inverse_lbfgs
.\.venv\Scripts\python.exe .\scripts\evaluate_minimal.py `
    --result-dir results\burgers_inverse_lbfgs --mode inverse
```

也可以直接运行 `.\scripts\reproduce_all.ps1` 执行上面两套基线和精修流程。

### 4. 为什么有额外的 L-BFGS 阶段

上游 `pinns-torch` 的示例配置只用 Adam。原论文附录代码则使用
L-BFGS-B，并采用了不同的采样和初始化设置。这是上游 Adam 基线与论文
报告值之间差距的主要来源之一。本仓库在 `minimal_pinn.py` 中同时保留了
上游式采样（`legacy`）和论文附录式采样（`paper`），以及
Adam、Torch L-BFGS 和 SciPy L-BFGS-B 选项。报告里记录了最终使用的设置
和差异分析。

### 环境注意点

- 在 2026 年的 PyPI 上，未固定版本的 `pyDOE` 会解析到 `pydoe==1.8.0`，
  其导入名是 `pydoe`；而 `pinns-torch` 需要 `from pyDOE import lhs`。
  因此本仓库固定 `PyDOE==0.3.8`。
- Windows 的 GBK 控制台会让 Lightning/Rich 的进度条因 Unicode 字符报错。
  `run_experiment.py` 中关闭了 Rich 进度条并设置 UTF-8 环境。
- 数据文件 `burgers_shock.mat` 不提交到 git，由 `download_data.py` 下载并
  校验（SHA256
  `f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf`）。
- 本仓库在 Windows 11、Python 3.11.9、PyTorch 2.5.1+cu121、
  RTX 4070 Laptop 8 GB 上运行。
- 结果 JSON、评估文件和模型元数据中的路径均以仓库根目录为基准保存，
  不写入本机绝对路径；运行脚本也会继续使用相对路径。

## 引用与许可

- Raissi, Perdikaris, Karniadakis (2019), *Journal of Computational
  Physics* 378:686–707,
  <https://doi.org/10.1016/j.jcp.2018.10.045>。
- Akbarian Bafghi, Raissi (2023), *PINNs-Torch*,
  <https://openreview.net/forum?id=nl1ZzdHpab>。
- 上游源码：BSD-3-Clause；本仓库自有脚本与报告：MIT。
  详见 [ATTRIBUTION.md](ATTRIBUTION.md) 和两个许可证文件。
