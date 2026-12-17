# PINNs Burgers 方程复现报告

## 摘要

本报告记录对 Raissi、Perdikaris 和 Karniadakis（2019）物理信息神经网络
（PINNs）论文中连续时间 Burgers 方程正问题与反问题的复现。实现分为两部分：

1. 直接运行上游 [`pinns-torch`](https://github.com/rezaakb/pinns-torch)
   的示例配置（固定 commit `372f10b`）；
2. 使用本仓库实现的轻量 PyTorch 代码补做 L-BFGS 训练，以更接近原论文附录
   代码的训练方式。

主要结果如下（相对 \(L^2\) 误差在整个 \(256\times100\) 网格上计算）：

| 实验 | 方法 | 相对 \(L^2\) 误差 | 参数 |
|---|---|---:|---|
| Forward | 上游示例，Adam 30,000 步 | \(2.535\times10^{-2}\) | — |
| Forward | Torch L-BFGS 从零训练 | **\(1.552\times10^{-3}\)** | 2444 次迭代 |
| Forward | 原论文报告 | \(6.7\times10^{-4}\) | L-BFGS-B |
| Inverse | 上游示例，Adam 40,000 步 | \(1.004\times10^{-2}\) | \(\lambda_1=0.996277\)，\(\lambda_2=0.003738\) |
| Inverse | Torch L-BFGS 精修 | **\(1.463\times10^{-3}\)** | \(\lambda_1=0.999270\)，\(\lambda_2=0.0031859\) |

Inverse 真值为 \(\lambda_1=1\)，\(\lambda_2=0.01/\pi\approx0.00318310\)。
精修后 \(\lambda_1,\lambda_2\) 的相对误差分别为 0.073% 和 0.087%。

## 1. 问题设定

### 1.1 Forward Burgers 方程

\[
u_t + u u_x - \frac{0.01}{\pi}u_{xx}=0,\qquad
x\in[-1,1],\quad t\in[0,0.99],
\]

初始条件与边界条件为

\[
u(0,x)=-\sin(\pi x),\qquad u(t,-1)=u(t,1)=0.
\]

参考解来自原始 PINNs 仓库的 `burgers_shock.mat`。该文件包含空间
256 个点、时间 100 个点的数值参考解；本仓库对其进行读取、重排和误差计算。

### 1.2 Inverse Burgers 方程

\[
u_t + \lambda_1 u u_x - \lambda_2 u_{xx}=0.
\]

从 2000 个随机采样的 \((x_i,t_i,u_i)\) 观测中同时恢复 \(\lambda_1\) 和
\(\lambda_2\)。为了保持参数为正，代码使用原论文和上游实现中的参数化
\(\lambda_2=e^{l_2}\)，其中 \(l_2\) 初始化为 \(-6\)，\(l_1=\lambda_1\)
初始化为 0。

## 2. 方法与实现

### 2.1 网络与损失函数

forward 与 inverse 均使用一个 2 输入、8 个隐藏层（每层 20 个神经元）、
1 个输出的全连接网络，激活函数为 \(\tanh\)。输入 \((x,t)\) 会先归一化到
\([-1,1]^2\)。网络 \(u_\theta(x,t)\) 的损失为

\[
\mathcal L =
\frac{1}{N_f}\sum_{i=1}^{N_f}
\left|\mathcal N[u_\theta](x_i^f,t_i^f)\right|^2
+\frac{1}{N_u}\sum_{j=1}^{N_u}
\left|u_\theta(x_j^u,t_j^u)-u_j\right|^2,
\]

其中 \(\mathcal N[u]=u_t+\lambda_1 uu_x-\lambda_2u_{xx}\)。forward 中
\(\lambda_1=1,\lambda_2=0.01/\pi\)，数据项来自初始/边界条件；inverse 中
\(\lambda_1,\lambda_2\) 为可学习参数，数据项来自观测点。

### 2.2 两种采样/初始化设置

为了理解上游结果与原论文的差别，代码保留了两套设置：

- `legacy`：上游 `pinns-torch` 示例的行为。forward 使用 10,000 个 LHS
  配置点、50 个初始点和 50 个边界点；inverse 从全网格中随机抽取 2000 个点。
- `paper`：尽量贴近原论文附录代码。forward 先收集初始/两侧边界上的全部
  456 个候选点，随机取 100 个作为数据点，并把全部 456 个点附加到
  10,000 个 LHS 配置点之后；网络权重使用截断正态 Xavier 初始化、偏置为零。

### 2.3 优化器

上游示例配置使用 Adam，forward 为 30,000 步，inverse 为 40,000 步。
原论文附录中的 forward 代码使用 SciPy 的 L-BFGS-B；inverse 代码先跑
10,000 步 Adam，再跑 L-BFGS-B。

本仓库的 `src/minimal_pinn.py` 支持：

- Adam；
- 由 PyTorch 提供的 L-BFGS（`torch.optim.LBFGS`，strong-Wolfe 线搜索）；
- 可选的 SciPy L-BFGS-B 包装；
- 从上游 Lightning checkpoint 载入网络权重（以及 inverse 的
  \(\lambda_1,l_2\)）。

最终采用的 L-BFGS 结果是：forward 从零训练，inverse 从上游 Adam checkpoint
继续训练。这样做的原因是上游的 forward 和 inverse 配置都没有包含原论文的
L-BFGS 阶段。

## 3. 实验环境与数据

- 环境：Windows 11，Python 3.11.9，PyTorch 2.5.1+cu121，
  NumPy 2.4.6，SciPy 1.17.1，Matplotlib 3.11.0。
- GPU：NVIDIA GeForce RTX 4070 Laptop GPU，8 GB 显存。
- 上游源码：`rezaakb/pinns-torch` commit
  `372f10b74dbb571c40a58782039a053f83850218`，完整快照在
  `upstream/pinns-torch/`，归档在
  `upstream/pinns-torch-372f10b.tar.gz`。
- 数据文件：`burgers_shock.mat`，来源为
  [`maziarraissi/PINNs`](https://github.com/maziarraissi/PINNs) 的
  `appendix/Data/burgers_shock.mat`。SHA256：
  `f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf`。
- 随机种子：所有最终实验均为 `1234`。

## 4. 实验结果

### 4.1 Forward：上游 Adam 基线

命令：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_experiment.py `
    --experiment burgers_forward --run-name burgers_forward --epochs 30000
```

结果：

| 指标 | 数值 |
|---|---:|
| 相对 \(L^2\) 误差 | \(2.5351\times10^{-2}\) |
| 最大绝对误差 | \(2.8582\times10^{-1}\) |
| 平均绝对误差 | \(2.8404\times10^{-3}\) |
| 最终 `val/loss` | \(2.4256\times10^{-4}\) |
| 训练耗时（fit） | 249.5 s |

![Forward Adam baseline](results/burgers_forward/solution_fields.png)

虽然误差图显示大部分区域已经接近参考解，但在激波附近仍有可见偏差。
训练损失曲线和完整的 30,000 行历史记录在
`results/burgers_forward/training_loss.png` 与
`results/burgers_forward/training_metrics.csv.gz` 中。

### 4.2 Forward：L-BFGS 从零训练

命令：

```powershell
.\.venv\Scripts\python.exe .\src\minimal_pinn.py --mode forward `
    --steps 0 --lbfgs-steps 20000 --sampling legacy --init xavier_uniform `
    --seed 1234 --output results\burgers_forward_lbfgs
```

结果：

| 指标 | 数值 |
|---|---:|
| 相对 \(L^2\) 误差 | \(1.5521\times10^{-3}\) |
| 最大绝对误差 | \(1.3459\times10^{-2}\) |
| 平均绝对误差 | \(4.7541\times10^{-4}\) |
| L-BFGS 迭代次数 | 2444 |
| L-BFGS 函数评估次数 | 2665 |
| 训练耗时 | 69.0 s |

![Forward L-BFGS](results/burgers_forward_lbfgs/solution_fields.png)

relative L2 误差相对上游 Adam 基线下降约 16.3 倍。与原论文报告的
\(6.7\times10^{-4}\) 相比仍高约 2.3 倍，属于同一数量级，但没有完全吻合。

### 4.3 Inverse：上游 Adam 基线

命令：

```powershell
.\.venv\Scripts\python.exe .\scripts\run_experiment.py `
    --experiment burgers_inverse --run-name burgers_inverse --epochs 40000
```

结果：

| 指标 | 数值 |
|---|---:|
| 相对 \(L^2\) 误差（\(u\)） | \(1.0043\times10^{-2}\) |
| 最大绝对误差 | \(1.0889\times10^{-1}\) |
| \(\lambda_1\) | 0.996277 |
| \(\lambda_2\) | 0.003738 |
| \(\lambda_1\) 相对误差 | 0.372% |
| \(\lambda_2\) 相对误差 | 17.43% |
| 训练耗时（fit） | 191.7 s |

Adam 训练得到的 \(u\) 已经比较接近参考解，但 \(\lambda_2\) 的误差较大。
参数随训练步数的变化见
`results/burgers_inverse/parameter_evolution.png`。

### 4.4 Inverse：L-BFGS 精修

命令：

```powershell
.\.venv\Scripts\python.exe .\src\minimal_pinn.py --mode inverse `
    --steps 0 --lbfgs-steps 20000 `
    --init-checkpoint runs\burgers_inverse\checkpoints\last.ckpt `
    --seed 1234 --output results\burgers_inverse_lbfgs
```

结果：

| 指标 | 数值 |
|---|---:|
| 相对 \(L^2\) 误差（\(u\)） | \(1.4628\times10^{-3}\) |
| 最大绝对误差 | \(1.5939\times10^{-2}\) |
| \(\lambda_1\) | 0.999270 |
| \(\lambda_2\) | 0.00318588 |
| \(\lambda_1\) 相对误差 | 0.0730% |
| \(\lambda_2\) 相对误差 | 0.0872% |
| L-BFGS 迭代次数 | 1013 |
| 训练耗时 | 26.8 s |

![Inverse L-BFGS](results/burgers_inverse_lbfgs/solution_fields.png)

L-BFGS 精修把 \(u\) 的相对误差从约 1% 降到约 0.15%，把 \(\lambda_2\)
的相对误差从 17.4% 降到 0.09%。

## 5. 与论文结果的差异分析

1. **优化器不同**：上游 `pinns-torch` 的示例配置只使用 Adam，而论文附录
   forward 代码使用 L-BFGS-B。Adam 停止时，PINN 仍可能在激波附近残留
   约 \(2.5\times10^{-2}\) 的相对误差；加入 L-BFGS 后显著下降。
2. **采样方案不同**：上游 forward 配置分别取 50 个初始点和 50 个边界点，
   并且不把这 100 个点加入配置点集合；论文附录代码从 456 个初始/边界
   候选点中随机取 100 个，把全部 456 个点附在 10,000 个 LHS 配置点之后。
3. **初始化不同**：上游使用 `xavier_uniform_` 权重和 PyTorch 默认偏置；
   论文附录使用截断正态 Xavier 初始化和零偏置。
4. **实现细节不同**：原论文代码基于 TensorFlow 1/SciPy L-BFGS-B；本仓库是
   PyTorch 重新实现，且没有复刻 TF1 的随机数序列和全部训练细节。

补充实验（未作为最终结果目录保留）：

- 采用论文附录式采样和初始化、用 Torch L-BFGS 从零训练时，得到
  相对误差 \(4.426\times10^{-3}\)；
- 从上游 Adam checkpoint 做 L-BFGS 精修（forward）时，得到
  \(1.687\times10^{-3}\)；
- 这些变体说明 L-BFGS 对结果影响很大，但不同采样、初始化和优化器组合
  仍会带来明显差异。最终选用了误差最低的
  `legacy` 采样 + Torch L-BFGS 结果。

## 6. 可复现性记录

- 依赖版本记录在 `environment/requirements.txt` 和
  `environment/base-packages.txt`。
- 上游代码 commit 固定为 `372f10b`，数据文件有 SHA256 校验。
- 每个结果目录包含：
  - `metrics.json` 或 `evaluation.json`；
  - `predictions.npz`；
  - 解场图和切片图；
  - 上游结果包含 `resolved_config.yaml`、`hydra_overrides.yaml` 和压缩的
    Lightning 训练 CSV；
  - L-BFGS 结果包含训练历史、训练点和模型权重 `model.pt`。
- `scripts/reproduce_all.ps1` 提供基线和 L-BFGS 精修的完整流程；`README.md`
  给出所有完整命令。

## 7. 局限

- 只运行了单个随机种子（1234），没有做多 seed 的均值/方差统计。
- 只复现了 Burgers 方程连续时间的无噪声 forward 和 inverse，没有覆盖
  论文中的其他 PDE 和带噪声 inverse 设置。
- 本仓库 forward 最佳结果仍与论文报告的 \(6.7\times10^{-4}\) 有约 2.3 倍
  差距。
- forward 的最小化使用了 `torch.optim.LBFGS`，与原论文 TF1 代码中的
  SciPy L-BFGS-B 并非逐位等价；由于原实现依赖较老的 TensorFlow 1 和
  Python 环境，本次没有直接运行原代码。
- 训练耗时会受 GPU 型号、CUDA 驱动和是否开启其他 GPU 进程影响。

## 参考文献

1. M. Raissi, P. Perdikaris, G. E. Karniadakis,
   "Physics-informed neural networks: A deep learning framework for solving
   forward and inverse problems involving nonlinear partial differential
   equations", *Journal of Computational Physics* 378 (2019), 686–707.
   <https://doi.org/10.1016/j.jcp.2018.10.045>
2. R. Akbarian Bafghi, M. Raissi,
   "PINNs-Torch: Enhancing Speed and Usability of Physics-Informed Neural
   Networks with PyTorch", DLDE III at NeurIPS 2023.
   <https://openreview.net/forum?id=nl1ZzdHpab>
3. M. Raissi, P. Perdikaris, G. E. Karniadakis,
   original PINNs code repository,
   <https://github.com/maziarraissi/PINNs>
