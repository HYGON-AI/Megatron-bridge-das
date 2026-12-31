# Qwen4-35B-A3B

## Supported
| Task | Hardware | Recipe | Precision |
|:----:|----------|--------|-----------|
| SFT | BW1000, 64 GPUs | `qwen4_35b_a3b_sft_64gpu_bw1000_bf16_config` | BF16 Adam |
| SFT | BW1101, 16 GPUs | `qwen4_35b_a3b_sft_16gpu_bw1101_bf16_config` | BF16 Adam |
| SFT | BW1300, 16 GPUs | `qwen4_35b_a3b_sft_16gpu_bw1300_bf16_config` | BF16 Adam |


BW1101 上的 Numina 纯文本训练请直接参阅第 5 节。下文第 2 至 4 节用于图文 SFT。

## 1、环境准备

### 1.1 [光源社区](https://developer.sourcefind.cn/servicelist)拉取HCU基础docker镜像

### 1.2 创建容器

参考命令如下（请按需修改，正确挂载工作目录，修改正确镜像名称）：

```shell
docker run -it \
       --name megatron-bridge_test \
       --shm-size=64G \
       --device=/dev/kfd \
       --device=/dev/mkfd \
       --device=/dev/dri \
       --cap-add=SYS_PTRACE \
       --security-opt seccomp=unconfined \
       --ulimit memlock=-1:-1 \
       --ipc=host \
       --network=host \
       --workdir=/workspace \
       --privileged \
       -v /opt/hyhal:/opt/hyhal:ro \
       -v /home:/home \
       REPOSITORY:TAG \
       /bin/bash
```

### 1.3 拉取代码仓

```shell
cd /workspace

git clone --recurse-submodules -b dev https://github.com/HYGON-AI/Megatron-bridge-das.git
```

### 1.4 安装依赖

```shell
cd /workspace/Megatron-bridge-das
pip install -r examples_hcu/requirements.txt
```

## 2、数据处理

### 2.1 sft

#### 数据集下载
```shell
MEGATRON_PATH=/workspace/Megatron-bridge-das
cd ${MEGATRON_PATH}
export PYTHONPATH=${MEGATRON_PATH}/src:${MEGATRON_PATH}/3rdparty/Megatron-LM:${PYTHONPATH:-}

modelscope download --dataset AI-ModelScope/Recap-DataComp-1B --local_dir /workspace/Recap-DataComp-1B data/preview_data/preview-00000-of-00001.parquet

img2dataset --url_list /workspace/Recap-DataComp-1B/data/preview_data/preview-00000-of-00001.parquet \
    --input_format parquet \
    --url_col url \
    --caption_col re_caption \
    --output_format webdataset \
    --output_folder /workspace/recap_webdataset \
    --processes_count 2 \
    --thread_count 8 \
    --save_additional_columns '["org_caption"]' \
    --image_size 512

python examples_hcu/data_preparation/rename_webdataset_uid32.py \
    --src-dir /workspace/recap_webdataset \
    --dst-dir /workspace/recap_webdataset_uid32

python tutorials/data/datacomp/prepare_datacomp_energon.py \
    --source-dir /workspace/recap_webdataset_uid32 \
    --output-dir /workspace/recap_webdataset_uid32/recap_energon \
    --maximum-samples 1000000 \
    --minimum-train-samples 1 \
    --max-samples-per-tar 10000 \
    --validation-fraction 0 \
    --num-workers 2
```

## 3、模型准备

```shell
pip install modelscope

modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /workspace/Qwen4-35B-A3B
```

或者[点击链接](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/files)，手动下载模型文件，上传至`/workspace`路径下。

## 4、启动任务

### 4.1 参数填写

（1）配置hostfile文件

进入`/workspace/Megatron-bridge-das/examples_hcu/qwen4_35b_a3b`，填写`hostfile`文件，示例如下（多个节点填写多行）

```shell
127.0.0.1
127.0.0.2
```

可以填写节点ip或者节点主机名。

（2）根据任务填写脚本变量并执行

#### sft
```shell
docker exec -it "your container name" bash
cd /workspace/Megatron-bridge-das/examples_hcu/qwen4_35b_a3b

PORT=${PORT:-12345} # Set the SSH port by running /usr/sbin/sshd -p <port> inside the Docker container on each node. For example: /usr/sbin/sshd -p 12345
DATA_PATH=${DATA_PATH:-/path/to/recap_energon}
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/path/to/Qwen4-35B-A3B}
LOCAL_CORE_PATH=${LOCAL_CORE_PATH:-/path/to/Qwen4-35B-A3B-core-vl}

./train_qwen4_35b_a3b_sft.sh <RECIPE> <MODE> [HOSTFILE] [NODES]

RECIPE: SUPPORTED_RECIPES in train_qwen4_35b_a3b_sft.sh
MODE: dryrun or sft # 配置dryrun时不需要再跟HOSTFILE和NODES参数
HOSTFILE: path to hostfile
NODES: The number of nodes you use
```

## 5、BW1101 双机 16 卡纯文本训练

使用第 1 节的环境和仓库固定的 Megatron Core 子模块。纯文本入口直接加载 HF 权重，
请在干净的检出目录中运行，跳过图文 SFT 的数据转换、权重转换和补丁步骤。
要求 Transformers 支持 `qwen4_exp`，PyTorch 的 `checkpoint` 支持 `early_stop=False`。
如果本地权重使用旧版 `qwen4_moe` 名称，入口会临时转换配置并链接原始 safetensors 文件。
`--model` 优先于图文脚本的 `LOCAL_HF_PATH` 设置。

### 5.1 准备固定输入

在每个全局 rank 上保存同一轮数据加载器产生的 CPU 张量。以 Numina 文本为例，
每个 rank 的前 24 行可用于 12 步训练。两次训练复用完全相同的文件，目录中应有
`0.pt` 到 `15.pt`。以下示例在已有的文本打包数据加载器上执行一次。

```python
from itertools import islice
from pathlib import Path

import torch


def save_inputs(loader, directory, rank, steps=12):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    keys = ("tokens", "labels", "position_ids", "cu_seqlens", "cu_seqlens_padded")
    rows = [{key: batch[key].detach().cpu().clone() for key in keys}
            for batch in islice(loader, 2 * steps)]
    if len(rows) != 2 * steps:
        raise ValueError("Need two packed rows per rank and step")
    torch.save(rows, path / f"{rank}.pt")
```

每行最多 8192 个位置。示例输入约定如下。

| 张量 | 形状 | 内容 |
| --- | --- | --- |
| `tokens` | `[T]` | 输入 token ID |
| `labels` | `[T]` | 已移位的 int64 目标 ID，忽略位置和右侧填充均为 -100 |
| `position_ids` | `[3, T]` | 文档内位置，纯文本使用第一行 |
| `cu_seqlens` | `[文档数 + 1]` | 从 0 开始的有效长度前缀和 |
| `cu_seqlens_padded` | `[文档数 + 1]` | 包含文档右侧填充的长度前缀和，最后一个值为 T |

### 5.2 依次运行基线和优化

每台机器分别执行以下命令。两台机器使用相同的主节点地址和端口，按集群配置设置网卡和通信环境。
如需使用单独检出的同版本 Core，可以指定 `MCORE_PATH`。已有 Python 环境可设置
`UV_NO_PROJECT=1` 和 `UV_PYTHON` 指向对应解释器。

```shell
cd /workspace/Megatron-bridge-das/examples_hcu/qwen4_35b_a3b
export MASTER_ADDR=192.0.2.1 MASTER_PORT=29501  # 替换为节点 0 的地址
export NODE_RANK=0                            # 另一台设为 1
args=(--model /workspace/Qwen4-35B-A3B --data /workspace/numina-packed --steps 12 --allocator-gib 84)
bash train_qwen4_35b_a3b_sft.sh packed baseline "${args[@]}"
```

基线结束后，在两台机器上执行下列命令。需安装 HCU 版 TileLang、`fla_cuda` 和 `flash_attn`，
并将包含 `PackedAllToAllDispatcher` 和 `packed_linear_cross_entropy` 的
[Megatron-LM-das](https://github.com/HYGON-AI/Megatron-LM-das) 仓库根目录加入模块搜索路径。

```shell
export PYTHONPATH="/workspace/Megatron-LM-das:${PYTHONPATH:-}"
bash train_qwen4_35b_a3b_sft.sh packed optimized "${args[@]}"
```

两组都使用 BF16、Adam（学习率 5e-7）、TP/PP/CP 为 1、EP 为 8、全局批量 32，
并对每层做非重入式激活重计算。基线分两次处理每个 rank 的两行数据，使用原始模型和算子。
优化模式合并这两行并保留文档边界，对 QSA 前缀使用因果注意力，稀疏尾部沿用索引选择结果，
启用原生 GDN、逆向路由和分块交叉熵。可分别用 `--no-merge` 和 `--no-inverse-routing` 关闭合行和逆向路由。
`--allocator-gib` 只限制 PyTorch 缓存分配器，设备总显存还包括通信和算子工作区。

每次训练从同一份权重开始，执行真实的优化器更新，不保存检查点。
用 rank 0 的 `STEP` 日志核对每步的 `tokens`、`labels`、`pad` 和 `docs`。
比较第 4 至 12 步时，将有效 token 总量除以这些步的总耗时，排除前 3 步的编译和预热开销。

### 5.3 叠加已有的 Qwen4 HCU 补丁（可选）

完成第 5.2 节的对照后，可在独立的干净副本中测试本目录已有的
`qwen4_35b_a3b.patch`。该补丁会在 HIP 上为符合条件的输入启用 Triton 归一化路径，
同时包含图文配方和权重适配等改动。纯文本验证只需应用这一份补丁。

在每份代码副本的仓库根目录执行一次，沿用第 5.2 节的环境变量和 `args`。
若两台机器共享同一个代码目录，补丁只需应用一次，训练命令仍需每台机器各执行一次。

```shell
example=examples_hcu/qwen4_35b_a3b
git apply --check "$example/qwen4_35b_a3b.patch"
git apply "$example/qwen4_35b_a3b.patch"
bash "$example/train_qwen4_35b_a3b_sft.sh" packed optimized "${args[@]}"
```

对比时保持权重、数据、分配器上限和 BLAS 库一致。补丁会修改模型源码，
请将这组结果单独记录，重新测量基线时使用未打补丁的副本。
