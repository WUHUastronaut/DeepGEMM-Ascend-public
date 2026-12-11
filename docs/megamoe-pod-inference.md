# 推理模型替换 MegaMoE 指南

适用于已接入原仓 `deep_gemm` 的推理模型。目标是在同一个 Python worker 中用原仓执行 GEMM、Attention、Gate 等算子，用 `deep_gemm_pod` 执行 baimangmang3 的 Ascend MegaMoE。本分支只在打包时将现有 `deep_gemm/` 源码映射为 `deep_gemm_pod`，并在构建目录中筛选 MegaMHC、MegaMoE 及其依赖。仓库源码和原有接口保持完整。

**EP64 低延迟 decode 的所有 BS 均固定使用 URMA V0 Combine。** 小 BS、非标准行数和大桶都用同一套配置。使用本分支构建的 wheel 时，在模型里用 `import deep_gemm_pod`，然后按[第 4 节](#urma-combine)创建 buffer、建链和调用。

<a id="pod-install"></a>

## 1. 将 POD 安装到模型 worker 的 Python 环境

在本分支根目录使用现有 `setup.py` 出包。构建容器需已配置与目标 worker 匹配的 CANN、torch、torch_npu，以及 `setuptools`、`wheel`、`tree-sitter`、`tree-sitter-cpp` 和支持 C++20 `<format>` 的编译器。

```bash
git submodule update --init --recursive -- third-party/deep-jit third-party/magic_enum
source "${CANN_ENV_FILE:-/usr/local/Ascend/cann/set_env.sh}"
wheel_dir="$(mktemp -d)"
DG_USE_LOCAL_VERSION=0 python setup.py bdist_wheel --dist-dir "$wheel_dir" &&
    python -m pip install --no-deps --force-reinstall "$wheel_dir"/deep_gemm_pod-*.whl
```

默认 CANN 脚本路径与仓库八机用例一致。其他安装路径可提前设置 `CANN_ENV_FILE`。构建使用当前 Python 和已加载的 CANN 环境。独立输出目录只包含本次 wheel。将该 wheel 复制到其他 worker 后，用各自的 Python 执行同一条安装命令，将路径换为该文件的实际路径。`--force-reinstall` 可更新同版本的旧 POD 包；`--no-deps` 沿用现有 torch 和 torch_npu。

此 wheel 保持 `deep_gemm_pod` 包名，只提供 MegaMHC、MegaMoE，以及所需的 buffer、权重转换、运行时配置、通信和计时辅助功能。包内保留这两个算子的 JIT 头文件及其传递依赖；不再复制整个 `csrc/`、其他算子的头文件、`testing/`、TileLang 实现和无关 Python 模块，也不再依赖 TileLang。仓库中的其他算子源码仍保留。

POD 的设备 kernel 使用 `deep_gemm_pod` 命名空间。profiling 导出的 C++ 符号名包含 `deep_gemm_pod`，解码后分别为 `deep_gemm_pod::mega_mhc::mega_mhc_kernel<...>` 和 `deep_gemm_pod::mega_moe::mega_moe_impl<...>`。

两个算子仍按实际调用进行 JIT 编译，运行环境需要匹配的 CANN 编译工具链。这次只精简 wheel 的源码范围，无需预先指定模型参数、缓存目录或输入 wheel。其他算子（例如 `bf16_gemm_nt`、`bf16_mega_gate` 和 attention）不由此包提供，模型中相关调用继续使用原 `deep_gemm` 包。

从源码目录外验证安装结果：

```bash
python -c 'import deep_gemm_pod; print(deep_gemm_pod.__version__, deep_gemm_pod.__file__)'
```

多机部署将同一份 `deep_gemm_pod-*.whl` 安装到各 EP worker，核对 SHA256 和 Python ABI、torch、torch_npu、CANN 环境；重启 worker 后重新创建 buffer 和捕获执行图。原仓 `deep_gemm` 可继续保留。

## 2. 在模型的三个位置切换包名

仅使用 MegaMHC、MegaMoE 的模块，导入 POD 包：

```python
import deep_gemm_pod
```

同一模块还使用原仓的 GEMM、Attention、Gate 等算子时，分别导入两个包：

```python
import deep_gemm
import deep_gemm_pod
```

MegaMHC 使用 `deep_gemm_pod.mega_mhc(...)`，MegaMoE 同步替换下表三个调用点。其他算子继续通过 `deep_gemm` 调用。

| 模型位置 | 原调用 | 替换后的调用 |
| --- | --- | --- |
| 通信 buffer 管理器，包括 base 和各层的 view | `deep_gemm.SymmBuffer(...)` | `deep_gemm_pod.SymmBuffer(...)` |
| 加载权重后的格式转换，包括 routed experts 和 shared expert | `deep_gemm.transform_weights_for_mega_moe(...)` | `buf.transform_weights(...)`（`buf` 为 POD buffer） |
| 推理 forward 或初始化时保存的函数指针 | `deep_gemm.fp8_fp4_mega_moe` | `deep_gemm_pod.fp8_fp4_mega_moe` |

替换后按第 4 节配置 buffer 和 decode forward。POD 当前的 Ascend 接口为 `mma_type='fp8xfp4'`、`activation='swiglu'`，通过 buffer 的 `input_dtype` 准备路由权重，通过 forward 的 `x_A4` 选择 routed A8W4 或 A4W4；两种模式的 shared expert 均使用 A8W8。模型中独立的 GPU 或 BF16 MegaMoE 分支继续调用它们原本的后端。[POD 接口实现](../deep_gemm/mega/inference.py)

**接口差异。** 已验证环境的旧 fork 额外提供 `dispatch_phase_trace` 和 `SymmBuffer(dispatch_urma_write=...)`，本包不支持这些扩展，显式传 `None` 或 `False` 仍会报未知关键字。未使用专用功能时移除对应关键字；依赖旧 Dispatch URMA WRITE 的模型需另行迁移。它与本包支持的 Combine URMA 不同。

选定 NPU 后，如果模型显式配置核数，调用 `deep_gemm_pod.set_num_sms(num_sms)`，其中 `num_sms` 沿用模型或部署环境的实际配置；仅设置原仓的运行时值不会配置 POD。JIT 使用包名区分缓存键，`DG_JIT_*` 环境变量仍为进程级默认配置。

**Buffer 必须从分配到消费都属于同一个库。** POD 有自己的原生 `SymmBuffer` 类型。已有 EP process group 可以直接传给 POD。若管理器同时缓存原仓和 POD 的 buffer，应按后端分别缓存，POD view 的 `base=` 只能取自 POD。量化应写入当前 POD buffer 的 `x/x_sf`，Gate 应写入同一 buffer 的 `topk_idx/topk_weights`，随后把这个 buffer 传给 POD forward。只换 forward、继续传旧 buffer，会让输入和原生句柄来自不同后端。

## 3. DeepInfer / DeepSeek V4.1 Flash 的具体改点

以下以 DeepInfer `68f0edb` 为例。目录是相对模型仓库根目录的路径。已有派生版本可按符号名定位。

| 文件和符号 | 建议修改 |
| --- | --- |
| `deepinfer/model_executor/parallel_utils/userbuffer.py` 的 `_UserBufferManager.allocate_sym_buffer()` | 在 NPU MegaMoE 分支用 `deep_gemm_pod.SymmBuffer(**spec._asdict(), base=base)` 创建 buffer，并同步调整类型标注。根 buffer 传入与路由模式相符的 `input_dtype`，view 继承根 buffer 的 dtype。 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` 的 `_convert_mega_moe_weight()` | 在 NPU 量化权重分支用 `buf.transform_weights((src_l1, src_l1.sf), (src_l2, src_l2.sf))`。现有 `post_load_weights()` 会分别转换路由专家和共享专家，两处都应使用这个分支。 |
| 同一文件中给 `self.mega_moe_func` 赋值的位置 | NPU FP8 激活路径绑定到 `deep_gemm_pod.fp8_fp4_mega_moe`。原有 forward 继续调用 `self.mega_moe_func`，共享专家权重、EPLB 计数、activation clamp 和 decode 的 `low_latency=True` 均可沿用；每次 decode forward 还需显式传入 `combine_urma=True`。 |
| 同一文件的激活准备和 Gate 调用 | 用 `self.sym_buffer.mhc_outputs(tokens, use_a4=use_mxfp4)` 给 mHC 提供输出位置；将其中的 `y_fp4` 作为 MegaMoE 的 `x_A4`，将 Gate 输出写入同一个 buffer。Gate 算子本身仍可用 `deep_gemm.bf16_mega_gate`。 |

如果一份模型代码同时用于 GPU 和 NPU，把 `import deep_gemm_pod` 放在已有的 `PLATFORM.is_npu` 条件内。如果原模型显式用 `set_num_sms()` 限制 MegaMoE 可用核数，进入和退出对应上下文时也要设置、恢复 POD 自己的值。两套库分别维护运行时状态。[DeepInfer buffer 管理](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/parallel_utils/userbuffer.py) · [DeepInfer 权重准备与 forward](https://github.com/deepseek-ai/DeepInfer/blob/68f0edb/deepinfer/model_executor/models/v4_modules/mlp.py)

<a id="urma-combine"></a>

## 4. 所有 BS 的低延迟 decode 固定使用 URMA V0

适用场景为 DeepSeek V4.1 Flash、8 机 × 8 rank 的 EP64 低延迟 decode。BS 按每个 rank 实际传入算子的 token 行数计算。所有受支持的行数均走 V0，例如 1、8、16、32、64、128、192、256、512、768 和 1024。填充后也按相同配置运行。低延迟接口要求每个 rank 最多 4096 行、同一 token 的 top-k 专家互异。

**初始化和捕图。** 创建普通布局的根 buffer，将 `union_sync` 和 `union_port_ids` 都设为 `None`。下面的 `rank_hosts` 假设同一主机的 8 个 EP rank 连续编号；其他排列请按 EP rank 顺序填写真实主机 ID。所有 rank 按相同顺序，在捕图前为每个独立根 buffer 建链一次。供各层或捕获桶复用的 view 应通过 `base=base` 继承这个根 buffer 的布局和通道。

```python
import torch
import deep_gemm_pod

# 所有 EP rank 使用相同的 use_mxfp4。
dtype = torch.int8 if use_mxfp4 else torch.float8_e4m3fn
base = deep_gemm_pod.SymmBuffer(
    group, 384, max_tokens_per_rank, 6, 5120, 2304,
    num_shared_experts=1, input_dtype=dtype, union_sync=None, union_port_ids=None,
)
rank_hosts = [rank // 8 for rank in range(group.size())]
base.prepare_combine_urma(rank_hosts)

# 示例使用根 buffer；模型若使用 view，此处和 forward 均使用该模型的 view。
buf = base
routed_w1, routed_w2 = buf.transform_weights(raw_w1, raw_w2)
shared_w1, shared_w2 = buf.transform_weights(raw_shared_w1, raw_shared_w2)
```

**每次前向。** 使用本次 forward 的 buffer 接收 mHC 和 Gate 输出。每个 rank 在 eager 和图捕获时均显式传入以下两个开关。移除模型侧按 BS 选择 buffer 或通信方式的分支，包括 V5 大桶、MTE 回退以及自动选路的 token 阈值。

```python
quant = buf.mhc_outputs(tokens, use_a4=use_mxfp4)
deep_gemm_pod.mega_mhc(**mhc_args, **quant)
buf.topk_idx[:tokens].copy_(expert_ids)
buf.topk_weights[:tokens].copy_(routing_weights)
deep_gemm_pod.fp8_fp4_mega_moe(
    y, routed_w1, routed_w2, buf, shared_w1, shared_w2,
    x_A4=quant["y_fp4"], low_latency=True, combine_urma=True,
)
```

`tokens` 是本 rank 本次调用的输入行数。A8W4 时 `quant["y_fp4"]` 为 `None`。A4W4 时 mHC 同时生成 MXFP8 `[T,H]` 和打包的 MXFP4 `[T,H/2]`，两份激活各有独立的 `int16 [T,H/64]` scale。路由专家读取 MXFP4，共享专家继续读取 MXFP8。模式切换时用对应 dtype 的根 buffer 和从原始权重转换出的权重。

主模型和草稿模型顺序复用同一个根 buffer 时，根 buffer 必须容纳所有 view 的工作区及 Combine bank。各 view 沿用根 buffer 的 bank 布局，可使用不同的 top-k 和专家数。所有 EP rank 按相同顺序执行主模型和草稿模型调用。

这里固定的是低延迟 decode 的 Combine 通信方式。Prefill 的非低延迟调用沿用其原有配置。[本分支 Python 接口](../deep_gemm/mega/inference.py)
