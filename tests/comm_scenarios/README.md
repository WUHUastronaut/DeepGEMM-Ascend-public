# 通信用例场景构造

在 CPU 上列出通信场景、构造每个 rank 的操作计划，并检查路由、源/目标槽位、SGE 间隙和分阶段提交边界。
仅依赖 Python 标准库，不加载 DeepGEMM 扩展、PyTorch 或 NPU runtime。

从仓库根目录执行：

```bash
python3 tests/comm_scenarios/run.py --list --suite bandwidth
python3 tests/comm_scenarios/run.py --plan --suite paced --direction read \
  --bs 256 --pack 4 --mode group32p --wait-stages 1 --rank 0
python3 -m unittest discover -s tests/comm_scenarios -p 'test_*.py' -v
```

## 场景清单

以下为 EP64 默认矩阵的条目数，表示可构造的配置数量。它们不是已执行或已通过的硬件用例数量。

| 场景族 | 构造内容 | 默认条目 |
| --- | --- | ---: |
| `bandwidth` | FullMesh、CLOS、两者混跑；READ/WRITE；BS 256/512/1024；single/SIMT/SIMD；pack 1–4；每 4/8/16/32 个 WQE 提交 | 864 |
| `controls` | CLOS 按 peer 或 expert-M-block/peer 合包；direct 与节点 gateway 预聚合；上述 BS、builder、pack 和 batch 组合 | 1152 |
| `grouped` | flat64p 与先本组 32P、再另一组对照；BS 32/64/128/256/512；READ/WRITE；pack 1–4 | 80 |
| `paced` | flat64p、group32p 中间 drain、group32p_nodrain；BS 32–1024；READ/WRITE；BF16/FP8+scale；pack 1–4；stage 间隔与合批 | 2256 |
| `probe` | CTP READ/WRITE；SIMT/SIMD；1–4 SGE；普通传输、SQ 环尾和 CQ 相位翻转的计划；小拓扑 | 56 |

普通工作负载使用单机 8 rank 或 8 机 64 rank。probe 支持 2–64 rank、每机 1–8 rank 的等规模拓扑。
`--local-world` 指定每机 rank 数，默认为 8。CLOS 的每机 rank 数为 3/5/6/7 时仍可构造计划，
输出的 `backend_constraint` 会记录已知原生通道限制；空值也不代表已经具备设备执行能力。

## 计划规则

- 每 rank 六个 expert，按旧分支的均匀路由和奇数步长生成数据。expert M-block 至多 256 行，stage 数为 `6 * ceil(BS / 256)`。
- expert rank 发起 WRITE，将数据写向 token 来源 rank；expert rank 发起 READ，从 token 来源 rank 拉取。源行、目标行和发起方保持旧用例的含义。
- `--scope expert_peer` 保持 expert M-block/peer 合包边界，`peer` 允许跨该边界合包。预聚合把跨机目标映射到节点 gateway，未构造数值归约算子。
- `--sge-layout auto` 在普通场景中使用连续 SGE，在 probe 中使用离散 SGE。`contiguous` 和 `discrete` 可显式指定；离散 SGE 本地段间安排保护行，远端范围连续。
- `--wait-stages N` 每累计 N+1 个 stage 提交一次，阶段末剩余部分也提交。group32p 的本组/另一组之间安排 drain；group32p_nodrain 保持连续计划。分组 paced 要求 BS >= 256。
- `--jetties native` 描述原生 owner 策略。`48_16`、`24_24`、`16_16`、`16_8`、`8_8`、`16_0` 或 `SIX:TWO` 描述指定的六口/两口 owner 数；SIX > 0、TWO >= 0、总数 <= 64。计划对跨机任务使用随 rank 错开的 3:1 序列，再分配到对应端点的 owner；`16_0` 全走六口。
- READ benchmark 矩阵默认构造超过 128 MiB 的最小源工作集，计算对称槽位数和总地址范围。单个计划和 probe 默认一个槽位；`--read-working-set-mib 0 128` 可列出两种配置。这里只计算地址，没有分配或访问这片设备内存。

`--list` 输出 JSONL 配置，`--plan` 输出一个 rank 的 JSON 计划。
`--bs`、`--direction`、`--pack` 等选项过滤矩阵；jetty、SGE 布局、pause、wait 和 READ 工作集选项接受多个值，展开配置组合。
paced 默认矩阵使用 single builder，显式选择 SIMT/SIMD 也可构造。`--plan` 每个选项只能选择一个值。

```bash
# 查看 READ、连续/离散 SGE、多配比与不同 stage 合批组合。
python3 tests/comm_scenarios/run.py --list --suite paced --bs 256 \
  --direction read --pack 4 --mode group32p --builder simt \
  --jetties 8:4 12:4 48_16 --pause-us 0 10 13 --wait-stages 0 1 2 \
  --sge-layout contiguous discrete --read-working-set-mib 0 128

# 两卡机内 probe，以及两机各一个 rank 的 CLOS probe。
python3 tests/comm_scenarios/run.py --plan --suite probe --world 2 --local-world 2 \
  --plane fullmesh_only --builder simt --pack 4
python3 tests/comm_scenarios/run.py --plan --suite probe --world 2 --local-world 1 \
  --plane clos_only --direction read --builder simd --pack 4 --probe wrap
```

## 七个基础功能配方

这些配方保留此前 F01–F07 的功能点，供后续设备执行器使用。下列命令只构造 rank 0 的计划。

| 配方 | 功能点 | 构造参数 |
| --- | --- | --- |
| F01 | 机内 MTE WRITE、单 SGE | `--suite bandwidth --world 8 --plane fullmesh_only --direction write --pack 1` |
| F02 | 机内 MTE READ、FP8+scale | `--suite bandwidth --world 8 --plane fullmesh_only --direction read --dtype fp8_scale` |
| F03 | 混跑 WRITE、分阶段提交、中间 drain、16+8 owner | `--suite paced --bs 256 --mode group32p --pack 4 --pause-us 10 --wait-stages 1 --jetties 16_8` |
| F04 | 混跑 READ、SIMT 离散 SGE、中间不 drain、48+16 owner | `--suite paced --bs 256 --direction read --dtype fp8_scale --mode group32p_nodrain --builder simt --sge-layout discrete --pack 4 --pause-us 10 --wait-stages 1 --jetties 48_16` |
| F05 | 机内 CTP WRITE、SIMT 4-SGE、保护行 | `--suite probe --world 8 --plane fullmesh_only --builder simt --pack 4` |
| F06 | CLOS READ、SIMD 4-SGE、SQ/CQ 跨环、六口独占 | `--suite probe --plane clos_only --direction read --dtype fp8_scale --builder simd --pack 4 --probe wrap --jetties 16_0` |
| F07 | CLOS WRITE、SIMD 离散 SGE、预聚合 | `--suite controls --plane clos_only --layout pre_aggregated --builder simd --sge-layout discrete --pack 3` |

例如查看 F04：

```bash
python3 tests/comm_scenarios/run.py --plan --hidden 512 --rank 0 \
  --suite paced --bs 256 --direction read --dtype fp8_scale \
  --mode group32p_nodrain --builder simt --sge-layout discrete --pack 4 \
  --pause-us 10 --wait-stages 1 --jetties 48_16
```

## 验证边界

CPU 测试检查原始 route 放置、READ 的 expert 行归属、搬运后接收槽、保护行、唯一写入、
pack 与 stage/分组边界、矩阵选择、端点 owner 分配、小拓扑及轮换槽地址范围。
操作表中的 `PAD_WRAP` 描述后续执行器应完成的环尾推进，CPU 测试没有执行 WQE 或消费 CQE。

所有输出都标记 `construction_only: true`。本目录没有 `--run`、设备 kernel、JIT launcher、私有 `_C` 绑定、
队列实现或通信资源管理代码。设备执行应另行接入新仓已有能力；端口/队列/内存注册的适配不属于这个构造提交。
此前其他分支的 F01–F07 硬件通过记录不验证这份纯 CPU 计划，也不代表 main 已有对应执行入口。

## 来源和范围

对照 TileXR `feat/urma-stage-pacing-merge` 的 `eb1b5c1c`：
`tools/urma_coalesce_bench/{run.py,run_grouped_32p.py,run_stage_merge.py,probe/run.py,host/plan.cpp,host/main.cpp}`。
本提交基于 DeepGEMM 的 main，只增加 `tests/comm_scenarios/` 文件。
迁移五类场景的构造逻辑；旧仓控制面、物理 SQ 深度覆盖、WQE/CQE 原始字节检查和性能报表不在迁移范围内。
