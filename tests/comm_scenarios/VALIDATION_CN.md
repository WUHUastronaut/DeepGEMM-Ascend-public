# 通信场景验证记录

## 合入后的基础验证

[PR #1](https://github.com/WUHUastronaut/DeepGEMM-Ascend-public/pull/1)
已合入 `codex/migrate-comm-scenarios`，合并提交为 `526ad17`，功能修复提交为 `39796b5`。
PR 记录了源数据缓存读取和 SIMT 112 KiB UB 配置的修复，以及同一最终代码上 F01–F07 全部通过。
这替代了此前 F03 失败、F04/F06/F07 未运行的进度记录。

| 检查 | 已提供的结果 | 范围 |
| --- | --- | --- |
| F01、F02、F05 | 通过 | 单机 MTE WRITE/READ、机内 CTP、SIMT 多 SGE 与保护行 |
| F03、F04、F06、F07 | 通过 | 64 卡混跑、stage 合批、READ、SIMT/SIMD、跨环和 CLOS 预聚合 |
| CPU 用例及 8 节点导入 | 通过 | PR 记录为 6 项 CPU 测试通过，各节点导入通过 |

硬件环境为 Ascend950DT / CANN 9.3；基础用例使用 hidden=512、热身 1 轮、测量 1 轮。
这些结果由用户和 PR 提供，本次未重新运行设备用例，也不代表完整参数矩阵或性能验收通过。
PR 提及的一次 HCCL bootstrap 507056 / UB LINK ERROR 未复现，不记为已修复。

## 本次场景覆盖补齐

本次以 TileXR `eb1b5c1c` 为对照，补齐 READ 的 expert 发起方、连续/离散 SGE、
controls 与 paced 矩阵、小拓扑 probe、自定义 jetty 配比及 READ 源地址轮换。
普通工作负载恢复连续 SGE 默认布局；最小功能说明为 F04、F07 显式指定离散布局。
READ 的流向也已改变，因此此前同名用例的硬件结果不能直接用于这批修改。

| 检查 | 本次结果 | 证据边界 |
| --- | --- | --- |
| Python 场景测试 | 10 项通过 | 旧版 READ 行归属、搬运模拟、保护行、stage/分组、矩阵、配比、小拓扑与轮换地址边界 |
| C++ 描述符检查 | 通过 | 原有 READ/WRITE、1–4 SGE 和 SQ 跨环 CPU 检查 |
| CLI 与 Python 检查 | 通过 | 五类矩阵列表、代表性计划、Python 语法与非法拓扑参数拒绝 |
| 本次 Host / 设备编译 | 未运行 | 当前机器没有 CANN SDK / bisheng；不能用 CPU 检查替代 |
| 本次 NPU 传输 | 未运行 | 当前机器没有 Ascend NPU；旧版七项通过记录不能代替 |

READ 工作集轮换只构造地址和分配范围，短轮次不一定读完整个工作集，也不证明缓存未命中。
CLOS probe 的本地 rank 数为 3/5/6/7 时，仍可查看计划，但原生通道要求每机 rank 数为 2 的幂，运行时标为不支持。
本次不复刻 TileXR 的物理队列深度设置、WQE/CQE 字节快照或性能报表格式。

后续设备验证应使用本次完整提交和重建后的扩展，重新运行 READ 用例与连续多 SGE，
再检查两卡/两机 probe、自定义配比及源地址轮换。步骤和命令见 [README](README.md)。
