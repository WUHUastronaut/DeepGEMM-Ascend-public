# EP64 Dispatch 单基线

本轮只回答一个问题。固定 balanced 路由，在所有跨机数据都采用 URMA WRITE 和内嵌 epoch 的条件下，首波何时可消费，全部数据何时检测到，折合每卡有效带宽是多少？

## 固定输入与数据流

以 bf76131 的编码和 Jetty 为基础。运行 8 机 × 8 卡，要求同机 rank 连续，BS1024、H5120、top6、384 个 routed expert，每卡 6 个 expert，每个 expert 1024 行。采用 M256，共 24 个 block。按 I2304、N256、32 个 AIC 的 routed GMM1 需求，将前两个 block 定义为首波。这里跳过 shared expert 和计算调度，首波只描述输入就绪。

1. 每源对每个全局 expert 正好贡献 16 行。用既有 balanced 路由的闭式索引，按 token 序固定源 slot，省去动态 count、目录交换和原子插入。输入 X 和 scale 每轮按 epoch、源 rank 和 token 生成独立字节串。
2. 32 个 AIV1 按 local expert 优先、跨目的 rank 推进。任务编号为 local expert × 64 + dst，owner 为编号模 32。跳过本机 8 个 rank。沿用 24 个 6-port owner 和 8 个 2-port owner，平铺 64 rank。每个 owner 使用一个 Jetty 的默认 SQ/CQ。
3. 分散的 X 和 scale 经 UB 编码到本地 GM。每个 token 含 11 组 480 B 数据和 32 B flag。每组 flag 写入四份当前 64 位 epoch。每 16 行一次连续 WRITE，每包 90112 B、一次 doorbell，最后这条 WRITE 自身请求 CQE。无独立 SO ready WRITE，保留队列空间检查和退出前 CQ 回收。
4. 32 个 AIV0 按 block 顺序各处理 8 行。同机和自身直接读，跨机从本地 inbox 读取。每行全部 44 个 flag 字匹配才解码。协议依赖每个对齐 512 B 单元内数据先于 flag 可见，需要在目标平台确认 URMA 顺序保证。CPU 测试不能证明该保证。
5. 使用原 BS1024 的 stride 17 映射，分别写入完整 X 和 scale 输出区。计时窗口内无需 GMM、Combine 或 ring 释放。跨轮由 ClockAlign 结束时的全体同步和结果收集保证复用。后续接回融合算子时仍需补动态 metadata、进度发布及消费者反压。

## 计时与验收

ClockAlign 将每个 rank 的 cycle 加上 offset，映射到 rank 0 时钟。发送入口取所有发送核最早进入时刻，发送起点取首次调用 Jetty commit 前的最早采样点，包含更新 SQ head 到敲 doorbell 的少量指令。每个接收核记录本 block 最后一个跨机 token 的全部 flag 检测通过时刻，以及本核所有行完成 MTE3 写入的时刻。跨核取最大值。顺序轮询可能晚于数据实际写入，故记录的是接收端观测时间。

| 指标 | 口径 |
|---|---|
| clos_us | 全组最晚跨机检测减最早发送起点 |
| useful_GBps | 每 rank 的 5376 × 5280 B 除以全组窗口 ns |
| encoded_GBps | 每 rank 的 5376 × 5632 B 除以同一窗口 ns，含 flag，未计链路头 |
| first_arrival_us | 全组首块跨机检测完成减发送起点 |
| first_ready_us / wave_ready_us | 全组首块 / 前两块重排完成减发送入口，包含首包打包 |
| max_gap_us | 同一个 rank 相邻 block 重排完成间隔，取所有 rank 最大值 |
| all_ready_us | 全组最晚重排完成减发送入口 |
| clock_bound_us | 两倍最大单卡校准误差估计 |

每轮 rank 0 输出 epoch-NN.json。其中 ranks 保存各 rank 的对齐 cycle，blocks_from_first_issue 保存 24 个 block 相对发送起点的最晚检测和就绪时间。每轮要求 64 rank 完整、每 rank 336 包、32 核打点完整有序、时间窗超过校准误差、6144 行输出的 X 和 scale 逐字节相等。任一失败整次作废。30 轮均做校验，前 5 轮预热，后 25 轮以每轮全组数据统计中位数、P95、最小及最大值，保存在 summary.json。先建立可复现的分布，不设调优阈值。

若 400G 表示单卡单向 400 GB/s 且包括 flag，理想下限为 30,277,632 / 400,000 = 75.69408 μs，有效上限为 375 GB/s。若 400G 的硬件口径不同，保留原始字节和时长另行换算。

## 运行

在目标 CANN 9.3 环境使用本分支重建扩展，保证八节点源码、扩展和 JIT 头一致。在每个节点执行一次以下命令。NODE_RANK 取 0–7，MASTER_ADDR 和 MASTER_PORT 指向同一 rendezvous，OUTPUT 是 rank 0 上尚不存在的结果目录。使用 torchrun 的全局 rank 约定。

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tests/dispatch_comm/run.py --output "$OUTPUT"
```

CPU 检查从仓库根目录运行。

```bash
g++ -std=c++17 -O2 -I deep_gemm/include tests/dispatch_comm/routes_cpu.cpp -o /tmp/dispatch-routes
/tmp/dispatch-routes
g++ -std=c++17 -O2 -I deep_gemm/include tests/dispatch_packet_layout_cpu.cpp -o /tmp/dispatch-packets
/tmp/dispatch-packets
python3 -m unittest discover -s tests/dispatch_comm -v
```

## Perfetto 导出

运行 `python3 tests/dispatch_comm/export_trace.py "$OUTPUT"`，校验 30 轮报告和统计一致性后，输出 25 个独立的 `perfetto/epoch-NN.json`，打印 CLOS 时长居中的实测轮次文件路径。可直接在 Perfetto 打开。以全局最早发送核入口为时间零点，概览给出 CLOS 窗口与首波就绪时间。各 rank 轨道保留发送起止、每块跨机检测与输出就绪打点。Ready intervals 是相邻块就绪间隔，不能当作独立传输耗时。
