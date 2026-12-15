# EP64 融合 Dispatch 两阶段发送

开发起点为 `2ac6219`。保持 AIV0 的 metadata 和权重流水、AIC 的 GEMM 流水、AIV1 的通信与 epilogue 分工。沿用 V0 通信域、Jetty、ring、peer retirement 和 `kDispatched`。宿主与设备都需要新版本代码，必须重建扩展。

| 测试选项 | MTE 首发 | 后续 URMA | AIV1 调度 |
|---|---|---|---|
| baseline | 每个跨机 peer 前两个有效 chunk | 480 B + 32 B | 原有收发穿插 |
| inline | 每个跨机 peer 第一个非空 packet 至多 8 行 | 480 B + 32 B | 两阶段 |
| so | 与 inline 一致 | 紧排 X 和 scale + 同 SQ 的 8 B SO epoch WRITE | 两阶段 |

测试入口把选项写入 `DG_DISPATCH_VARIANT`，同时显式创建带 Dispatch 区域的 V0 对称缓冲并准备 URMA。每次运行只设一个选项，所有 rank 取相同值，每组使用独立进程。JIT 把协议编号写入源代码。正常调用不设选项沿用原入口及默认策略。两阶段限 EP64、384 个 routed experts、top6、H5120、I2304、LL V0、非 packed Combine、根与 view 的 hidden 相同。

## 首波和发送

BS1024 balanced 下每个 source 给每个 expert 贡献 16 行。按消费顺序排列时每个 M256 block 取每个 source 的 4 行。首波两个 routed block 共需 8 行，MTE 直接写至第一个 packet 的前半段。每卡跨机 MTE 字节量为 56 × 8 × 5632 = 2523136。第一次 URMA 写从 slot 8 开始，止于该包边界，后续每包最多 16 行。同机仍走直接 pull。

每个 AIV1 独立完成自己的 MTE 任务，优先接收并发布首波，然后集中提交自己的后续 URMA 数据。期间保留已发出的计算任务所需的 epilogue credit 和 SQ/CQ 回收。该核发完后继续接收、重排和 Combine。没有跨核或跨 rank 的发送阶段 barrier。路由不均匀时 8 行可能不足以构成首波。遇到首个依赖后续 URMA 的行即放行该核的后续发送，避免互等。

SO 使用原 packet 空间，固定尾部 8 B 保存 epoch。每个跨机 peer 的首包前半段始终留给 MTE，避免跨轮切换首个非空 expert 时与 raw 行重叠。其余行以 5280 B 步长紧排。每个非空 URMA 片段发数据 WRITE 和 SO WRITE，最后一条请求 CQE。接收端按行读取所在包的 epoch，命中后执行 DDR barrier 再读取原始行。inline 接收端检查每行 44 个 epoch 字。MTE 前缀在两组均使用内嵌 Flag。SO 的对照同时改变编码量、解码开销和 WQE 数，结果反映整套协议成本。

## 验证

CPU 验证覆盖消费顺序、包边界、空 expert 和不均匀路由。设备离线编译入口为 `tests/dispatch_two_phase_compile.asc`，宏 `DEEP_GEMM_DISPATCH_VARIANT` 取 0、1、2，`DISPATCH_TEST_TIMER` 取 0、1。

```bash
g++ -O2 -std=c++17 -Ideep_gemm/include tests/dispatch_two_phase_cpu.cpp -o /tmp/dispatch-two-phase-cpu
/tmp/dispatch-two-phase-cpu
```

设备验证在 8 节点分别设置父进程 RANK 为节点序号，WORLD_SIZE 为 8，使用同一个 MASTER_ADDR 和 MASTER_PORT。每节点启动一个父进程。

```bash
python3 tests/test_mega_moe.py --dispatch-variant inline --num-processes 8 \
  --hidden 5120 --intermediate-hidden 2304 --num-experts 384 --num-topk 6 \
  --num-tokens 1024 --num-shared-experts 1 --routing balanced \
  --num-correctness-tests 2 --skip-prof --clock-align 1 --timer-dir /dev/shm/dispatch-inline-trace
```

先检验连续交替输入和 skew，验证所有 rank 的输出、零死锁和跨轮复用，再查看各核发送与首波发布的时序。独立通信基线的带宽不能代替融合算子实测。
