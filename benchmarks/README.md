# 结果格式

`examples/*.json` 全部为工具测试的合成数据，不是测量。真正的原始输出先保存在被 Git 忽略的 `results/`，脱敏审查后再有选择地加入作品。

`python3 scripts/results.py validate PATH` 校验核心字段；`summarize PATH` 给出 median、nearest-rank p95、有效带宽；`compare BASELINE CANDIDATE` 只允许相同硬件、负载、环境、计时范围和数据类型，并拒绝正确性失败的结果。字段相同不保证实验公平，仍需人工核对配置与负载。

必填字段：

- `schema_version`: 1。
- `measurement_type`: `measured` 或 `synthetic_example`，不能删去此标签。
- `benchmark`, `variant`: 实验与实现名称。
- `hardware`: 至少包含 `gpu_name`, `gpu_count`；多卡时记录已脱敏的拓扑类别。
- `workload`: 完整 shape、dtype；服务实验还应记录请求集、长度、并发、rate、cache 协议。
- `timing_scope`: 例如 `kernel_only`、`request_end_to_end`，不同范围不能直接比较。
- `unit`: 固定 `ms`；`samples`: 正数、有限数值的原始样本，不是预先算好的均值。
- `correctness`: `passed` 必须为布尔值；可记录 `max_abs_error`, `atol`, `rtol`。
- `metadata`: 至少含 `environment_id`，用于关联环境快照；建议补充 commit、编译器、flags、版本、seed、warm-up、计时方法。
- 可选 `bytes_per_sample` / `work_units_per_sample`: 指**每个样本对应的工作量**，不要在多次 kernel 的平均耗时上乘错误次数。

服务 benchmark 的 TTFT、TPOT、端到端等分别建 record，或者保留官方原始格式并用独立分析脚本。不要把多个不同指标塞进同一组 `samples`。p95 算法在本工具中是 nearest-rank，可能与框架默认插值不同；比较时先对齐定义。
