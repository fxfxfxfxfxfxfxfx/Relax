# Hybrid-async 配置顾问

`hybrid_async_config_advisor.py` 面向 actor 与 rollout 使用独立 GPU 的 Hybrid-async 模式。工具先根据
Relax 的并行与 batch 约束枚举合法配置，再让 Kimi 从候选 ID 中选择。Kimi 返回的参数不会直接进入启动命令。

## 生成建议

先检查上下文和候选，不发起网络请求：

```bash
python scripts/tools/hybrid_async_config_advisor.py \
  --baseline-manifest runs/perf/2026-07-29-a800-baseline/run-manifest.json \
  --baseline-summary runs/perf/2026-07-29-a800-baseline/task21-summary.json \
  --output-dir runs/perf/hybrid-config-advisor/context \
  --dry-run
```

确认 `context.json` 后，通过环境变量提供轮换后的 Moonshot API 密钥并生成建议：

```bash
read -rsp 'Moonshot API key: ' MOONSHOT_API_KEY; echo
export MOONSHOT_API_KEY
python scripts/tools/hybrid_async_config_advisor.py \
  --baseline-manifest runs/perf/2026-07-29-a800-baseline/run-manifest.json \
  --baseline-summary runs/perf/2026-07-29-a800-baseline/task21-summary.json \
  --output-dir runs/perf/hybrid-config-advisor/recommendation
unset MOONSHOT_API_KEY
```

密钥不会写入 `context.json`、`request.json` 或 API 响应记录。工具默认调用 Kimi 开放平台的
`https://api.moonshot.cn/v1`，也可以通过 `--api-base` 显式覆盖。输出包括：

- `context.json`：脱敏后的硬件、workload、本地观测、外部证据和合法候选。
- `recommendation.json`：Kimi 选择、理由、风险和本地映射后的完整配置。
- `selected.env`：只包含本地校验过的数值型环境变量。

baseline 本身是合法候选。证据不足以支持改动时，建议状态为 `baseline_retained`，应如实报告该结论。
若非 baseline 候选在 preflight 中 OOM，可使用 `--exclude-candidate <ID>` 重新生成一次建议，并在报告中记录失败配置。

Kimi Code 订阅密钥使用独立的服务地址和模型 ID：

```bash
python scripts/tools/hybrid_async_config_advisor.py \
  --baseline-manifest runs/perf/hybrid-config-advisor/target-baseline/run-manifest.json \
  --baseline-summary runs/perf/hybrid-config-advisor/target-baseline/task21-summary.json \
  --output-dir runs/perf/hybrid-config-advisor/recommendation \
  --api-base https://api.kimi.com/coding/v1 \
  --model k3
```

若 preflight 排除了候选，后续调用保持相同输入并追加 `--exclude-candidate <ID>`。重新选择仍可返回
baseline；工具不会为了产生一份不同配置而强制排除 baseline。

提示词按 Hybrid-async 的服务时间解释指标：trainer 侧参考 log-probs、actor train 和 weight update，train wait
作为空闲信号；rollout 侧参考生成时间、engine 数和 GPU 利用率。论文加速比只用于机制解释，Kimi 输出的收益区间
始终相对本地 baseline。

## 四卡实验

四卡 wrapper 固定 Qwen3.5-9B、OpenR1MM、4 prompts x 4 responses、response cap 4096、15 step。
baseline 固定使用 actor 2 GPU TP2/CP1 和 rollout 2 GPU TP2：

```bash
TASK21_SEED=1234 bash \
  scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh baseline
```

optimized profile 从顾问输出加载配置：

```bash
TASK21_OPTIMIZED_CONFIG=runs/perf/hybrid-config-advisor/recommendation/selected.env \
TASK21_SEED=1234 bash \
  scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh optimized
```

Qwen3.5 的 Mamba `no_buffer` 策略在 radix cache 开启时会关闭 SGLang overlap scheduler。对前缀复用率很低的
RL rollout，可用独立 profile 关闭 radix cache 并启用 overlap scheduler，资源拓扑与 baseline 保持一致：

```bash
TASK21_SEED=1234 bash \
  scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh sglang-overlap
```

先隔离训练侧验证 rollout 吞吐时，使用对应的 rollout-only profiles：

```bash
TASK21_SEED=1234 NUM_ROLLOUT=3 bash \
  scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh rollout-baseline
TASK21_SEED=1234 NUM_ROLLOUT=3 bash \
  scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh rollout-sglang-overlap
```

该 profile 以 prefix cache hit rate 接近零为适用条件。报告中同时给出 rollout-only 和完整 Hybrid-async
结果，避免把推理侧加速直接等同于端到端训练加速。

正式对比使用 seed `1234` 和 `5678` 各运行一次。每次排除前 3 step，将后 12 step 划分为三个连续的
四步窗口。两套配置保持模型、数据、采样参数、有效 batch、staleness 和 checkpoint 行为一致。

主要指标为加权 response tokens/s，同时保留 step time、actor/rollout 时间、GPU 利用率、峰值显存、
loss、reward、KL、response length 和 truncated ratio。外部论文的绝对吞吐与加速比只用于解释选择依据，
最终性能结论以这四次本地运行的数据为准。
