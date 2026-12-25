# 复现六轮推理调优

先从[结果](results.md)选择轮次。下述流程在独立目录中导出当轮新旧版本，保持当前工作区不变。若只想测试当前版本，直接使用[基准命令](../../benchmarks/README.md)。

[版本与参数](#版本与参数) · [独立进程](#独立进程) · [同进程交替](#同进程交替) · [离线汇总](#离线汇总)

## 版本与参数

每轮均在 Ascend910_9392 单卡上运行。五方软件栈见[环境指南](../guides/environment.md)。历史环境实际导入 Triton 3.2.0，pip 元数据可能显示 3.5.0。使用 `python-tl -c 'import triton; print(triton.__version__)'` 确认。毕昇版本为 15.0.5，目标为 dav-2201。

| 轮次 | 输入范围 | 旧版 | 新版 | 测量脚本版本 | 每进程预热 / 计时 |
| --- | --- | --- | --- | --- | ---: |
| [1](results.md#第一轮) | GEMM、RMSNorm、SwiGLU | `b72d52b` | `6fe00c8` | `72cd892` | 20 / 100 |
| [2](results.md#第二轮) | 小矩阵、预排布和宽行 | `6fe00c8` | `7224063` | `6ad2d44` | 20 / 100 |
| [3](results.md#第三轮) | GEMM、4096 列附近的归约 | `7224063` | `5cf1e2c` | `3e8f217` | 40 / 200 |
| [4](results.md#第四轮) | 11 种 GEMM 形状 | `5cf1e2c` | `7d609df` | `03a8177` | 40 / 200 |
| [5](results.md#第五轮) | 16 种 GEMM 形状 | `7d609df` | `62f9e35` | `64484f6` | 50 / 300 |
| [6](results.md#第六轮) | 同第五轮，要求命中主机扩展 | `62f9e35` | `a371232` | `9c65418` | 80 / 400 |

在宿主机仓库根目录执行，需包含表中提交的 Git 历史。将 `round` 设为 1–6。新版归档内的 `llm_tuning.py` 与当轮测量脚本一致，复制给旧版可让双方接受相同参数。第二轮还要同步 `torch_npu.py`。补上包入口以避免导入已安装的新版 `benchmarks`。

```bash
set -euo pipefail
round=6
versions=(b72d52b 6fe00c8 7224063 5cf1e2c 7d609df 62f9e35 a371232)
mkdir -p reports
out=$(mktemp -d "$PWD/reports/round$round.XXXXXXXX")
mkdir "$out/before" "$out/after"
git archive "${versions[round-1]}" | tar -x -C "$out/before"
git archive "${versions[round]}" | tar -x -C "$out/after"
touch "$out"/{before,after}/benchmarks/__init__.py
cp "$out/after/benchmarks/llm_tuning.py" "$out/before/benchmarks/"
if (( round == 2 )); then
    cp "$out/after/benchmarks/torch_npu.py" "$out/before/benchmarks/"
fi
if (( round >= 5 )); then
    cp -R "$out/before/ascendkernel" "$out/baseline_kernel"
    find "$out/baseline_kernel" -name '*.py' -type f -exec \
      sed -i -E 's/^([[:space:]]*(from|import) )ascendkernel\./\1baseline_kernel./' {} +
fi
printf 'out=%q\nround=%s\n' "$out" "$round"
```

## 独立进程

按 [AGENTS.md](../../AGENTS.md) 和[启动前检查](../guides/environment.md#启动前检查)确认分配与本次许可。在共享目录对应的容器内运行下列 Bash 片段，先复制上一步打印的 `out` 和 `round` 两行赋值。只暴露分配的一张卡。第五、六轮原测量绑定 CPU 16–23，如当前环境不允许，选择可用核并记录差异。

输入使用相同种子。先校验形状、步幅、输入内容、精度和内核调用，再关闭记录计时。预热结束和每次停表前同步 NPU。测量包括公开接口的分配、布局转换、提交和同步，排除 JIT 编译、造数、校验及结果保存。

```bash
set -euo pipefail
export CC="$out/after/scripts/triton_cxx20_compiler.sh"
export TRITON_CACHE_DIR="$out/triton-cache" TILELANG_CACHE_DIR="$out/tilelang-cache"
export MPLCONFIGDIR="$out/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset ASCEND_KERNEL_GEMM_HOST
runner=(python-tl)
extra=()
runs=(old1 new1 new2 old2)
if (( round >= 4 )); then
    runs+=(new3 old3 old4 new4)
fi
if (( round >= 5 )); then
    runner=(taskset -c 16-23 python-tl)
fi
case "$round" in
    1) args=() ;;
    2) args=(--round-two) ;;
    3) args=(--round-three --warmup 40 --iterations 200) ;;
    4) args=(--round-four --warmup 40 --iterations 200) ;;
    5) args=(--round-five --warmup 50 --iterations 300) ;;
    6) args=(--round-five --warmup 80 --iterations 400)
       extra=(--require-gemm-host) ;;
esac
for run in "${runs[@]}"; do
    dir=before
    flags=()
    if [[ $run == new* ]]; then
        dir=after
        flags=("${extra[@]}" --reference "$out/old1.jsonl")
    fi
    (cd "$out/$dir" && "${runner[@]}" -m benchmarks.llm_tuning \
        "${args[@]}" --seed 2026 "${flags[@]}" --output "$out/$run.jsonl")
done
```

主实验顺序为旧、新、新、旧。第四轮起另测新、旧、旧、新。上文统一将主实验命名为 `1,2`、反序命名为 `3,4`，历史第六轮原文件编号为 `3,4` 和 `5,6`。保留首个旧版 JSONL 及旁边的输出张量，所有新版都用它进行直接对照。

## 同进程交替

仅第五、六轮适用。沿用容器内的 `runner`、`extra`、`out` 和 `round`。旧包的绝对导入已在副本中改为 `baseline_kernel`。每对共享同一输入，交换运行次序，保留各对的 P50 和 P95。第六轮额外测量 16 次连续提交与 5 次独立启动。

```bash
if (( round >= 5 )); then
    cd "$out/after"
    paired_gemm() {
        PYTHONPATH="$out:$PWD" "${runner[@]}" -m benchmarks.gemm_interleaved \
          "${extra[@]}" --baseline-package baseline_kernel --pairs 8 --seed 2026 "$@"
    }
    paired_gemm --warmup 50 --iterations 300 --output "$out/interleaved.csv"
    if (( round == 6 )); then
        paired_gemm --profile decode small micro tail small_tail row_edge decode_tail \
          --calls-per-sample 16 --warmup 10 --iterations 60 --output "$out/grouped.csv"
        for i in 1 2 3 4 5; do
            paired_gemm --profile decode small --dtype float32 bfloat16 \
              --warmup 50 --iterations 300 --output "$out/repeat$i.csv"
        done
    fi
fi
```

## 离线汇总

设备验证结束后检查残留并按原流程释放资源。在宿主机当前仓库根目录恢复 `out`、`round` 两个变量。用各轮归档内的汇总程序匹配输入签名、环境和计时参数，避免把不同轮次的记录拼接。以下步骤仅用 Python 标准库。

```bash
(cd "$out/after" && python3 -B -m benchmarks.tuning_report \
    --before "$out"/old{1,2}.jsonl --after "$out"/new{1,2}.jsonl \
    --output "$out/results.csv")
if (( round >= 4 )); then
    (cd "$out/after" && python3 -B -m benchmarks.tuning_report \
        --before "$out"/old{3,4}.jsonl --after "$out"/new{3,4}.jsonl \
        --output "$out/reverse.csv")
fi
if (( round >= 5 )); then
    python3 .agents/skills/ai-infra-optimization/scripts/compare_runs.py \
        "$out"/{results,reverse,interleaved}.csv \
        --profile decode --dtype float32 --backend triton
fi
```

分别阅读独立进程均值、同进程逐对差值中位数与连续提交的均摊耗时。若不同顺序给出相反结论，保留两组数据，检查[跨进程波动](results.md#跨进程波动)和[离线复核方法](../../.agents/skills/ai-infra-optimization/references/measurement.md#离线复核)。本地输出、日志和张量不提交。当前版本的测试阈值由[精度模块](../../benchmarks/validation/tolerances.py)管理。
