# NOAP 本地最小版

在项目根目录运行。需要 Python 3.10+ 和支持 C11 的 cc。首次安装需要获取 Python 依赖。本地任务无需模型密钥。

```sh
python3 -m venv .venv-noap
source .venv-noap/bin/activate
python -m pip install -e .
noap doctor
noap framework list
noap run --task tasks/local_spmv.yaml
noap report --task local-spmv
noap history
python -m unittest discover -s tests
```

## 调整实验

复制 tasks/local_spmv.yaml 后修改 id、矩阵阶数 rows、每行非零元数 entries_per_row 和随机种子 seed。当前只生成方阵，每行列号互异，最多 200 万个非零元。算子为单线程双精度 CSR 的 y = Ax。候选为循环展开倍数 2、4、8 的子集，基线固定为 1。

core.py 校验任务，维护 SQLite 事件日志。workflow.py 编排本地任务。spmv.py 通过 FRAMEWORKS 注册 custom 适配器，复用根目录 spmv_codegen.py 的受限 C 模板和编译器。本地任务枚举候选，DeepSeek 任务按轮选择候选。

## 复核结果

NOAP_HOME 默认是当前目录的 .noap。每次运行创建独立目录，保存任务快照、生成的 C 源码、动态库和 report.json。report 接受任务名或完整运行 ID，任务名对应最近一次运行。失败详情可查 history。

用 math.fsum 计算参考值，在目标矩阵和含空行的矩形矩阵上检查相对 L2 误差，阈值为 1e-12。基线错误即停止，其他失败候选跳过计时。仅基线通过时状态为 NEEDS_REVIEW。

计时包含 Python 到 C 的调用开销。根据基线耗时选定统一批量，轮换测量顺序，预热后取各批单次平均耗时的中位数。加速比为基线中位数除以候选中位数。微小差异可能来自系统负载，请结合原始样本复核。

若候选快于基线，best.patch 描述从本次生成的 kernel_1.c 到最快实现的改动。可在运行目录执行 patch --dry-run -p1 < best.patch 检查。补丁仅适用于该模板，集成到求解器前需核对接口和实际矩阵分布。

## DeepSeek 优化任务

在已激活虚拟环境的 zsh 中运行。密钥通过终端静默输入，仅在当前会话导出。

```zsh
read -rs 'DEEPSEEK_API_KEY?DeepSeek API Key: '
export DEEPSEEK_API_KEY
noap model test
noap run --task tasks/deepseek_spmv.yaml
noap report --task deepseek-spmv
```

model test 发起一次真实 API 调用。示例任务独立调用最多两次，按供应商标准计费。模型优先级为 task.planner.model、环境变量 DEEPSEEK_MODEL、默认 deepseek-flash。planner.rounds 允许 1 到 3，候选耗尽时提前结束。

先实测基线，再发送矩阵规模、每行非零元数、架构、编译器版本、候选范围和测量摘要。模型通过 choose_unroll 选择一个未测参数并给出理由。本机生成、编译和验证 C 代码，每轮重新对全部通过验证的实现计时。最终以最后一轮实测中位数排名。报告的 model_invocations 和 SQLite 事件记录每轮选择、用量及延迟。API 失败或参数无效时任务终止，可用 noap history 查看原因。
