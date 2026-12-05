# RNNDescent 向量检索

本项目提供基于 RNNDescent 的内存向量索引，支持批量建库、Top K 查询、插入、删除和重建。主库用近邻图检索，可选 PCA、8 位或 UINT4 查图，以及原始维度量化粗排。增量区用 8 位 SIMD 扫描，两路均用原始 FP32 向量精排，再按平方 L2 距离返回 Top K。

查询支持单条串行、单条查询内并行和批量查询间并行。建好索引后可批量增删，重建会将增量合并进主库并保留有效 ID。优化优先减少数据读取和搬运，在目标 Recall 下用端到端性能衡量取舍。[查询调度](docs/configuration.md#查询调度) · [开发与验证](docs/development.md)

| 内容 | 文档 |
|---|---|
| 索引模块、建图、重排和搜索职责 | [RNNDescent 模块](solution/rnndescent/README.md) |
| 运行模式、参数默认值、数据集预设和线程配置 | [参数配置](docs/configuration.md) |
| C++ 调用示例、输入输出、内存所有权和重建 | [C++ 接口](docs/api.md) |
| 建图、PCA、搜索、候选合并和内存组成 | [算法与数据流](docs/architecture.md) |
| 距离公式、SIMD 内核和邻居缓存扩展 | [测距实现](solution/rnndescent/discomputer/README.md) |
| 本地测试、GitHub Actions、构建问题定位 | [开发与验证](docs/development.md) |
| 各版本的 QPS、Recall 与复测方法 | [Benchmark 性能基准](benchmark/README.md) |
| 数据格式、下载、SIFT 与 GIST 测量方法 | [Benchmark 使用](benches/README.md) |

## 许可声明

本项目（外部调试版本）的知识产权归华为公司所有，未经授权不得用于商业目的。请参阅文末的[商用许可](#商用许可)。

## 构建

在 Linux 或 WSL 2 中使用支持 C++17 和 OpenMP 的编译器、CMake 3.23 或更新版本，以及包含 LAPACK 的 OpenBLAS。以下是 Ubuntu 24.04 的构建示例。程序位于 `build/algorithm`。

```bash
sudo apt install build-essential cmake libopenblas-dev libgtest-dev libgmock-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure --no-tests=error
```

下面的随机数据示例可直接验证构建和查询入口。运行命令均从仓库根目录执行。

```bash
OPENBLAS_NUM_THREADS=1 \
  ./build/algorithm --mode random --data-size 10000 --dim 128 \
  --test-iter 100 --topk 10 --repeat 3 --exact-check-queries 20 \
  --S 32 --R 64 --K0 16 --num-initialize 64 --search-L 48 --rerank-candidates 48 \
  --output-iter 0
```

## C++ 使用

用 `Solution::build` 创建索引，再通过 `insert` 和 `erase` 批量更新。初始 ID 对应底库行号，新增 ID 由索引分配。更新后的下一次查询即可看到变化，`rebuild()` 集中合并增量并保留有效 ID。

```cpp
#include "solution/solution.h"

#include <iostream>

int main() {
    Solution index;
    index.build(2, {1.0f, 2.0f, 3.0f, 4.0f});
    index.insert({5.0f, 6.0f});
    index.erase({0});

    const auto result = index.search({5.0f, 6.0f}, 1);
    std::cout << result.ids.front() << " " << result.distances.front() << '\n';
    index.rebuild();
}
```

`build(dimension)` 可创建空索引。上例返回 ID `2`、平方距离 `0`。`search(queries, topk)` 将 ID 和距离一起返回，反复查询时可传入已有的 `Solution::SearchResult` 复用内存。向量按行连续存储，结果不足 Top K 时以 ID `-1` 和距离 `+∞` 补齐。[C++ 接口与链接示例](docs/api.md)

## SIMD 与量化

用 `-DRNNDESCENT_SIMD=<值>` 选择编译目标。切换指令集时建议用不同的构建目录，以便分别保留可执行文件和测试结果。

| 值 | 平台与指令集 |
|---|---|
| `native`（默认） | x86-64 优先选 AVX-512 VNNI 算距内核，否则用 AVX2 INT8。AArch64 使用 NEON Dot Product |
| `avx2` | x86-64，要求 AVX2 和 FMA |
| `avx2-uint8` | x86-64，要求 AVX2 和 FMA，使用 0～126 的量化码和字节乘加 |
| `avx-vnni` | x86-64，要求 AVX2、FMA 和 AVX-VNNI，使用相同量化码和 256 位 VNNI 点积 |
| `avx512` | x86-64，要求 AVX-512F、BW、VL 和 VNNI |
| `neon` | AArch64，要求 NEON Dot Product（Linux 的 `asimddp`） |

指令集在编译时选定，运行机器需要支持所选指令集。x86-64 的 `native` 在支持 AVX-VNNI 的机器上也可能选用 AVX2 算距内核。要测试 256 位 VNNI 算距，请显式选择 `-DRNNDESCENT_SIMD=avx-vnni`。

查图和粗排默认配置为 8 位，量化粗排启用时默认保留 32 个候选做 FP32 精排。AVX-VNNI、AVX-512 VNNI 和支持点积的 NEON 构建可分别用 `--graph-quantization uint4` 与 `--rerank-quantization uint4` 选择 4 位编码。用 `--rerank-quantization fp32` 可直接对图搜索送出的候选做 FP32 精排。打开 PCA 只改变建图和查图空间，最终距离仍使用原始向量。[参数配置](docs/configuration.md) · [量化公式、补齐和邻居缓存布局](solution/rnndescent/discomputer/README.md)

## 测试

测试使用 [GoogleTest](https://google.github.io/googletest/) 编写，CTest 自动发现每个测试用例。默认构建测试，不需要下载数据集。CMake 优先复用本机安装的 GoogleTest 和 GoogleMock（1.14 或更新版本），例如 Ubuntu 的 `libgtest-dev` 和 `libgmock-dev`。找不到 GoogleTest 时，CMake 会下载并校验固定版本 1.17.0。若本机只装了 GoogleTest，可以补装 GoogleMock，或用 `-DCMAKE_DISABLE_FIND_PACKAGE_GTest=ON` 使用同一份下载。缓存用例要求系统可用内存超过程序预留的 2 GiB。

```bash
ctest --test-dir build --output-on-failure
ctest --test-dir build -L unit --output-on-failure
ctest --test-dir build -L integration --output-on-failure
ctest --test-dir build -R RecallTest --output-on-failure
```

| 测试套件 | 覆盖内容 |
|---|---|
| `SimdDistanceTest`、`SimdQuantizationTest` | 对照标量结果校验 FP32、INT8/UINT8 距离，覆盖单条、四条一组、建图距离、非对齐维度和常量向量 |
| `NeighborCacheLayoutTest`、`NeighborCacheTest` | 校验四邻居 SIMD 数据布局、ID 重映射、预算用尽时回退以及缓存开关下的距离一致性 |
| `PCAProjectionTest` | 校验协方差和 Gram 矩阵两条训练路径的主方向、中心化及采样跨批次行为 |
| `BenchmarkCliTest`、`BenchmarkDataTest` | 校验 CLI、随机模式、邻居池预算和 `.fvecs`、`.bvecs`、`.ivecs` 文件读取 |
| `RefinementTest`、`CandidateBitmapTest`、`GraphPruningTest` | 校验候选精排、候选去重和局部筛边 |
| `SolutionTest` | 小数据集建图、查询、重建和重置，用穷举校验 Top K ID 和精排距离，覆盖 PCA、缓存开关和两个索引交替查询 |
| `MutableSolutionTest` | 批量增删、删除过滤与精确兜底、重建后的 ID 稳定性和失败恢复 |
| `RecallTest` | 固定随机种子，限制搜索预算，校验 Recall@10、缓存开关下的结果一致性和精排距离 |

只构建 benchmark 程序时，可在配置阶段传入 `-DBUILD_TESTING=OFF` 跳过测试依赖。

[GitHub Actions](.github/workflows/unit-tests.yml) 在推送到 `main`、面向 `main` 的 PR 和手动触发时，在 Ubuntu 24.04 上构建 AVX2 版本并运行 `unit` 标签的测试。本地完整测试还包含 `integration` 标签下的索引生命周期和召回率验证。

## Benchmark

实验按 v1.0 至 v2.3 归档。v2.3 基线对比了无增删时 SIFT1M 和 GIST1M 在同图、同 PCA 和同缓存配置下的吞吐与延迟。[版本索引](benchmark/README.md) · [v2.3 百万级查询基线](benchmark/v2.3experiments/README.md)

### 随机向量

下面在 10 万条归一化随机向量上，分别对 256、512、1024 维跑 1 万条查询。固定建图和搜索参数，方便对比维度或 SIMD 路径。使用 OpenMP 运行时默认配置，benchmark 的建图和查图线程数最多为 16。

```bash
for dim in 256 512 1024; do
  OPENBLAS_NUM_THREADS=1 \
    ./build/algorithm --mode random --data-size 100000 --dim "$dim" \
    --test-iter 10000 --topk 10 --repeat 10 --exact-check-queries 100 --output-iter 0 \
    --K0 32 --num-initialize 160 --search-L 160 --rerank-candidates 128 \
    --neighbor-pool-gb 4
done
```

用 `--neighbor-pool-gb 0` 测只存邻接 ID 的路径。正整数给出池的 GiB 上限，池包含邻接 ID、缓存向量和对齐开销。实际缓存容量还受系统可用内存限制，可从日志查看分配大小和覆盖比例。对比吞吐量时同时记录 Recall@K 和缓存覆盖，并交替测试各版本，避免把单轮 CPU 争用当成性能差异。

### 真实数据集

| 数据集 | 目录名与预设名 | 准备方式 |
|---|---|---|
| SIFT Small | `siftsmall` | `sh benches/download_dataset.sh siftsmall` |
| SIFT100K | `sift100k` | 准备 SIFT1M 的 100,000 条子集及对应的精确近邻 |
| SIFT1M | `sift` | `sh benches/download_dataset.sh sift` |
| GIST1M | `gist` | `sh benches/download_dataset.sh gist` |

```bash
sh benches/download_dataset.sh sift
OPENBLAS_NUM_THREADS=1 ./build/algorithm \
  --dataset-dir benches/datasets/sift --repeat 5
```

| 数据 | 目录内常用文件 | 命令行参数 |
|---|---|---|
| 底库向量 | `base.fvecs` 或 `base.bvecs` | `--base` |
| 查询向量 | `query.fvecs` 或 `query.bvecs` | `--query` |
| 预计算近邻 | `groundtruth.ivecs`（可选） | `--gt` |

数据集放在 `benches/datasets/<目录名>`，底库和查询维度一致。目录名与预设名不同时，可用 `--dataset-name` 指定预设。自定义数据与随机数据使用通用配置。传入 `--pca-out <维度>` 可开启建图与查询的 PCA 投影，精排仍使用原始向量。[文件格式与别名](benches/README.md) · [数据集预设](docs/configuration.md#数据集预设)

调搜索时用 `--search-L` 设查图宽度、`--rerank-candidates` 设查图后送重排的数量、`--fp32-candidates` 设最终 FP32 精排的数量。`./run.sh` 可增量构建并运行，默认使用 `benches/datasets/sift`。脚本接受相同的命令行参数，可通过 `BUILD_DIR` 指定 CMake 构建目录。[参数配置](docs/configuration.md)

将 SIFT100K 的底库、查询及对应的 ground truth 放入 `benches/datasets/sift100k`，用 `DATASET=sift100k ./run.sh` 从对应预设起跑，再按实际 Recall@10 调整搜索预算。

用 `--S`、`--R` 和 `--K0` 调整建图。它们分别控制每个节点的初始随机邻居数、反向边处理时的候选上限和最终邻接表的边数上限。

要固定近邻结构测试向量变宽的影响，或把 Recall@10 拉离饱和区再比较 QPS，可运行 [SIFT benchmark 脚本](benches/README.md#可复现的-sift-测试)。脚本支持 128、256、512、1024 维对比和低搜索预算扫描，每档汇总多次独立建图的结果。

### 读取结果

程序默认写到 `benches/results/<数据集名>/`，随机测试写到 `benches/results/random-<维度>d/`。每次生成带时间戳的报告，同时更新 `latest.txt`。可用 `RESULT_DIR` 为每个版本或每轮测试指定单独的目录。

`latency_ms[i]` 是第 `i` 轮的查询总耗时除以查询条数，对应 `QPS = 1000 / latency_ms[i]`。Benchmark 从第一轮开始计时。随机模式可用 `--exact-check-queries` 指定穷举校验条数，数据集模式用 ground truth 校验全部查询。[报告字段与复测方法](benches/README.md#报告字段)

图搜索的细粒度计时和计数默认关闭。定位热点时，可在 CMake 配置阶段传入 `-DRNNDESCENT_PROFILE_SEARCH=ON`。benchmark 始终记录整批查询耗时。

## 代码结构

| 类型 | 定义位置 | 职责 |
|---|---|---|
| `Solution` | [`solution/solution.h`](solution/solution.h) | 提供建库、查询、增删和重建的 C++ 接口 |
| `MutableIndex` | [`MutableIndex.h`](solution/rnndescent/MutableIndex.h) | 管理主库、增量区、稳定 ID 和删除标记，合并两路查询结果 |
| `IndexRNNDescent` | [`IndexRNNDescent.h`](solution/rnndescent/IndexRNNDescent.h) | 管理主索引的 PCA、近邻图和候选重排 |
| `CandidateReranker` | [`CandidateReranker.h`](solution/rnndescent/search/CandidateReranker.h) | 量化粗排、FP32 精排和 Top K 写回 |
| `FloatMatrixView`、`SearchResultView` | [`Views.h`](solution/rnndescent/common/Views.h) | 按行访问向量及查询结果缓冲区 |

`benchmark/` 提供命令行、数据读取、评估和报告，`tests/` 保存回归测试。[索引模块](solution/rnndescent/README.md) · [算距实现](solution/rnndescent/discomputer/README.md)

## 商用许可

本项目（外部调试版本）遵循以下商用许可条款：

1. **非商业用途许可**：未经华为公司书面授权，不得将本项目用于任何商业目的。

2. **内部调试使用**：本代码仅用于算法调试和性能测试，与华为公司内部商用版本存在较大差异。

3. **知识产权声明**：本项目包含的所有代码、算法和优化方法的知识产权归华为公司所有。

4. **修改限制**：未经授权，不得修改、分发、逆向工程或以任何形式传播本项目代码。

5. **免责声明**：本调试版本不保证性能、稳定性或正确性，仅供参考和学习使用。

如需商业授权或了解更多商用版本信息，请联系华为公司相关部门。

---

*本项目为华为算法大赛参赛作品(外部调试版本)，实现了高效的大规模向量检索算法。与内部商用有较大差别*
