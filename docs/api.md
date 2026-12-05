# C++ 接口

[Solution](../solution/solution.h) 提供建库、查询和批量增删。输入矩阵使用行优先的 `std::vector<float>`，向量连续拼接，距离为原始 FP32 空间的平方 L2。

| 方法 | 输入和结果 |
|---|---|
| `build(dimension, base, build_config, search_config, pca_config)` | 按值接管底库。底库和配置可省略，默认创建空索引并关闭 PCA |
| `insert(vectors)` | 批量插入同维向量，按输入顺序返回 ID |
| `erase(ids)` | 批量按 ID 删除，返回本次成功删除的条数 |
| `size()` | 返回当前有效向量条数 |
| `rebuild()` | 同步重建主索引并回收已删除数据。构建成功后替换当前索引 |
| `search(queries, topk)` | 返回拥有自身存储的 `Solution::SearchResult`，其中包含 `ids` 和 `distances` |
| `search(queries, result, topk)` | 调整并复用已有 `Solution::SearchResult` 的两块输出缓冲 |
| `search(queries, ids, topk)` | 按查询条数选择执行方式，自动将 `ids` 调整为查询条数乘 Top K |
| `search(query_view, result_view)` | 直接写入调用方提供的 ID 和距离缓冲区，每个缓冲区须能容纳查询条数乘 Top K 项 |
| `search_batch(queries, ids, topk)` | 批量调用入口，使用与 `search` 相同的查询准备与调度 |
| `distance_buffer()` | 与只传入 `ids` 的两个查询入口配合使用，返回最近一次由这些入口写入的距离 |
| `reset()` | 释放当前图、量化存储、邻居池和 PCA，后续可再次 `build` |

原始维度为 1 至 33,286，输入元素数需能整除维度且数值有限。用 `std::move(base)` 可转移大底库的存储。Top K 需为正，有效向量不足时以 ID `-1` 和距离 `+∞` 补齐。

第 `q` 条查询的第 `k` 个结果在两块结果缓冲中的下标均为 `q * topk + k`。各查询入口共用同一套搜索调度与结果语义。查询同步完成，返回后即可复用查询缓冲。返回值形式的结果可跨后续查询和索引重置保存。

`SearchResultView::from_vectors` 会记录调用方缓冲可容纳的完整结果行数，`search` 在写入前检查容量。原始指针构造的视图由调用方保证容量。视图引用的向量须保持有效，调用返回前保持其存储地址稳定。

构建参数可使用 `Solution::BuildConfig`、`Solution::SearchConfig` 和 `Solution::PCAConfig`。

`SearchConfig::search_L` 控制参与展开的候选排名，`SearchConfig::refine_max` 控制送入原始维度重排的候选数，两者可独立设置。`SearchConfig::graph_quantization` 选择图搜索编码，`SearchConfig::rerank_quantization` 选择原始维度粗排编码。两者均默认 `QuantizedFormat::Byte`，有对应 SIMD 内核时可设为 `QuantizedFormat::UInt4`。

主索引量化粗排按分数保留 `fp32_refine_max` 项，默认 32，至少保留 Top K。设 `rerank_quantization = std::nullopt` 或 `fp32_refine_max = 0` 时，主索引候选直接做 FP32 精排。

只传入一条时，可用 `SearchConfig::single_query_threads` 并行执行主图查找和重排，最多 8 个线程。传入多条时，主图在查询间分工，线程预算由 `SearchConfig::num_threads` 指定。符合 PCA 批内排序条件的查询默认在分流前排序，可将 `SearchConfig::reorder_query_batch` 设为 `false` 以按输入顺序派发。结果始终按输入行写回。[查询调度](configuration.md#查询调度)

单条并行从同一份 `SearchConfig` 分摊 `search_L` 和 `refine_max`，每个线程沿用 `beam_size` 作为每轮展开上限。`SearchConfig::single_query_limits` 提供两项可选覆盖，分别控制每线程的 FP32 候选数和实际展开总数。索引建好后，可在两次搜索之间调用 `set_single_query_limits(candidates_per_worker, expansions_per_worker)`。[默认预算与覆盖规则](configuration.md#单条并行的高级覆盖)

两条路径共用量化查询、PCA 查询缓冲和搜索工作区。同一 `Solution` 实例按顺序调用查询。不同实例分别管理自己的索引和邻居池。外层需要并发访问同一实例时，由调用方串行化这些入口。

单条查询内部并行和每线程一条查询的小批默认共用一个常驻线程池。它在首次符合条件的请求时启动，按任务数唤醒，索引重置或销毁时释放。将 `SearchConfig::persistent_query_workers` 设为 `false` 可使用 OpenMP 派发。[线程组适用条件](configuration.md#查询调度)

`reset()` 释放索引并清空 `distance_buffer()`，可再次调用 `build`。

## 增删与重建

初始 ID 对应底库行号，后续 ID 单调分配，重建时保持稳定。插入整批校验后生效，成功增删后的下一次查询即可看到变化。重建失败时保留当前索引和已提交的更新。

增量区按原始维度做 8 位 SIMD 初排，再按 `fp32_refine_max` 保留候选做 FP32 精排。精排预算至少为 Top K，配置为 `0` 时增量区使用默认的 32。更新增量区后的首次查询会重新训练并编码有效增量，后续查询复用编码。

主库过滤已删除 ID 后，若某条查询的候选不足，就用原始 FP32 向量扫描主库的有效行。主库少于 4 行，或条数不足以训练请求的 PCA 时，也直接用 FP32 搜索。调用方提供的结果缓冲会直接接收查询结果，主图超取候选时使用索引内部复用的临时缓冲。

批量维护时可先调用 `insert` 和 `erase`，最后集中调用一次 `rebuild()`。重建期间同一实例由调用方串行访问，峰值内存包含新旧两份索引。更新仅在当前进程内生效。

```cpp
Solution index;
index.build(2);
const auto ids = index.insert({1.0f, 2.0f, 3.0f, 4.0f});
index.erase({ids.front()});
const auto result = index.search({3.0f, 4.0f}, 1);
index.rebuild();
```

## 批量查询示例

下面的完整示例生成 256 条 32 维向量，查询其中 8 条并返回 ID 和距离。

~~~cpp
#include "solution/solution.h"

#include <iostream>
#include <random>
#include <utility>
#include <vector>

int main() {
    constexpr int dimension = 32;
    constexpr int rows = 256;
    constexpr int query_count = 8;
    constexpr int topk = 5;

    std::mt19937 random(19);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float> base(rows * dimension);
    for (float &coordinate : base)
        coordinate = value(random);
    std::vector<float> queries(base.begin(), base.begin() + query_count * dimension);

    Solution::BuildConfig build;
    build.S = 16;
    build.R = 32;
    build.K0 = 16;
    build.num_threads = 16;
    Solution::SearchConfig search;
    search.num_initialize = 64;
    search.search_L = 48;
    search.refine_max = 48;
    search.fp32_refine_max = 32;
    search.beam_size = 4;
    search.num_threads = 16;
    Solution::PCAConfig pca{true, 16};

    Solution index;
    index.build(dimension, std::move(base), build, search, pca);
    const auto result = index.search(queries, topk);
    for (int q = 0; q < query_count; ++q) {
        const auto offset = q * topk;
        std::cout << q << " " << result.ids[offset] << " " << result.distances[offset] << '\n';
    }
    index.reset();
}
~~~

将示例保存为 `/tmp/rnndescent-example.cpp`，可从仓库根目录在支持 AVX2 和 FMA 的 x86-64 机器上编译运行。

~~~bash
cmake -S . -B build/avx2 -DRNNDESCENT_SIMD=avx2 -DBUILD_TESTING=OFF
cmake --build build/avx2 --target rnndescent_solution
c++ -O3 -std=c++17 -fopenmp -mavx2 -mfma -DRNNDESCENT_FORCE_AVX2 -I . \
  /tmp/rnndescent-example.cpp build/avx2/librnndescent_solution.a -lopenblas -pthread -o /tmp/rnndescent-example
OPENBLAS_NUM_THREADS=1 /tmp/rnndescent-example
~~~

也可以在调用方 CMake 工程中通过 `add_subdirectory` 引入本项目，再让调用目标链接 `rnndescent_solution`。该 target 会传递 C++17、OpenMP、OpenBLAS 和所选 SIMD 编译选项。构建目标与选项见 [开发与验证](development.md)。

C++ 直接调用使用配置结构的初值，CLI 还会应用数据集预设。示例显式设置了入口、候选池和精排数量，字段含义见 [参数配置](configuration.md)。
