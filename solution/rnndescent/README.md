# RNNDescent 索引模块

`Solution` 是 C++ 入口。`MutableIndex` 管理主库、增量区、稳定 ID 和删除标记。主库有图时由 `IndexRNNDescent` 搜索，候选过滤后不足时按原始 FP32 向量补齐。`RNNDescent` 组装图构建、图重排和搜索模块。

| 类型或模块 | 定义位置 | 职责 |
|---|---|---|
| `MutableIndex` | `MutableIndex.h`、`MutableIndex.cpp` | 向量存储、稳定 ID、删除过滤、增量合并与重建 |
| `IndexRNNDescent` | `IndexRNNDescent.h` | 主索引的 PCA、查询准备、批内排序和候选重排 |
| `RNNDescent` | `RNNDescent.h` | 图构建、图重排和图搜索的兼容入口 |
| 公共基础设施 | `common/` | 断言、日志、矩阵视图、输入校验和量化格式 |
| 图类型与配置 | `build/GraphTypes.h`、`build/GraphConfig.h` | 邻居表示、图别名、建图和查询参数归一化 |
| `GraphBuilder` | `build/GraphBuilder.h` | 初始随机图、邻居更新、反向边、裁剪和补齐后的扁平邻接表 |
| `GraphReorder` | `build/GraphReorder.h` | BFS 编号、原始 ID 映射、量化底库和邻居缓存物化 |
| `GraphSearcher` | `search/GraphSearcher.h` | 校验搜索预算、调度线程、遍历图并调用候选重排 |
| `QueryWorkers` | `search/QueryWorkers.h` | 复用单条并行和小批查询的工作线程 |
| `CandidateReranker` | `search/CandidateReranker.h` | 原始维度量化粗排、ID 映射、FP32 精排和 Top K 写回 |

## 数据流

`GraphBuilder` 对邻居排序、去重并裁剪，再将邻接 ID 补齐到四的倍数并展平。`GraphReorder` 按 BFS 顺序建立图 ID 到原始行号的映射。量化底库和可选邻居缓存直接按这个顺序写入索引。

查询阶段由 `GraphSearcher` 为每个搜索线程复用候选池、分数缓冲、掩码缓冲和 `CandidateBitmap`。整轮邻居分数算完后，根据队尾分数生成掩码，只从邻接池读取过线的 ID。收集完本轮候选再去重、排序和合并。图候选缓冲原地交给 `CandidateReranker`，它按配置执行原始维度粗排、映射候选 ID 并用 FP32 精排。

单条查询可由一个线程执行，也可拆分入口并由多线程各自查图和重排，最后合并 Top K。线程预算内的小批查询可复用同一个常驻线程池，更大的批次由 OpenMP 在查询间分工。若有增量向量，`MutableIndex` 用原始维度的 8 位分数筛选增量候选，再做 FP32 精排并与主库结果合并。[参数配置](../../docs/configuration.md)

## 兼容边界

`RNNDescent::BuildConfig`、`SearchConfig`、`KNNGraph`、`final_graph_neighbors`、`graph_distance_computer` 和 `search_from_ids` 保持现有访问方式。`search_single_thread` 和 `search_single_parallel` 使用建图时绑定的邻接度上限和原始 ID 映射。图存储和距离计算器通过引用交给搜索器。

量化和平台 SIMD 实现在 [`discomputer/README.md`](discomputer/README.md)。整体数据流和内存组成见 [`docs/architecture.md`](../../docs/architecture.md)，构建与测试命令见 [`docs/development.md`](../../docs/development.md)。
