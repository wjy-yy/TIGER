# TIGER Repository

TIGER is a graph-based method for approximate nearest neighbor search (ANNS) with
out-of-distribution (OOD) queries, whose distribution differs from that of the
indexed vectors. It replays historical queries from the base graph's fixed entry
point and uses their nearest base vectors to guide the addition of directed
links. A separate query index selects entry points for online search. This
repository provides the index construction and search implementation, along with
a script for running the complete pipeline.

## Build

The C++ implementation requires 64-bit x86 Linux, AVX-512F/FMA support, GCC with
C++17 and OpenMP, and CMake 3.16+. The pipeline script also requires Python 3.8+.
Run the following commands from the repository root on the machine used for
search, since compilation uses `-march=native`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

The executables are written to `build/bin/`:

| Executable | Purpose |
| --- | --- |
| `build_bottom` | Build the initial HNSW bottom-layer graph over base vectors. |
| `build_query` | Build an HNSW index over historical queries for online entry-point selection. |
| `build_index` | Augment the base graph by replaying historical queries from its fixed entry point. |
| `search_index` | Select entry points and search the augmented graph. |

## Prepare data

Prepare three vector matrices and two ground-truth (GT) matrices:

| Argument | Contents |
| --- | --- |
| `--base` | Base vectors to be indexed. |
| `--train` | Historical-query vectors, separate from the test queries. |
| `--train-gt` | Exact nearest base-vector IDs for each historical query. |
| `--test` | Query vectors used for evaluation. |
| `--test-gt` | Exact nearest base-vector IDs for each test query, used to measure recall. |

Each file starts with two little-endian `uint32` values: row count and column
count. The header is followed by a contiguous, row-major matrix of `float32`
values for vectors or `uint32` values for GT IDs.

All vector matrices must have the same dimension, divisible by four. Each GT
matrix must have one row per corresponding query, in the same order, and at
least 100 columns. GT IDs are zero-based row indices into the base matrix,
ordered from nearest to farthest. GT files contain only the ID matrix after the
header.

For `--metric cosine`, L2-normalize the base, historical, and test vectors before
running. For `--metric ip`, use the original vectors. Both modes compute
`1 - dot(query, vector)` internally. Generate the GT files separately using the
same base vectors and retrieval metric.

## Run

The pipeline builds and augments the base graph, builds the query index, and
evaluates online search at several search widths. Replace the input paths below
and choose a new output directory for each run:

```bash
python3 run.py \
  --base /path/base.fbin --train /path/train.fbin \
  --train-gt /path/train.gt.bin \
  --test /path/test.fbin --test-gt /path/test.gt.bin \
  --metric cosine --threads 32 --query-efc 50 --ef-high 50 \
  --out runs/example
```

The output directory contains:

| File | Contents |
| --- | --- |
| `bottom.index` | Initial base graph, when built by this run. |
| `query.hnsw` | Historical-query index. |
| `main.index` | Augmented base graph used for search. |
| `curve.csv` | Recall@100, queries per second (QPS), and mean distance computations per query (NDC) at each search width. |
| `per_query.csv` | Per-query recall, latency, and search counters. |

Stage logs and `commands.json` record the execution details. The commands in
`commands.json` can also be used to rerun individual stages.

Useful pipeline options:

- `--bottom PATH`: reuse a graph produced by `build_bottom` for the same base vectors.
- `--efs 100,200,400`: evaluate the listed base-graph search widths.
- `--cpu N`: pin query benchmarking to one CPU.
- `--bin PATH`: use executables from a different build directory.

Use `python3 run.py --help` for all pipeline options. Measure QPS without competing
workloads for consistent comparisons.

## Default configuration

The following settings are used by `run.py`:

| Stage | Settings |
| --- | --- |
| Base graph | `M=16`, maximum repair out-degree `MEX=48`, construction `ef=500`. |
| Replay and linking | Replay `ef=50`, 100 reference neighbors, batch size 200000. Every replay starts from the fixed entry point stored in the base graph. |
| Query index | `M=16`, construction `ef=50`; used for online entry-point selection. |
| Online search | `K=100`, five historical queries and 100 base neighbors per query, query-index `ef=10`, seed scale 0.6, stagnation ratio 0.15. |

The default base-graph search widths are
`100,120,150,200,300,500,800,1000,1500,2000`. These produce Recall@100-QPS curves.
The pipeline options `--bottom-efc`, `--query-efc`, `--ef-high`, and `--batch-size`
adjust the corresponding construction settings. For standalone search options,
run `build/bin/search_index --help`.

## Source layout

- [`src/`](src/): the four executable entry points.
- [`include/builder/`](include/builder/): base-graph construction and repair;
  [`trace.h`](include/builder/trace.h) implements replay and repair-edge proposals.
- [`include/search/`](include/search/): search on the augmented base graph.
- [`include/query_hnsw.h`](include/query_hnsw.h): the historical-query index adapter.

