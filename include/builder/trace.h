#pragma once

#include "builder/hnsw_index.h"
#include "builder/support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tigerlib {

static constexpr size_t EXACT_DISTANCE_BATCH_WIDTH = 16;

static constexpr int GT_VIS_INF = 0x3fffffff;

struct ExistingNgfixEdgeGtCount {
    uint64_t edge = 0;
    uint32_t cnt_gt = 0;
};

// Admission order and direct repair-edge support are the construction evidence.
struct GTVisitRun {
    std::vector<int> gt_vis;
    std::vector<ExistingNgfixEdgeGtCount> existing_ngfix_edge_gt_counts;
};

struct StageEdgeOp {
    uint32_t begin = 0;
    uint32_t query_id = 0;
    uint8_t gt_miss = 0;
};

struct StageEdgeCollectResult {
    std::vector<uint64_t> candidate_edges;
    std::vector<StageEdgeOp> ops;
};

// Prepare GT membership once per historical query. Duplicate GT IDs retain
// their reference-list order.
class PreparedGTPositions {
  public:
    void reset(const std::vector<tigerlib::id_t> &gt_ids) {
        size_t capacity = 16;
        while (capacity < gt_ids.size() * 2) {
            capacity <<= 1;
        }
        if (slot_ids_.size() != capacity) {
            slot_ids_.resize(capacity);
            slot_first_rank_.resize(capacity);
        }
        std::fill(slot_ids_.begin(), slot_ids_.end(), std::numeric_limits<tigerlib::id_t>::max());
        next_rank_.assign(gt_ids.size(), NO_RANK);
        slot_mask_ = capacity - 1;
        for (size_t reverse_rank = gt_ids.size(); reverse_rank > 0; --reverse_rank) {
            const size_t rank = reverse_rank - 1;
            const tigerlib::id_t id = gt_ids[rank];
            size_t slot = positionSlot(id);
            while (slot_ids_[slot] != std::numeric_limits<tigerlib::id_t>::max() &&
                   slot_ids_[slot] != id) {
                slot = (slot + 1) & slot_mask_;
            }
            if (slot_ids_[slot] != id) {
                slot_ids_[slot] = id;
                slot_first_rank_[slot] = NO_RANK;
            }
            next_rank_[rank] = slot_first_rank_[slot];
            slot_first_rank_[slot] = rank;
        }
    }

    template <typename Fn> uint32_t forEachRank(tigerlib::id_t id, Fn &&fn) const {
        const size_t slot = findPositionSlot(id);
        if (slot == NO_RANK) {
            return 0;
        }
        uint32_t count = 0;
        for (size_t rank = slot_first_rank_[slot]; rank != NO_RANK; rank = next_rank_[rank]) {
            fn(rank);
            ++count;
        }
        return count;
    }

  private:
    static constexpr size_t NO_RANK = std::numeric_limits<size_t>::max();
    size_t positionSlot(tigerlib::id_t id) const {
        return static_cast<size_t>(static_cast<uint64_t>(id) * UINT64_C(11400714819323198485)) &
               slot_mask_;
    }

    size_t findPositionSlot(tigerlib::id_t id) const {
        if (slot_ids_.empty()) {
            return NO_RANK;
        }
        size_t slot = positionSlot(id);
        while (slot_ids_[slot] != std::numeric_limits<tigerlib::id_t>::max()) {
            if (slot_ids_[slot] == id) {
                return slot;
            }
            slot = (slot + 1) & slot_mask_;
        }
        return NO_RANK;
    }

    std::vector<tigerlib::id_t> slot_ids_;
    std::vector<size_t> slot_first_rank_;
    std::vector<size_t> next_rank_;
    size_t slot_mask_ = 0;
};

template <typename T> class QueryDistanceCache {
  public:
    static constexpr size_t kWays = 4;
    static_assert(kWays == 1 || kWays == 2 || kWays == 4,
                  "Distance-cache associativity must be 1, 2, or 4");
    void reserve(size_t count) {
        size_t capacity = 1;
        const size_t requested = std::max<size_t>(count, 16);
        while (capacity < requested && capacity <= std::numeric_limits<size_t>::max() / 2) {
            capacity *= 2;
        }
        capacity = std::max(capacity, kWays);
        entries_.assign(capacity, Entry{});
        const size_t bucket_count = capacity / kWays;
        mask_ = bucket_count - 1;
        if constexpr (kWays > 1) {
            next_ways_.assign(bucket_count, 0);
        }
    }

    void beginQuery() {
        if (++generation_ == 0) {
            for (auto &entry : entries_) {
                entry.generation = 0;
            }
            generation_ = 1;
        }
    }

    void getBatch16(tigerlib::HNSW_NGFix<T> &index, const tigerlib::id_t *nodes, size_t count,
                    T *query_data, float *distances) {
        tigerlib::id_t miss_nodes[16]{};
        size_t miss_positions[16]{};
        size_t miss_count = 0;
        for (size_t i = 0; i < count; ++i) {
            const tigerlib::id_t node = nodes[i];
            if (!entries_.empty()) {
                const Entry *entry = findEntry(node);
                if (entry != nullptr) {
                    distances[i] = entry->distance;
                    continue;
                }
            }
            miss_nodes[miss_count] = node;
            miss_positions[miss_count] = i;
            ++miss_count;
        }
        if (miss_count == 0) {
            return;
        }
        float miss_distances[16]{};
        index.getQueryDistBatch16(miss_nodes, miss_count, query_data, miss_distances);
        for (size_t miss = 0; miss < miss_count; ++miss) {
            const tigerlib::id_t node = miss_nodes[miss];
            const float distance = miss_distances[miss];
            distances[miss_positions[miss]] = distance;
            if (!entries_.empty()) {
                Entry &entry = replacementEntry(node);
                entry.node = node;
                entry.distance = distance;
                entry.generation = generation_;
            }
        }
    }

  private:
    struct Entry {
        tigerlib::id_t node = 0;
        float distance = 0.0f;
        uint32_t generation = 0;
    };
    size_t bucketBase(tigerlib::id_t node) const {
        return ((static_cast<uint64_t>(node) * 11400714819323198485ull) & mask_) * kWays;
    }

    Entry *findEntry(tigerlib::id_t node) {
        const size_t base = bucketBase(node);
        for (size_t way = 0; way < kWays; ++way) {
            Entry &entry = entries_[base + way];
            if (entry.generation == generation_ && entry.node == node) {
                return &entry;
            }
        }
        return nullptr;
    }

    Entry &replacementEntry(tigerlib::id_t node) {
        const size_t base = bucketBase(node);
        for (size_t way = 0; way < kWays; ++way) {
            Entry &entry = entries_[base + way];
            if (entry.generation != generation_) {
                return entry;
            }
        }
        if constexpr (kWays == 1) {
            return entries_[base];
        } else {
            const size_t bucket = base / kWays;
            const size_t way = next_ways_[bucket];
            next_ways_[bucket] = static_cast<uint8_t>((way + 1) % kWays);
            return entries_[base + way];
        }
    }
    std::vector<Entry> entries_;
    std::vector<uint8_t> next_ways_;
    size_t mask_ = 0;
    uint32_t generation_ = 0;
};

template <typename T>
inline void getExactDistanceBatch(tigerlib::HNSW_NGFix<T> &index, const tigerlib::id_t *node_ids,
                                  size_t count, T *query_data, float *distances,
                                  QueryDistanceCache<T> *distance_cache) {
    if (distance_cache == nullptr) {
        index.getQueryDistBatch16(node_ids, count, query_data, distances);
    } else {
        distance_cache->getBatch16(index, node_ids, count, query_data, distances);
    }
}

template <typename T>
void replaySearch(tigerlib::HNSW_NGFix<T> &index, T *query_data, size_t k, size_t ef,
                  const std::vector<tigerlib::id_t> &gt_ids, size_t &ndc,
                  const PreparedGTPositions *prepared_gt_positions,
                  QueryDistanceCache<T> *distance_cache, GTVisitRun &run,
                  tigerlib::Search_QuadHeap *reusable_queue = nullptr) {
    size_t hop_limit = std::numeric_limits<int>::max();
    size_t hop = 0;
    if (ef < k) {
        hop_limit = ef;
        ef = k;
    }

    run.gt_vis.assign(gt_ids.size(), GT_VIS_INF);
    run.existing_ngfix_edge_gt_counts.clear();

    std::unordered_map<tigerlib::id_t, std::vector<size_t>> local_gt_positions;
    if (prepared_gt_positions == nullptr) {
        local_gt_positions.reserve(gt_ids.size() * 2);
        for (size_t rank = 0; rank < gt_ids.size(); ++rank) {
            local_gt_positions[gt_ids[rank]].push_back(rank);
        }
    }

    auto query_distance_batch = [&](const tigerlib::id_t *node_ids, size_t count,
                                    float *distances) {
        getExactDistanceBatch(index, node_ids, count, query_data, distances, distance_cache);
    };
    auto record_gt_push = [&](tigerlib::id_t node_id, uint32_t node_push_order) -> uint32_t {
        uint32_t newly_found = 0;
        auto record_rank = [&](size_t pos) {
            if (run.gt_vis[pos] == GT_VIS_INF) {
                run.gt_vis[pos] = static_cast<int>(node_push_order);

                ++newly_found;
            }
        };
        if (prepared_gt_positions != nullptr) {
            prepared_gt_positions->forEachRank(node_id, record_rank);
        } else {
            const auto found = local_gt_positions.find(node_id);
            if (found != local_gt_positions.end()) {
                for (size_t pos : found->second) {
                    record_rank(pos);
                }
            }
        }
        return newly_found;
    };

    std::unique_ptr<tigerlib::Search_QuadHeap> owned_queue;
    tigerlib::Search_QuadHeap *queue_ptr = reusable_queue;
    if (queue_ptr == nullptr) {
        owned_queue = std::make_unique<tigerlib::Search_QuadHeap>(static_cast<uint32_t>(ef),
                                                                  index.visited_list_pool_);
        queue_ptr = owned_queue.get();
    } else {
        queue_ptr->resetForReuse(static_cast<uint32_t>(ef));
    }
    tigerlib::Search_QuadHeap &queue = *queue_ptr;
    uint32_t push_order = 0;
    auto record_admitted = [&](tigerlib::id_t node_id) -> uint32_t {
        return record_gt_push(node_id, ++push_order);
    };

    const tigerlib::id_t entry = static_cast<tigerlib::id_t>(index.entry_point);
    if (index.entry_point < index.n) {
        queue.test_and_set_visited(entry);
        float entry_dist;
        query_distance_batch(&entry, 1, &entry_dist);
        if (queue.push_admitted_fast_alive(entry, entry_dist)) {
            record_admitted(entry);
        }
    }

    if (queue.is_empty()) {
        if (owned_queue) {
            queue.releaseVisitedList();
        }
        return;
    }

    while (!queue.is_empty()) {
        if (hop > hop_limit) {
            break;
        }

        const std::pair<float, tigerlib::id_t> current_node_pair = queue.get_next_id();
        const tigerlib::id_t current_node_id = current_node_pair.second;

        const float candidate_dist = -current_node_pair.first;
        if (candidate_dist > queue.get_dist_bound()) {
            break;
        }

        ++hop;
        auto finish_candidate = [&](tigerlib::id_t candidate_id, bool via_repair, float dist) {
            const bool admitted = queue.push_admitted_fast_alive(candidate_id, dist);
            uint32_t admitted_gt_count = 0;
            if (admitted) {
                admitted_gt_count = record_admitted(candidate_id);
                if (admitted_gt_count > 0 && via_repair) {
                    run.existing_ngfix_edge_gt_counts.push_back(
                        {tigerlib::encodeDirectedEdge(current_node_id, candidate_id),
                         admitted_gt_count});
                }
            }

            ++ndc;
        };

        std::array<tigerlib::id_t, EXACT_DISTANCE_BATCH_WIDTH> candidate_ids{};
        std::array<bool, EXACT_DISTANCE_BATCH_WIDTH> candidate_via_repair{};
        size_t candidate_count = 0;
        auto flush_candidates = [&]() {
            if (candidate_count == 0) {
                return;
            }
            std::array<float, EXACT_DISTANCE_BATCH_WIDTH> distances{};
            query_distance_batch(candidate_ids.data(), candidate_count, distances.data());
            for (size_t pos = 0; pos < candidate_count; ++pos) {
                finish_candidate(candidate_ids[pos], candidate_via_repair[pos], distances[pos]);
            }
            candidate_count = 0;
        };
        auto process_candidate = [&](tigerlib::id_t candidate_id, bool via_repair) {
            if (candidate_id >= index.n || queue.test_and_set_visited(candidate_id)) {
                return;
            }

            candidate_ids[candidate_count] = candidate_id;
            candidate_via_repair[candidate_count] = via_repair;
            ++candidate_count;
            if (candidate_count == candidate_ids.size()) {
                flush_candidates();
            }
        };

        auto [outs, sz, st] = index.getNeighbors(current_node_id);
        const int ngfix_boundary = tigerlib::GET_REPAIR_CAPACITY((uint8_t *)outs);
        for (int i = st; i < st + sz; ++i) {
            const tigerlib::id_t candidate_id = outs[i];
            const bool via_ngfix_edge = (i <= ngfix_boundary);
            process_candidate(candidate_id, via_ngfix_edge);
        }
        flush_candidates();
    }

    if (owned_queue) {
        queue.releaseVisitedList();
    }
}

struct GTEnhanceCollectScratch {
    std::vector<size_t> order;
    std::vector<std::pair<tigerlib::id_t, int>> gt_found;
};

template <typename T>
inline void collectLinkProposals(tigerlib::HNSW_NGFix<T> &index,
                                 const std::vector<tigerlib::id_t> &gt_ids,
                                 const std::vector<int> &gt_vis, size_t delta_t,
                                 StageEdgeCollectResult &result, GTEnhanceCollectScratch &scratch) {
    if (gt_ids.size() != gt_vis.size()) {
        throw std::runtime_error("gt_ids and gt_vis size mismatch.");
    }

    result.candidate_edges.clear();
    result.ops.clear();
    if (gt_ids.empty()) {
        return;
    }
    result.ops.reserve(gt_ids.size());
    result.candidate_edges.reserve(gt_ids.size());

    scratch.order.resize(gt_ids.size());
    for (size_t i = 0; i < gt_ids.size(); ++i) {
        scratch.order[i] = i;
    }
    std::sort(scratch.order.begin(), scratch.order.end(), [&](size_t a, size_t b) {
        const int ta = gt_vis[a];
        const int tb = gt_vis[b];
        const bool a_inf = (ta == GT_VIS_INF);
        const bool b_inf = (tb == GT_VIS_INF);
        if (a_inf != b_inf) {
            return !a_inf;
        }
        if (ta != tb) {
            return ta < tb;
        }
        return a < b;
    });

    scratch.gt_found.clear();
    scratch.gt_found.reserve(gt_ids.size());
    const auto ranked_less = [](const auto &a, const auto &b) {
        if (a.first != b.first) {
            return a.first < b.first;
        }
        return a.second < b.second;
    };

    for (size_t ord = 0; ord < scratch.order.size(); ++ord) {
        const size_t i = scratch.order[ord];
        const tigerlib::id_t cur_id = gt_ids[i];
        const int cur_ts = gt_vis[i];
        bool skip_by_delta = false;
        if (!scratch.gt_found.empty() && cur_ts != GT_VIS_INF &&
            scratch.gt_found.back().second != GT_VIS_INF) {
            const int ts_gap = std::abs(cur_ts - scratch.gt_found.back().second);
            if (ts_gap < static_cast<int>(delta_t)) {
                skip_by_delta = true;
            }
        }

        if (!skip_by_delta && !scratch.gt_found.empty()) {
            std::pair<float, tigerlib::id_t> nearest;
            bool has_source = false;
            for (const auto &found : scratch.gt_found) {
                const tigerlib::id_t cand_id = found.first;
                const std::pair<float, tigerlib::id_t> candidate = {index.getDist(cur_id, cand_id),
                                                                    cand_id};
                if (!has_source || !ranked_less(nearest, candidate)) {
                    nearest = candidate;
                    has_source = true;
                }
            }

            StageEdgeOp directed_op;
            directed_op.begin = static_cast<uint32_t>(result.candidate_edges.size());
            directed_op.gt_miss = (cur_ts == GT_VIS_INF) ? 1 : 0;
            result.candidate_edges.push_back(tigerlib::encodeDirectedEdge(nearest.second, cur_id));
            result.ops.push_back(directed_op);
        }

        scratch.gt_found.push_back({cur_id, cur_ts});
    }
}

} // namespace tigerlib
