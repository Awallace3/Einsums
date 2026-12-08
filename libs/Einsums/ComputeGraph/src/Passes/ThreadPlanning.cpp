//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/CostModel.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/Graph.hpp>
#include <Einsums/ComputeGraph/Moldability.hpp>
#include <Einsums/ComputeGraph/Node.hpp>
#include <Einsums/ComputeGraph/Passes/ThreadPlanning.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/TaskPool/WidthBudget.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "NodeCost.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::passes)

namespace {

/// Comparisons between two makespan estimates in microseconds. Anything below
/// this is arithmetic noise, not an improvement worth moving a width for.
constexpr double kEpsilonUs = 1e-9;

/// What one node costs the plan.
struct NodeCost {
    double       t1_us{0.0};                        ///< Serial time, measured or modeled
    KernelFamily family{KernelFamily::Elementwise}; ///< Which speedup curve prices it
    std::size_t  bytes{0};                          ///< Working set, for the size class
    CurveRoute   route{CurveRoute::Einsums};        ///< Whose threads widen it
    bool         frozen{false};                     ///< Width is 1 and stays 1
    std::size_t  members{0};                        ///< Members of a grouped node; 0 when not one
    std::size_t  member_extent{0};                  ///< Extent of a batched node's members; 0 when not one
    /// A registered descriptor's own speedup curve, overriding @ref family's.
    std::function<double(unsigned)> speedup;
};

using detail::region_fee_at;
using detail::speedup_at;

/// Loop and Conditional, which this pass prices by the bodies it plans rather than by the model.
bool is_control_flow_priced_by_body(Node const &node) {
    return node.kind == OpKind::Loop || node.kind == OpKind::Conditional;
}

/// Median of a node's recorded samples, in microseconds. A node that ran more
/// than once in a replay (a loop body's) contributes one sample per run and the
/// median is what survives an outlier.
double median_us(std::vector<double> &samples_ms) {
    if (samples_ms.empty()) {
        return 0.0;
    }
    std::size_t const mid = samples_ms.size() / 2;
    std::nth_element(samples_ms.begin(), samples_ms.begin() + static_cast<std::ptrdiff_t>(mid), samples_ms.end());
    return samples_ms[mid] * 1e3;
}

/// The vetoes of Part 6 of the design, which override profitability entirely.
bool policy_forbids_width(Node const &node) {
    // The grouped scalar ops are SEQUENTIAL BY CONTRACT: grouped_dot and
    // grouped_axpby accumulate in entry order so that their last bit does not
    // depend on how the entries were divided. Their kernels are perfectly
    // governable - kernel_moldability says so - and they are still width 1,
    // because bit-identity is the promise the node was introduced to keep.
    if (node.kind == OpKind::GroupedDot || node.kind == OpKind::GroupedAxpby) {
        return true;
    }
    // A container's own work is a predicate and a loop counter. Its body is
    // planned separately and its nodes acquire their own widths from the same
    // process-wide budget, so giving the container a width would hand out the
    // same machine twice.
    if (is_control_flow(node.kind)) {
        return true;
    }
    // A kernel that cannot be told how many threads to use gets whatever the
    // vendor decides, so a width above 1 would be a number the rest of the plan
    // divides the machine by and nothing honors.
    return !kernel_moldability(node);
}

/// The kernel route a node's contraction is to be settled on, or Adaptive for
/// "leave the dispatch's own per-call choice alone".
///
/// Read off the node and nothing else - no timing, no width, no measurement -
/// so two plans of one graph pin the same routes whatever the machine was doing
/// when they ran.
///
/// Only a contraction has a route to settle: the vendor-versus-packed choice
/// lives in the string dispatch and the packed engine, which is where an
/// OpKind::Einsum node's work goes and nowhere else. A contraction the search
/// may widen is pinned to the packed loops, the side whose last bit does not
/// move with the thread count. One the search may NOT widen keeps the vendor,
/// which is what it runs today and will keep running, since its width cannot
/// change either.
///
/// Pinning the packed side is inert for every contraction the engine does not
/// have two ways to spend: the shapes where the route is read at all are the
/// plain single-M/N/K GEMM the engine would otherwise stand aside for, and the
/// multi-K and single-K flatten paths inside the packed engine, all of which
/// PackedGemm can form by construction.
packed_gemm::KernelRoute route_pin_for(Node const &node) {
    if (node.kind != OpKind::Einsum) {
        return packed_gemm::KernelRoute::Adaptive;
    }
    return policy_forbids_width(node) ? packed_gemm::KernelRoute::Vendor : packed_gemm::KernelRoute::Packed;
}

/// The next rung above @p width, or 0 when there is none.
unsigned next_rung(std::vector<unsigned> const &rungs, unsigned width) {
    for (unsigned const rung : rungs) {
        if (rung > width) {
            return rung;
        }
    }
    return 0;
}

/// Makespan, in the units of @p times, of the schedule the executor's admission rule makes of
/// these widths.
///
/// WidthBudget admits strictly by priority, the longest estimated path to a sink first and then
/// position, with head-of-line blocking: while the highest-priority ready node does not fit in
/// the threads left, nothing starts ahead of it. This replays that rule with every node taking
/// its estimated time. @p bottom is each node's longest path to a sink under the same times,
/// which is the priority the plan writes for the executor.
///
/// The width search is judged by this and not by `max(critical path, area / P)`, because that is
/// only a lower bound and a loose one exactly where widths matter. It cannot see that two wide
/// nodes on parallel branches cannot overlap: on a short body of parallel branches it scores a
/// plan that widens every node to the whole machine as well as one that pairs nodes up, though
/// the first runs its nodes one at a time. Measured against an exact solver on the DLPNO pair
/// bodies, judging by the bound left the plans 23% longer than optimal, often longer than not
/// widening at all, and judging by this schedule matched the optimum.
/// The buffers one admission simulation needs, kept across the widening search's rounds so a
/// round does not pay three allocations the size of the graph.
struct AdmissionScratch {
    std::vector<std::size_t>                    ready;   ///< heap, highest priority on top
    std::vector<std::pair<double, std::size_t>> running; ///< heap, earliest finish on top
    std::vector<std::size_t>                    waiting_on;
};

/**
 * Simulated makespan of a list schedule under @p width on @p p units.
 *
 * Stops as soon as the clock passes @p limit and returns the time it reached. The clock never moves
 * backwards, so any answer above @p limit is the right answer to "is the schedule longer than
 * @p limit", which is the only question the widening search asks of a step it may reject; the
 * search passes infinity wherever it needs the makespan itself.
 */
double simulate_admission(DependencyInfo const &deps, std::vector<double> const &times, std::vector<unsigned> const &width,
                          std::vector<double> const &bottom, unsigned p, AdmissionScratch &scratch,
                          double limit = std::numeric_limits<double>::infinity()) {
    std::size_t const n = times.size();
    // Ready nodes, highest priority on top: longer path to a sink, then the earlier position. A
    // strict total order, so the pop sequence does not depend on how the heap stores ties.
    auto const runs_first = [&](std::size_t a, std::size_t b) { return bottom[a] != bottom[b] ? bottom[a] < bottom[b] : a > b; };
    // Running nodes, earliest finish on top.
    using Finish = std::pair<double, std::size_t>;
    auto const finish_later = std::greater<Finish>{};

    auto &ready      = scratch.ready;
    auto &running    = scratch.running;
    auto &waiting_on = scratch.waiting_on;
    ready.clear();
    running.clear();
    waiting_on.assign(n, 0);
    auto const push_ready = [&](std::size_t i) {
        ready.push_back(i);
        std::ranges::push_heap(ready, runs_first);
    };

    for (std::size_t i = 0; i < n; i++) {
        waiting_on[i] = deps.predecessors[i].size();
        if (waiting_on[i] == 0) {
            push_ready(i);
        }
    }
    auto const units = [&](std::size_t i) { return std::min(std::max(width[i], 1U), p); };

    unsigned    free_units = p;
    double      now        = 0.0;
    std::size_t finished   = 0;
    while (finished < n) {
        while (!ready.empty() && units(ready.front()) <= free_units) {
            std::ranges::pop_heap(ready, runs_first);
            std::size_t const i = ready.back();
            ready.pop_back();
            free_units -= units(i);
            running.emplace_back(now + times[i], i);
            std::ranges::push_heap(running, finish_later);
        }
        if (running.empty()) {
            break; // unreachable on an acyclic graph; a guard, not a case
        }
        now = running.front().first;
        if (now > limit) {
            return now;
        }
        while (!running.empty() && running.front().first <= now) {
            std::ranges::pop_heap(running, finish_later);
            std::size_t const i = running.back().second;
            running.pop_back();
            free_units += units(i);
            finished++;
            for (std::size_t const succ : deps.successors[i]) {
                if (--waiting_on[succ] == 0) {
                    push_ready(succ);
                }
            }
        }
    }
    return now;
}

} // namespace

ThreadPlanning::ThreadPlanning() : ThreadPlanning(CostModel::detect_default(), 0) {
}

ThreadPlanning::ThreadPlanning(unsigned max_threads) : ThreadPlanning(CostModel::detect_default(), max_threads) {
}

ThreadPlanning::ThreadPlanning(CostModel cost_model, unsigned max_threads)
    : _cost_model(std::move(cost_model)), _requested_threads(max_threads) {
}

std::vector<std::string> ThreadPlanning::explain() const {
    if (_stats.planned_threads == 0) {
        return {};
    }
    std::vector<std::string> lines;
    lines.push_back(fmt::format("planned {} node(s) wide (max width {}) for {} thread(s)", _stats.num_widened, _stats.max_width,
                                _stats.planned_threads));
    lines.push_back(fmt::format("serial times: {} node(s) from recorded replays, {} from the cost model", _stats.num_from_timings,
                                _stats.num_from_model));
    lines.push_back(fmt::format("estimated makespan {:.1f} us -> {:.1f} us", _stats.makespan_before_us, _stats.makespan_after_us));
    return lines;
}

bool ThreadPlanning::transform(Graph &graph) {
    unsigned p = _requested_threads;
    if (p == 0) {
        // The budget is what the executor rations against, so planning against
        // anything else would be planned stale from the start.
        auto &budget = task_pool::WidthBudget::get_singleton();
        budget.sync_machine_width();
        p = std::max(1U, budget.total());
    }
    _stats.planned_threads = p;

    SubPlan const top             = plan_graph(graph, p);
    _stats.makespan_before_us     = top.before_us;
    _stats.makespan_after_us      = top.makespan_us;
    _stats.critical_path_after_us = top.cp_us;
    _stats.area_after_us          = top.area_us;

    // Which bound is binding is the whole diagnosis: a plan whose area already
    // matches its critical path has nothing widening can buy, and only these
    // two numbers say whether that is the graph's fault or the model's.
    report(1, fmt::format("critical path {:.1f} -> {:.1f} us, area {:.1f} -> {:.1f} us, serial sum {:.1f} us "
                          "({} node(s) measured, {} from the model)",
                          top.cp_before_us, top.cp_us, top.area_before_us, top.area_us, top.serial_us, _stats.num_from_timings,
                          _stats.num_from_model));

    if (_stats.num_route_pinned > 0) {
        report(1, fmt::format("pinned the kernel route of {} contraction node(s), so widths move without moving bits",
                              _stats.num_route_pinned));
    }

    if (_stats.num_widened == 0) {
        report(1, fmt::format("no node earned a width above 1 on {} thread(s)", p));
    } else {
        report(1, fmt::format("widened {} node(s) up to width {}; estimated makespan {:.1f} us -> {:.1f} us", _stats.num_widened,
                              _stats.max_width, _stats.makespan_before_us, _stats.makespan_after_us));
    }

    // A width is metadata the executor reads; nothing structural moved, so the
    // graph is not "modified" in the sense the pass manager's validator means.
    return false;
}

ThreadPlanning::SubPlan ThreadPlanning::plan_graph(Graph &graph, unsigned p) {
    SubPlan result;

    // Positions must be topological for the two single-pass longest-path
    // sweeps below, and the dependency lists are keyed by position. Both are
    // exactly what execute() would build, and this is a no-op on a graph that
    // already has them.
    graph.topological_sort();

    auto const       &nodes = graph.nodes();
    std::size_t const n     = nodes.size();
    graph.set_planned_thread_count(p);
    if (n == 0) {
        return result;
    }

    auto const          &deps    = graph.dependencies();
    DeviceProfile const &profile = _cost_model.device(Target::CPU);
    if (deps.successors.size() != n || deps.predecessors.size() != n) {
        // Nothing to plan against; leave every width alone rather than write a
        // plan from a dependency view that does not describe this node list.
        note_skip("dependency lists do not match the node list");
        return result;
    }

    // Bodies first: a container is priced by what it will run, and its body's
    // nodes need their own widths whether or not the container earns one.
    std::vector<double> body_serial_us(n, 0.0);
    for (std::size_t i = 0; i < n; i++) {
        // Each child is planned as though it owned the whole machine. It does not have to share P
        // with the parent here, because the one process-wide WidthBudget composes the two at run
        // time: the container's own unit is lent back for the duration of the nested replay, so the
        // child is admitted against a budget nobody else is holding. A conditional runs only one
        // branch, so its cost is the worse of the two rather than their sum.
        graph.for_each_child(
            i, [&](Graph &child) { body_serial_us[i] = std::max(body_serial_us[i], plan_graph(child, p).serial_us); },
            /*include_setup=*/false);
        // A setup body runs once per bind rather than once per replay, so it adds nothing to what
        // this graph's replay costs. Its nodes are planned all the same, because an unplanned body
        // run by the dataflow executor would run its independent nodes at once, each at the
        // machine's width.
        if (auto const *setup = nodes[i].op_data.get_if<SetupDescriptor>(); setup != nullptr && setup->body) {
            (void)plan_graph(*setup->body, p);
        }
    }

    // Recorded medians, keyed by node id. A replay writes one sample per node
    // execution, so a node inside a loop body has as many as the loop ran.
    std::unordered_map<NodeId, std::vector<double>> samples;
    std::unordered_map<NodeId, unsigned>            sample_width;
    for (auto const &timing : graph.timing_report()) {
        samples[timing.id].push_back(timing.duration_ms);
        // The width that produced this sample. A replay places every sample for
        // one node at the same width, so the last one wins and they agree.
        sample_width[timing.id] = timing.width;
    }

    // One profile and one graph for the whole sweep, so a contraction layout repeated across nodes
    // is described to the packed engine and priced once.
    detail::ContractionPriceMemo memo;
    std::vector<NodeCost>        cost(n);
    for (std::size_t i = 0; i < n; i++) {
        Node const                &node  = nodes[i];
        NodeCost                  &c     = cost[i];
        detail::ModelledCost const model = detail::model_cost(graph, node, profile, &memo);

        c.bytes         = model.bytes;
        c.family        = model.family;
        c.route         = model.route;
        c.speedup       = model.speedup;
        c.members       = model.members;
        c.member_extent = model.member_extent;

        auto const sit      = samples.find(node.id);
        bool const measured = sit != samples.end();
        if (auto it = sit; measured) {
            // A measurement is t(w) for the width it ran at, and everything
            // downstream - the fork floor, the widening search - reads t1_us as
            // the SERIAL time. Undo the width: t(1) = (t(w) - fee(w)) * s(w), the
            // fee being zero except where the curve is net of it.
            //
            // Without this the pass is self-defeating. A node the previous plan
            // widened reports a duration smaller by its own speedup, so it
            // looks cheaper than it is, drops under the fork floor and is
            // narrowed back to 1 - and the better the widening worked, the more
            // certainly it is undone. Measured on the DLPNO CC residual, the
            // armed re-plan was slower than no re-plan at all in six paired
            // trials out of six.
            //
            // A width of 0 means the executor did not place this node, so the
            // duration is already serial and needs nothing.
            double measured = median_us(it->second);
            if (auto const w = sample_width[node.id]; w > 1) {
                // A fee the model puts above the sample is the model's error, not negative work.
                measured = std::max(measured - region_fee_at(c, profile, w), 0.25 * measured) * speedup_at(c, profile, w);
            }
            c.t1_us = measured;
            _stats.num_from_timings++;
        } else {
            _stats.num_from_model++;
            // Priced by the body it runs, so a loop full of fat work sits on the
            // critical path where it belongs even though the container itself is
            // width 1. Every other node is priced by the shared model.
            c.t1_us = is_control_flow_priced_by_body(node) ? body_serial_us[i] : model.t1_us;
        }

        result.serial_us += c.t1_us;

        // The census a "where does the time go" question is answered from:
        // every node's serial estimate, where it came from, and the curve that
        // will price its widening. Level 3 because it is one line per node.
        report(3, fmt::format("node '{}' [{}] t1 {:.1f} us {} ({}, {} bytes)", node.label, node.kind, c.t1_us,
                              measured ? "measured" : "model", to_string(c.family), c.bytes));

        // Settle the route before the widths, and only where a width could have
        // moved it. On one thread nothing widens, so nothing here would change a
        // decision - and a pin that changes no decision would only change an
        // answer, so a serial plan leaves the dispatch exactly as it found it.
        if (p > 1) {
            packed_gemm::KernelRoute const pin = route_pin_for(node);
            if (auto *desc = node.op_data.get_if<EinsumDescriptor>();
                pin != packed_gemm::KernelRoute::Adaptive && desc != nullptr && desc->site) {
                desc->site->route = pin;
                _stats.num_route_pinned++;
                report(3, fmt::format("node '{}' pinned to the {} kernel route", node.label,
                                      pin == packed_gemm::KernelRoute::Packed ? "packed" : "vendor"));
            }
            // The vendor route is only deterministic at a width that cannot
            // move, so pinning it and freezing the width are one decision.
            if (pin == packed_gemm::KernelRoute::Vendor) {
                c.frozen = true;
            }
        }

        if (policy_forbids_width(node)) {
            c.frozen = true;
            note_skip("policy forbids a width above 1", fmt::format("node '{}'", node.label));
        } else if (c.t1_us < kSerialFloorUs) {
            c.frozen = true;
            note_skip("serial time below the fork floor", fmt::format("node '{}' at {:.1f} us", node.label, c.t1_us));
        }
    }

    // t_i(w). The fixed launch cost is paid whatever the width, so it comes out
    // before the division and goes back after: a plan must never be able to buy
    // its way below the floor a kernel costs to start. A node whose curve is net
    // of its region's fork pays that on top, once per call: it is what keeps a
    // short batch narrow on a curve measured for a long one.
    auto time_at = [&](std::size_t i, unsigned width) { return detail::time_at_width(cost[i], profile, width); };

    std::vector<unsigned> const rungs = (profile.max_threads == p) ? profile.width_rungs() : width_rungs_for(p);
    std::vector<unsigned>       width(n, 1);
    // Out of the search's running: policy-frozen and floor-frozen from the
    // start, plus whatever the search rejects. Deliberately NOT the same flag
    // as NodeCost::frozen, which would make t_i(w) forget a width the plan had
    // already taken the moment the node stopped being a candidate.
    std::vector<char> exhausted(n, 0);
    for (std::size_t i = 0; i < n; i++) {
        exhausted[i] = cost[i].frozen ? 1 : 0;
    }
    // t_i(width_i), kept current as widths move: a round changes one node's width, so it re-prices
    // that node and no other. Pricing walks the speedup curves, and doing it for every node on every
    // round was most of what a large graph's search cost.
    std::vector<double> times(n, 0.0);
    for (std::size_t i = 0; i < n; i++) {
        times[i] = time_at(i, width[i]);
    }
    std::vector<double> bottom(n, 0.0);
    std::vector<double> top(n, 0.0);

    // Each node's next rung and its time there, for the candidate scan; re-priced with the node.
    std::vector<unsigned> next_width(n, 0);
    std::vector<double>   next_time(n, 0.0);
    auto const            price_next = [&](std::size_t i) {
        next_width[i] = next_rung(rungs, width[i]);
        next_time[i]  = next_width[i] != 0 ? time_at(i, next_width[i]) : 0.0;
    };
    for (std::size_t i = 0; i < n; i++) {
        if (exhausted[i] == 0) {
            price_next(i);
        }
    }

    // Longest path to a sink (bottom) and from a source (top), both in
    // estimated time. Positions are topological, so one sweep each way is
    // enough, and a node lies on a critical path exactly when top + bottom
    // reaches the longest path's length.
    auto recompute = [&]() {
        double critical = 0.0;
        double area_sum = 0.0;
        for (std::size_t i = 0; i < n; i++) {
            area_sum += static_cast<double>(width[i]) * times[i];
        }
        for (std::size_t k = n; k-- > 0;) {
            double longest = 0.0;
            for (std::size_t const succ : deps.successors[k]) {
                longest = std::max(longest, bottom[succ]);
            }
            bottom[k] = longest + times[k];
            critical  = std::max(critical, bottom[k]);
        }
        for (std::size_t k = 0; k < n; k++) {
            double earliest = 0.0;
            for (std::size_t const pred : deps.predecessors[k]) {
                earliest = std::max(earliest, top[pred] + times[pred]);
            }
            top[k] = earliest;
        }
        return std::pair<double, double>{critical, area_sum / static_cast<double>(p)};
    };

    AdmissionScratch admission;
    auto [cp, area]       = recompute();
    double scheduled      = simulate_admission(deps, times, width, bottom, p, admission);
    result.before_us      = scheduled;
    result.cp_before_us   = cp;
    result.area_before_us = area;

    // The widths at the last STRICT improvement, which is what the plan ends up
    // being. Kept separately from the widths the search is currently holding,
    // because the search is allowed to cross a plateau to reach the next
    // improvement and must not be able to leave the graph standing on one.
    std::vector<unsigned> best_widths   = width;
    double                best_makespan = scheduled;
    std::size_t           rounds_taken  = 0;
    std::size_t           rounds_undone = 0;

    if (p > 1) {
        // Each round either widens a node one rung or freezes one out of the
        // running, and both are finite, so the cap is a guard against a cost
        // model that reports a gain it cannot deliver rather than a real bound.
        std::size_t const max_rounds = n * (rungs.size() + 1) + 16;
        for (std::size_t round = 0; round < max_rounds; round++) {
            std::size_t candidate       = n;
            unsigned    candidate_width = 0;
            double      candidate_score = 0.0;
            for (std::size_t i = 0; i < n; i++) {
                if (exhausted[i] != 0 || top[i] + bottom[i] < cp - kEpsilonUs) {
                    continue; // frozen, or not on a critical path
                }
                unsigned const wider = next_width[i];
                if (wider == 0) {
                    continue;
                }
                double const t_wide = next_time[i];
                double const gain   = times[i] - t_wide;
                if (gain <= kEpsilonUs) {
                    continue;
                }
                // Area the step consumes, in the same units as the makespan.
                double const added = std::max(kEpsilonUs, (static_cast<double>(wider) * t_wide - static_cast<double>(width[i]) * times[i]) /
                                                              static_cast<double>(p));
                double const score = gain / added;
                if (score > candidate_score) {
                    candidate       = i;
                    candidate_width = wider;
                    candidate_score = score;
                }
            }
            if (candidate == n) {
                break;
            }

            unsigned const previous      = width[candidate];
            double const   previous_time = times[candidate];
            width[candidate]             = candidate_width;
            times[candidate]             = next_time[candidate];
            auto [cp2, area2]            = recompute();
            // Cut off past the acceptance threshold: beyond it the step is rejected, and the
            // makespan of a rejected step is never read.
            double const scheduled2 = simulate_admission(deps, times, width, bottom, p, admission, scheduled + kEpsilonUs);

            // A step is taken when it does not make the simulated schedule
            // longer. It is not REQUIRED to shorten it, because the graph this
            // exists for has several fat nodes side by side on the critical
            // path and widening the first of them buys nothing until the last
            // one is widened too; a strictly-improving rule stops on that
            // plateau and plans nothing at all. What is required to improve is
            // the plan that gets kept, which is the snapshot below.
            if (scheduled2 <= scheduled + kEpsilonUs) {
                cp        = cp2;
                area      = area2;
                scheduled = scheduled2;
                rounds_taken++;
                price_next(candidate);
                if (scheduled < best_makespan - kEpsilonUs) {
                    best_makespan = scheduled;
                    best_widths   = width;
                }
                continue;
            }

            width[candidate] = previous;
            times[candidate] = previous_time;
            rounds_undone++;
            auto reverted    = recompute();
            cp               = reverted.first;
            area             = reverted.second;
            // Rejected once, never reconsidered: the threads this rung takes
            // hold up more work than the node's own speedup returns, and every
            // later round has widened more nodes to compete with it, not fewer.
            // Freezing it is also what bounds the loop.
            exhausted[candidate] = 1;
            note_skip("widening would lengthen the simulated schedule", fmt::format("node '{}'", nodes[candidate].label));
        }
    } else {
        note_skip("machine has one thread");
    }

    // Final widths, and the priorities that order admission under them.
    width = best_widths;
    for (std::size_t i = 0; i < n; i++) {
        times[i] = time_at(i, width[i]);
    }
    // Not `far`: <windows.h> still defines it as an empty legacy segment
    // keyword, so a binding by that name expands to nothing there.
    auto [final_cp, final_area] = recompute();
    cp                          = final_cp;
    area                        = final_area;
    for (std::size_t i = 0; i < n; i++) {
        NodeSchedule schedule = schedule_of(nodes[i]);
        schedule.thread_width = static_cast<std::uint16_t>(std::min<unsigned>(width[i], p));
        // Nanoseconds, and never 0: 0 is how a node says it was never planned.
        schedule.admission_priority = std::max<std::int64_t>(1, std::llround(bottom[i] * 1e3));
        graph.set_schedule(i, schedule);
        if (width[i] > 1) {
            _stats.num_widened++;
            _stats.max_width = std::max(_stats.max_width, width[i]);
            report(2, fmt::format("node '{}' at width {} ({:.1f} us -> {:.1f} us)", nodes[i].label, width[i], cost[i].t1_us, times[i]));
        }
    }

    result.cp_us       = cp;
    result.area_us     = area;
    result.makespan_us = simulate_admission(deps, times, width, bottom, p, admission);
    // What the search cost, beside what it bought: a round is a sweep and a simulation over the
    // whole graph, so the count is how a slow plan explains itself.
    report(1, fmt::format("searched {} node(s) in {} round(s): {} widening(s) kept, {} undone", n, rounds_taken + rounds_undone,
                          rounds_taken, rounds_undone));
    return result;
}

EINSUMS_NAMESPACE_END(compute_graph::passes)
