//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The resident device model (option::GpuResidency, gpu::Mirror): device copies live on a tensor's
// storage block, survive replays and graphs, are shared by every view of the storage, and are
// kept coherent with the host at every host access. On a CPU build the mock backend's device
// memory is a separate heap buffer, so every copy and every coherence decision here is real.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/GPU/Residency.hpp>
#include <Einsums/GPU/Runtime.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <cstddef>
#include <vector>

#include <Einsums/Testing.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// Turns the resident model on for one test and restores the previous setting.
struct ResidencyOn {
    bool previous{config::get(option::GpuResidency)};
    ResidencyOn() { config::set(option::GpuResidency, true); }
    ~ResidencyOn() { config::set(option::GpuResidency, previous); }
    ResidencyOn(ResidencyOn const &)            = delete;
    ResidencyOn &operator=(ResidencyOn const &) = delete;
};

RuntimeTensor<double> filled(char const *name, std::size_t rows, std::size_t cols, double seed) {
    RuntimeTensor<double> t(name, std::vector<std::size_t>{rows, cols});
    for (std::size_t i = 0; i < t.size(); ++i) {
        t.data()[i] = seed + 0.25 * static_cast<double>(i % 7) - 0.125 * static_cast<double>(i % 5);
    }
    return t;
}

/// The host copy of @p t's storage, brought current: the explicit form of what a numpy export or
/// an eager call does implicitly.
template <typename T>
void to_host(RuntimeTensor<T> &t) {
    gpu::slot_host_read(t.storage()->mirror);
}

} // namespace

TEST_CASE("GpuResidency - a mirror is shared by every view of one storage", "[ComputeGraph][GpuResidency]") {
    RuntimeTensor<double>     T = filled("T", 6, 4, 1.0);
    std::vector<std::size_t> const dims{3, 4};
    std::vector<std::size_t> const strides{1, 6}; // column-major 6x4
    RuntimeTensorView<double>      top(T, dims, strides, std::vector<std::size_t>{0, 0});
    RuntimeTensorView<double>      bottom(T, dims, strides, std::vector<std::size_t>{3, 0});

    REQUIRE(top.storage().get() == static_cast<detail::StorageBase *>(T.storage().get()));
    REQUIRE(bottom.storage().get() == top.storage().get());

    auto *storage = T.storage().get();
    auto  mirror  = gpu::ensure_mirror(storage->mirror, storage->base, storage->bytes);
    CHECK(gpu::ensure_mirror(top.storage()->mirror, storage->base, storage->bytes) == mirror);
    CHECK(mirror->translate(bottom.data()) == static_cast<char *>(mirror->device_base()) + 3 * sizeof(double));
}

TEST_CASE("GpuResidency - a device write reaches the host at the next host read", "[ComputeGraph][GpuResidency]") {
    RuntimeTensor<double> T       = filled("T", 4, 4, 0.0);
    auto                 *storage = T.storage().get();
    auto                  mirror  = gpu::ensure_mirror(storage->mirror, storage->base, storage->bytes);

    // Stand in for a kernel: write new values straight into device memory.
    std::vector<double> next(T.size(), 3.5);
    void               *device = mirror->for_device_write(true);
    gpu::memcpy_host_to_device(device, next.data(), next.size() * sizeof(double));
    CHECK(mirror->validity() == gpu::Validity::Device);
    CHECK(T.data()[0] != 3.5); // the host copy is stale until something asks for it

    // A read through any pointer inside the allocation - here, an element in the middle.
    gpu::host_read(T.data() + 5, sizeof(double));
    CHECK(mirror->validity() == gpu::Validity::Both);
    for (std::size_t i = 0; i < T.size(); ++i) {
        CHECK(T.data()[i] == 3.5);
    }
}

TEST_CASE("GpuResidency - a writable buffer export marks the device copy stale", "[ComputeGraph][GpuResidency]") {
    RuntimeTensor<double> T       = filled("T", 4, 4, 0.0);
    auto                 *storage = T.storage().get();
    auto                  mirror  = gpu::ensure_mirror(storage->mirror, storage->base, storage->bytes);
    (void)mirror->for_device_read();
    REQUIRE(mirror->validity() == gpu::Validity::Both);

    (void)T.exported_data(); // what numpy's buffer request calls
    CHECK(mirror->validity() == gpu::Validity::Host);
}

TEST_CASE("GpuResidency - relocating the storage drops its mirror", "[ComputeGraph][GpuResidency]") {
    auto const before = gpu::residency_counters().mirrors;
    {
        RuntimeTensor<double> T       = filled("T", 4, 4, 0.0);
        auto                 *storage = T.storage().get();
        (void)gpu::ensure_mirror(storage->mirror, storage->base, storage->bytes);
        CHECK(gpu::residency_counters().mirrors == before + 1);
    }
    // The storage died with the tensor, and its device copy with it: a recycled host address can
    // never find a stale mirror.
    CHECK(gpu::residency_counters().mirrors == before);
}

TEST_CASE("GpuResidency - a replayed graph uploads its inputs once", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    RuntimeTensor<double> A = filled("A", 8, 6, 0.5);
    RuntimeTensor<double> B = filled("B", 6, 5, -0.25);
    RuntimeTensor<double> C("C", std::vector<std::size_t>{8, 5});
    C.zero();

    cg::Graph graph{"resident-gemm"};
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }

    gpu::reset_residency_counters();
    graph.execute();
    auto const first = gpu::residency_counters();
    CHECK(first.uploads == 3); // A and B, and C, which is not known to be overwritten in full
    CHECK(first.downloads == 0);

    graph.execute();
    graph.execute();
    auto const later = gpu::residency_counters();
    CHECK(later.uploads == first.uploads); // nothing moved: every operand is still resident
    CHECK(later.downloads == 0);

    to_host(C);
    CHECK(gpu::residency_counters().downloads == 1);
    einsums::testing::require_tensors_close(C, einsums::testing::reference_einsum("ij <- ik ; kj", A, B));
}

TEST_CASE("GpuResidency - a host node reads a device result through the mirror", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    RuntimeTensor<double> A = filled("A", 5, 5, 0.75);
    RuntimeTensor<double> B = filled("B", 5, 5, 0.1);
    RuntimeTensor<double> C("C", std::vector<std::size_t>{5, 5});
    RuntimeTensor<double> D("D", std::vector<std::size_t>{5, 5});
    C.zero();
    D.zero();

    cg::Graph graph{"resident-mixed"};
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B); // device
        cg::permute("ji <- ij", 0.0, &D, 1.0, C);        // no device kernel: runs on the host
    }
    graph.execute();

    // The permute had to see the GEMM's result, which existed only on the device.
    auto const gemm = einsums::testing::reference_einsum("ij <- ik ; kj", A, B);
    einsums::testing::require_tensors_close(D, einsums::testing::reference_permute("ji <- ij", gemm));
}

TEST_CASE("GpuResidency - a host write between replays is uploaded again", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    RuntimeTensor<double> A = filled("A", 4, 3, 0.5);
    RuntimeTensor<double> B = filled("B", 3, 4, 0.2);
    RuntimeTensor<double> C("C", std::vector<std::size_t>{4, 4});
    C.zero();

    cg::Graph graph{"resident-rewrite"};
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }
    graph.execute();

    // The host changes A, as Python does through a numpy export, between replays.
    double *a = A.exported_data();
    for (std::size_t i = 0; i < A.size(); ++i) {
        a[i] = -a[i] + 0.0625 * static_cast<double>(i);
    }
    graph.execute();

    to_host(C);
    einsums::testing::require_tensors_close(C, einsums::testing::reference_einsum("ij <- ik ; kj", A, B));
}

TEST_CASE("GpuResidency - two graphs share one resident tensor", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    RuntimeTensor<double> A = filled("A", 6, 6, 0.3);
    RuntimeTensor<double> B = filled("B", 6, 6, -0.4);
    RuntimeTensor<double> C("C", std::vector<std::size_t>{6, 6});
    RuntimeTensor<double> E("E", std::vector<std::size_t>{6, 6});
    C.zero();
    E.zero();

    cg::Graph produce{"produce"};
    cg::Graph consume{"consume"};
    {
        cg::CaptureGuard const guard(produce);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }
    {
        cg::CaptureGuard const guard(consume);
        cg::einsum("ij <- ik ; kj", 0.0, &E, 1.0, C, B);
    }

    produce.execute();
    gpu::reset_residency_counters();
    consume.execute();
    // C went from one graph to the other on the device; only E, never seen before, was uploaded.
    CHECK(gpu::residency_counters().downloads == 0);
    CHECK(gpu::residency_counters().uploads == 1);

    to_host(E);
    auto const c = einsums::testing::reference_einsum("ij <- ik ; kj", A, B);
    einsums::testing::require_tensors_close(E, einsums::testing::reference_einsum("ij <- ik ; kj", c, B));
}

TEST_CASE("GpuResidency - a grouped batched GEMM of view members runs on the device", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    // Two shapes; every A is a column block of one parent, so the members share one storage and
    // one mirror, the way DLPNO's bucket stores are laid out.
    RuntimeTensor<double> parent = filled("parent", 5, 4 + 4 + 3, 0.2);
    std::vector<std::size_t> const col_strides{1, 5};
    RuntimeTensorView<double> a0(parent, std::vector<std::size_t>{5, 4}, col_strides, std::vector<std::size_t>{0, 0});
    RuntimeTensorView<double> a1(parent, std::vector<std::size_t>{5, 4}, col_strides, std::vector<std::size_t>{0, 4});
    RuntimeTensorView<double> a2(parent, std::vector<std::size_t>{5, 3}, col_strides, std::vector<std::size_t>{0, 8});
    RuntimeTensor<double> b0 = filled("b0", 4, 6, 0.1);
    RuntimeTensor<double> b1 = filled("b1", 4, 6, -0.3);
    RuntimeTensor<double> b2 = filled("b2", 3, 2, 0.7);
    RuntimeTensor<double> c0("c0", std::vector<std::size_t>{5, 6});
    RuntimeTensor<double> c1("c1", std::vector<std::size_t>{5, 6});
    RuntimeTensor<double> c2("c2", std::vector<std::size_t>{5, 2});
    for (auto *c : {&c0, &c1, &c2}) {
        c->zero();
    }

    cg::Graph graph{"resident-grouped"};
    {
        cg::CaptureGuard const guard(graph);
        cg::grouped_batched_gemm(1.0, std::vector<RuntimeTensorView<double> const *>{&a0, &a1, &a2},
                                 std::vector<RuntimeTensor<double> const *>{&b0, &b1, &b2}, 0.0,
                                 std::vector<RuntimeTensor<double> *>{&c0, &c1, &c2});
    }
    REQUIRE(graph.nodes()[0].kind == cg::OpKind::GroupedBatchedGemm);

    gpu::reset_residency_counters();
    graph.execute();
    graph.execute();
    // parent, three B and three C, once each; nothing came back to the host.
    CHECK(gpu::residency_counters().uploads == 7);
    CHECK(gpu::residency_counters().downloads == 0);
    CHECK(c0.storage()->mirror->validity() == gpu::Validity::Device);

    for (auto *c : {&c0, &c1, &c2}) {
        to_host(*c);
    }
    einsums::testing::require_tensors_close(c0, einsums::testing::reference_einsum("ij <- ik ; kj", a0, b0));
    einsums::testing::require_tensors_close(c1, einsums::testing::reference_einsum("ij <- ik ; kj", a1, b1));
    einsums::testing::require_tensors_close(c2, einsums::testing::reference_einsum("ij <- ik ; kj", a2, b2));
}

TEST_CASE("GpuResidency - a blocked grouped GEMM writes its blocks on the device", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    // The DLPNO overlap-build layout: one destination per shape class, each member a column block.
    RuntimeTensor<double> base0("base0", std::vector<std::size_t>{4, 5 * 2});
    RuntimeTensor<double> base1("base1", std::vector<std::size_t>{3, 2 * 1});
    base0.zero();
    base1.zero();
    RuntimeTensor<double> a00 = filled("a00", 4, 6, 0.1), a01 = filled("a01", 4, 6, 0.4), a10 = filled("a10", 3, 6, -0.2);
    RuntimeTensor<double> b00 = filled("b00", 6, 5, 0.3), b01 = filled("b01", 6, 5, -0.5), b10 = filled("b10", 6, 2, 0.6);

    cg::Graph graph{"resident-grouped-blocked"};
    {
        cg::CaptureGuard const guard(graph);
        cg::grouped_batched_gemm_blocked(1.0, std::vector<RuntimeTensor<double> const *>{&a00, &a01, &a10},
                                         std::vector<RuntimeTensor<double> const *>{&b00, &b01, &b10}, 0.0,
                                         std::vector<RuntimeTensor<double> *>{&base0, &base0, &base1},
                                         std::vector<std::size_t>{0, 5 * 4, 0});
    }
    graph.execute();
    REQUIRE(base0.storage()->mirror != nullptr);
    REQUIRE(base1.storage()->mirror != nullptr);
    CHECK(base0.storage()->mirror->validity() == gpu::Validity::Device);
    CHECK(base1.storage()->mirror->validity() == gpu::Validity::Device);

    to_host(base0);
    to_host(base1);
    std::vector<std::size_t> const col_strides{1, 4};
    RuntimeTensorView<double> const blk0(base0, std::vector<std::size_t>{4, 5}, col_strides, std::vector<std::size_t>{0, 0});
    RuntimeTensorView<double> const blk1(base0, std::vector<std::size_t>{4, 5}, col_strides, std::vector<std::size_t>{0, 5});
    einsums::testing::require_tensors_close(blk0, einsums::testing::reference_einsum("ij <- ik ; kj", a00, b00));
    einsums::testing::require_tensors_close(blk1, einsums::testing::reference_einsum("ij <- ik ; kj", a01, b01));
    einsums::testing::require_tensors_close(base1, einsums::testing::reference_einsum("ij <- ik ; kj", a10, b10));
}

TEST_CASE("GpuResidency - a scale of a strided view stays on its elements", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    // Guards the level-1 device path against views: it once took the element count from the
    // registered byte size with increment 1, which scales the wrong elements of a strided view.
    RuntimeTensor<double>     T = filled("T", 6, 4, 1.0);
    std::vector<double> const before(T.data(), T.data() + T.size());
    RuntimeTensorView<double> row(T, std::vector<std::size_t>{4}, std::vector<std::size_t>{6}, std::vector<std::size_t>{2, 0});

    cg::Graph graph{"resident-scale-view"};
    {
        cg::CaptureGuard const guard(graph);
        cg::scale(3.0, &row);
    }
    graph.execute();
    to_host(T);
    for (std::size_t i = 0; i < 6; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            std::size_t const at = i + 6 * j; // column-major
            CHECK(T.data()[at] == before[at] * (i == 2 ? 3.0 : 1.0));
        }
    }
}

TEST_CASE("GpuResidency - a uniform batched GEMM with transposes runs on the device", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    // C_i = 0.5 A_i^T B_i^T + 2 C_i: beta != 0, so each C is read on the device too.
    RuntimeTensor<double> a0 = filled("a0", 6, 4, 0.1), a1 = filled("a1", 6, 4, -0.2);
    RuntimeTensor<double> b0 = filled("b0", 3, 6, 0.3), b1 = filled("b1", 3, 6, 0.5);
    RuntimeTensor<double> c0 = filled("c0", 4, 3, 1.0), c1 = filled("c1", 4, 3, -1.0);
    auto const c0_start = einsums::testing::reference_of(c0);
    auto const c1_start = einsums::testing::reference_of(c1);

    cg::Graph graph{"resident-batched"};
    {
        cg::CaptureGuard const guard(graph);
        cg::batched_gemm(0.5, std::vector<RuntimeTensor<double> const *>{&a0, &a1}, std::vector<RuntimeTensor<double> const *>{&b0, &b1},
                         2.0, std::vector<RuntimeTensor<double> *>{&c0, &c1}, true, true);
    }
    REQUIRE(graph.nodes()[0].kind == cg::OpKind::BatchedGemm);
    graph.execute();
    REQUIRE(c0.storage()->mirror != nullptr);
    CHECK(c0.storage()->mirror->validity() == gpu::Validity::Device);

    to_host(c0);
    to_host(c1);
    einsums::testing::require_tensors_close(c0, einsums::testing::reference_einsum("ij <- ki ; jk", 2.0, c0_start, 0.5, a0, b0));
    einsums::testing::require_tensors_close(c1, einsums::testing::reference_einsum("ij <- ki ; jk", 2.0, c1_start, 0.5, a1, b1));
}

TEST_CASE("GpuResidency - an eager op sees a device result and its write reaches the device", "[ComputeGraph][GpuResidency]") {
    ResidencyOn const on;

    RuntimeTensor<double> A = filled("A", 5, 4, 0.3);
    RuntimeTensor<double> B = filled("B", 4, 5, -0.1);
    RuntimeTensor<double> C("C", std::vector<std::size_t>{5, 5});
    RuntimeTensor<double> E("E", std::vector<std::size_t>{5, 5});
    C.zero();
    E.zero();

    cg::Graph produce{"resident-produce"};
    cg::Graph consume{"resident-consume"};
    {
        cg::CaptureGuard const guard(produce);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }
    {
        cg::CaptureGuard const guard(consume);
        cg::einsum("ij <- ik ; kj", 0.0, &E, 1.0, C, C);
    }
    produce.execute(); // C exists only on the device now

    // Eager, between the graphs: must read the device result and must not be lost to the next
    // device read of C.
    cg::scale(2.0, &C);
    consume.execute();

    to_host(E);
    auto const twice_c = einsums::testing::reference_einsum("ij <- ik ; kj", 2.0, A, B);
    einsums::testing::require_tensors_close(E, einsums::testing::reference_einsum("ij <- ik ; kj", twice_c, twice_c));
}
