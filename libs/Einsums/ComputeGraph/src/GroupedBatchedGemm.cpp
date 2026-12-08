//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/Detail/GroupedBatchedGemm.hpp>
#include <Einsums/ComputeGraph/Options.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/GPU/BLAS.hpp>
#include <Einsums/GPU/Residency.hpp>
#include <Einsums/Runtime/RuntimeConfiguration.hpp>

#include <cstddef>
#include <unordered_set>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

bool grouped_gemm_group_profiling() {
    // Read fresh rather than caching in a static: a capture can happen before
    // or after the option is set, and freezing the first answer would make the
    // flag depend on which graph was built first. Guarded because the config
    // singleton is only there once the runtime is up, and building a graph
    // without one is legal.
    try {
        return config::get(option::GraphProfileGroups);
    } catch (...) {
        return false;
    }
}

namespace {
thread_local ResidentOffer *t_offer = nullptr;
} // namespace

ResidentOffer *current_resident_offer() noexcept {
    return t_offer;
}

ResidentOfferScope::ResidentOfferScope(ResidentOffer &offer) noexcept : _previous(t_offer) {
    t_offer = &offer;
}

ResidentOfferScope::~ResidentOfferScope() {
    t_offer = _previous;
}

namespace {

/// Elements spanned by a column-major rows x cols operand with leading dimension @p ld.
std::size_t span_elements(std::size_t rows, std::size_t cols, std::size_t ld) {
    return rows == 0 || cols == 0 ? 0 : (cols - 1) * ld + rows;
}

/// Resolves member pointers to mirrors, remembering the last hit: a group's members usually sit
/// in a few storages, so most lookups skip the index.
class MirrorLookup {
  public:
    gpu::Mirror *find(void const *ptr, std::size_t bytes) {
        if (_last != nullptr && _last->contains(ptr) && _last->contains(static_cast<char const *>(ptr) + bytes)) {
            return _last;
        }
        _last = gpu::mirror_containing(ptr, bytes);
        return _last;
    }

  private:
    gpu::Mirror *_last{nullptr};
};

} // namespace

template <typename T>
bool resident_gemm_batch_grouped(GroupedGemmPlan<T> const &p, T const *const *a, T const *const *b, T *const *c) {
    auto const          groups = p.size.size();
    std::size_t const   total  = static_cast<std::size_t>(p.total);
    std::vector<T const *> dev_a(total), dev_b(total);
    std::vector<T *>       dev_c(total);
    std::vector<gpu::Mirror *> mirror_a(total), mirror_b(total), mirror_c(total);

    // Find every member's mirror before changing any validity, so a decline leaves no trace.
    MirrorLookup lookup;
    for (std::size_t g = 0; g < groups; ++g) {
        auto const m = static_cast<std::size_t>(p.m[g]), n = static_cast<std::size_t>(p.n[g]), k = static_cast<std::size_t>(p.k[g]);
        bool const ta = p.transa[g] != 'n' && p.transa[g] != 'N';
        bool const tb = p.transb[g] != 'n' && p.transb[g] != 'N';
        std::size_t const a_bytes = sizeof(T) * span_elements(ta ? k : m, ta ? m : k, static_cast<std::size_t>(p.lda[g]));
        std::size_t const b_bytes = sizeof(T) * span_elements(tb ? n : k, tb ? k : n, static_cast<std::size_t>(p.ldb[g]));
        std::size_t const c_bytes = sizeof(T) * span_elements(m, n, static_cast<std::size_t>(p.ldc[g]));
        auto const first = static_cast<std::size_t>(p.first[g]);
        for (std::size_t i = first; i < first + static_cast<std::size_t>(p.size[g]); ++i) {
            mirror_a[i] = lookup.find(a[i], a_bytes);
            mirror_b[i] = lookup.find(b[i], b_bytes);
            mirror_c[i] = lookup.find(c[i], c_bytes);
            if (mirror_a[i] == nullptr || mirror_b[i] == nullptr || mirror_c[i] == nullptr) {
                return false;
            }
        }
    }

    // Reads first, then writes: a storage both read and written ends up device-owned, uploaded
    // once if the host held it.
    std::unordered_set<gpu::Mirror *> done;
    for (std::size_t i = 0; i < total; ++i) {
        for (gpu::Mirror *m : {mirror_a[i], mirror_b[i]}) {
            if (done.insert(m).second) {
                (void)m->for_device_read();
            }
        }
    }
    done.clear();
    for (std::size_t i = 0; i < total; ++i) {
        if (done.insert(mirror_c[i]).second) {
            (void)mirror_c[i]->for_device_write(false);
        }
    }
    for (std::size_t i = 0; i < total; ++i) {
        dev_a[i] = static_cast<T const *>(mirror_a[i]->translate(a[i]));
        dev_b[i] = static_cast<T const *>(mirror_b[i]->translate(b[i]));
        dev_c[i] = static_cast<T *>(mirror_c[i]->translate(c[i]));
    }

    std::vector<int> m(groups), n(groups), k(groups), lda(groups), ldb(groups), ldc(groups), size(groups);
    for (std::size_t g = 0; g < groups; ++g) {
        m[g]    = static_cast<int>(p.m[g]);
        n[g]    = static_cast<int>(p.n[g]);
        k[g]    = static_cast<int>(p.k[g]);
        lda[g]  = static_cast<int>(p.lda[g]);
        ldb[g]  = static_cast<int>(p.ldb[g]);
        ldc[g]  = static_cast<int>(p.ldc[g]);
        size[g] = static_cast<int>(p.size[g]);
    }
    gpu::blas::gemm_batch_grouped<T>(static_cast<int>(groups), p.transa.data(), p.transb.data(), m.data(), n.data(), k.data(),
                                     p.alpha.data(), dev_a.data(), lda.data(), dev_b.data(), ldb.data(), p.beta.data(), dev_c.data(),
                                     ldc.data(), size.data());
    return true;
}

template <typename T>
bool resident_gemm_batch(char transa, char transb, int m, int n, int k, T alpha, T const *const *a, int lda, T const *const *b, int ldb,
                         T beta, T *const *c, int ldc, int count) {
    GroupedGemmPlan<T> p;
    p.transa = {transa};
    p.transb = {transb};
    p.m      = {static_cast<blas::int_t>(m)};
    p.n      = {static_cast<blas::int_t>(n)};
    p.k      = {static_cast<blas::int_t>(k)};
    p.lda    = {static_cast<blas::int_t>(lda)};
    p.ldb    = {static_cast<blas::int_t>(ldb)};
    p.ldc    = {static_cast<blas::int_t>(ldc)};
    p.size   = {static_cast<blas::int_t>(count)};
    p.alpha  = {alpha};
    p.beta   = {beta};
    p.first  = {0};
    p.total  = count;
    return resident_gemm_batch_grouped<T>(p, a, b, c);
}

template EINSUMS_EXPORT bool resident_gemm_batch<float>(char, char, int, int, int, float, float const *const *, int, float const *const *,
                                                        int, float, float *const *, int, int);
template EINSUMS_EXPORT bool resident_gemm_batch<double>(char, char, int, int, int, double, double const *const *, int,
                                                         double const *const *, int, double, double *const *, int, int);

template EINSUMS_EXPORT bool resident_gemm_batch_grouped<float>(GroupedGemmPlan<float> const &, float const *const *,
                                                                float const *const *, float *const *);
template EINSUMS_EXPORT bool resident_gemm_batch_grouped<double>(GroupedGemmPlan<double> const &, double const *const *,
                                                                 double const *const *, double *const *);

EINSUMS_NAMESPACE_END(compute_graph::detail)
