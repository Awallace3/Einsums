//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/GPU/Residency.hpp>
#include <Einsums/GPU/Runtime.hpp>

#include <cstdint>
#include <iterator>
#include <map>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(gpu)

namespace detail {
std::atomic<std::size_t> live_mirrors{0};
} // namespace detail

namespace {

struct Counters {
    std::atomic<std::uint64_t> uploads{0};
    std::atomic<std::uint64_t> downloads{0};
    std::atomic<std::uint64_t> bytes_uploaded{0};
    std::atomic<std::uint64_t> bytes_downloaded{0};
    std::atomic<std::uint64_t> mirror_bytes{0};
};

Counters &counters() {
    static Counters c;
    return c;
}

// Every live mirror by host start address. Mirrors never overlap: each covers one host
// allocation, and allocations are disjoint while they are alive.
struct Index {
    std::shared_mutex                   mutex;
    std::map<std::uintptr_t, Mirror *> by_start;
};

Index &index() {
    // Leaked: mirrors held by static tensors unlist themselves during static destruction.
    static auto *idx = new Index;
    return *idx;
}

std::uintptr_t address(void const *p) {
    return reinterpret_cast<std::uintptr_t>(p);
}

// The mirrors whose allocation overlaps [ptr, ptr + bytes). A zero-byte range still names the
// allocation containing ptr, so an empty view of a resident tensor is handled like any other.
std::vector<Mirror *> overlapping(void const *ptr, std::size_t bytes) {
    std::vector<Mirror *> out;
    std::uintptr_t const  lo = address(ptr);
    std::uintptr_t const  hi = lo + (bytes == 0 ? 1 : bytes);

    Index                    &idx = index();
    std::shared_lock const    lock(idx.mutex);
    auto                      it = idx.by_start.upper_bound(lo);
    if (it != idx.by_start.begin()) {
        --it; // the last mirror starting at or before lo may extend past it
    }
    for (; it != idx.by_start.end() && it->first < hi; ++it) {
        Mirror *m = it->second;
        if (it->first + m->bytes() > lo) {
            out.push_back(m);
        }
    }
    return out;
}

} // namespace

Mirror::Mirror(void *host_base, std::size_t bytes) : _host(host_base), _bytes(bytes) {
    if (bytes != 0) {
        auto result = device_malloc(bytes);
        if (!result) {
            throw std::runtime_error("gpu::Mirror: cannot allocate " + std::to_string(bytes) +
                                     " device bytes for a resident tensor: " + result.error().message);
        }
        _device = result.value();
    }
    {
        Index                 &idx = index();
        std::unique_lock const lock(idx.mutex);
        idx.by_start.emplace(address(_host), this);
    }
    detail::live_mirrors.fetch_add(1, std::memory_order_relaxed);
    counters().mirror_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

Mirror::~Mirror() {
    {
        Index                 &idx = index();
        std::unique_lock const lock(idx.mutex);
        auto                   it = idx.by_start.find(address(_host));
        if (it != idx.by_start.end() && it->second == this) {
            idx.by_start.erase(it);
        }
    }
    detail::live_mirrors.fetch_sub(1, std::memory_order_relaxed);
    counters().mirror_bytes.fetch_sub(_bytes, std::memory_order_relaxed);
    if (_device != nullptr) {
        device_free(_device);
    }
}

Validity Mirror::validity() const {
    std::scoped_lock const lock(_mutex);
    return _validity;
}

bool Mirror::contains(void const *host_ptr) const noexcept {
    std::uintptr_t const p = address(host_ptr);
    return p >= address(_host) && p <= address(_host) + _bytes;
}

void *Mirror::translate(void const *host_ptr) const {
    if (!contains(host_ptr)) {
        throw std::out_of_range("gpu::Mirror::translate: pointer outside the resident allocation");
    }
    return static_cast<char *>(_device) + (address(host_ptr) - address(_host));
}

void Mirror::upload_locked() {
    if (_bytes != 0) {
        memcpy_host_to_device(_device, _host, _bytes);
        counters().uploads.fetch_add(1, std::memory_order_relaxed);
        counters().bytes_uploaded.fetch_add(_bytes, std::memory_order_relaxed);
    }
}

void Mirror::download_locked() {
    if (_bytes != 0) {
        memcpy_device_to_host(_host, _device, _bytes);
        counters().downloads.fetch_add(1, std::memory_order_relaxed);
        counters().bytes_downloaded.fetch_add(_bytes, std::memory_order_relaxed);
    }
}

void *Mirror::for_device_read() {
    std::scoped_lock const lock(_mutex);
    if (_validity == Validity::Host) {
        upload_locked();
        _validity = Validity::Both;
    }
    return _device;
}

void *Mirror::for_device_write(bool covers_all) {
    std::scoped_lock const lock(_mutex);
    if (_validity == Validity::Host && !covers_all) {
        upload_locked();
    }
    _validity = Validity::Device;
    return _device;
}

void Mirror::for_host_read() {
    std::scoped_lock const lock(_mutex);
    if (_validity == Validity::Device) {
        download_locked();
        _validity = Validity::Both;
    }
}

void Mirror::for_host_write() {
    std::scoped_lock const lock(_mutex);
    if (_validity == Validity::Device) {
        download_locked();
    }
    _validity = Validity::Host;
}

void Mirror::invalidate_device() {
    std::scoped_lock const lock(_mutex);
    _validity = Validity::Host;
}

namespace {
std::mutex &slot_mutex() {
    static std::mutex m;
    return m;
}
} // namespace

std::shared_ptr<Mirror> ensure_mirror(std::shared_ptr<Mirror> &slot, void *host_base, std::size_t bytes) {
    std::scoped_lock const lock(slot_mutex());
    if (slot == nullptr || slot->host_base() != host_base || slot->bytes() != bytes) {
        slot.reset(); // unlist the stale range before listing the new one
        slot = std::make_shared<Mirror>(host_base, bytes);
    }
    return slot;
}

std::shared_ptr<Mirror> find_mirror(std::shared_ptr<Mirror> const &slot) {
    std::scoped_lock const lock(slot_mutex());
    return slot;
}

Mirror *mirror_containing(void const *ptr, std::size_t bytes) {
    std::uintptr_t const lo  = address(ptr);
    Index               &idx = index();
    std::shared_lock const lock(idx.mutex);
    auto                   it = idx.by_start.upper_bound(lo);
    if (it == idx.by_start.begin()) {
        return nullptr;
    }
    --it; // the last mirror starting at or before ptr is the only one that can hold it
    Mirror *m = it->second;
    return lo + bytes <= it->first + m->bytes() ? m : nullptr;
}

ResidencyCounters residency_counters() {
    Counters const &c = counters();
    return {.uploads          = c.uploads.load(std::memory_order_relaxed),
            .downloads        = c.downloads.load(std::memory_order_relaxed),
            .bytes_uploaded   = c.bytes_uploaded.load(std::memory_order_relaxed),
            .bytes_downloaded = c.bytes_downloaded.load(std::memory_order_relaxed),
            .mirrors          = detail::live_mirrors.load(std::memory_order_relaxed),
            .mirror_bytes     = c.mirror_bytes.load(std::memory_order_relaxed)};
}

void reset_residency_counters() {
    Counters &c = counters();
    c.uploads.store(0, std::memory_order_relaxed);
    c.downloads.store(0, std::memory_order_relaxed);
    c.bytes_uploaded.store(0, std::memory_order_relaxed);
    c.bytes_downloaded.store(0, std::memory_order_relaxed);
}

namespace detail {

void host_read_slow(void const *ptr, std::size_t bytes) {
    for (Mirror *m : overlapping(ptr, bytes)) {
        m->for_host_read();
    }
}

void host_write_slow(void const *ptr, std::size_t bytes) {
    for (Mirror *m : overlapping(ptr, bytes)) {
        m->for_host_write();
    }
}

} // namespace detail

EINSUMS_NAMESPACE_END(gpu)
