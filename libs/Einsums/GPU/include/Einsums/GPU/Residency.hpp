//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

EINSUMS_NAMESPACE_BEGIN(gpu)

/**
 * @brief Where the current value of a resident host allocation lives.
 *
 * @versionadded{2.0.0}
 */
enum class Validity : std::uint8_t {
    Host,   ///< Only the host copy is current; the device copy is stale or never written.
    Both,   ///< The two copies agree.
    Device, ///< A device kernel wrote it; the host copy is stale.
};

/**
 * @brief The device copy of one host allocation, kept across graph replays and across graphs.
 *
 * One mirror covers a whole host allocation - a tensor's storage block, which every view of the
 * tensor shares - so a device write through one view is seen through every other view of the
 * same storage. Validity is tracked for the whole allocation: a device write anywhere makes the
 * whole host copy stale, and a host write anywhere makes the whole device copy stale. That is
 * coarser than necessary and always correct.
 *
 * The owner (the storage block) holds the mirror and destroys it with the host buffer, or when
 * the buffer relocates, so a recycled host address never meets a stale mirror. While it exists
 * the mirror is listed in a process-wide index by host address range, which is how code that only
 * sees a raw pointer (an eager kernel's operands) finds it: see @ref host_read and @ref host_write.
 *
 * Transfers run on the compute stream (@ref get_stream); a download waits for the kernels queued
 * before it. All member functions are thread safe.
 *
 * @versionadded{2.0.0}
 */
class EINSUMS_EXPORT Mirror {
  public:
    /**
     * @brief Allocate the device copy of @p bytes at @p host_base and list it in the index.
     *
     * The device copy starts stale (@ref Validity::Host): nothing is copied until a device
     * operation asks for it. Throws std::runtime_error when the device has no room.
     */
    Mirror(void *host_base, std::size_t bytes);
    ~Mirror();

    Mirror(Mirror const &)            = delete;
    Mirror &operator=(Mirror const &) = delete;
    Mirror(Mirror &&)                 = delete;
    Mirror &operator=(Mirror &&)      = delete;

    [[nodiscard]] void       *host_base() const noexcept { return _host; }
    [[nodiscard]] void       *device_base() const noexcept { return _device; }
    [[nodiscard]] std::size_t bytes() const noexcept { return _bytes; }
    [[nodiscard]] Validity    validity() const;

    /// @brief Whether @p host_ptr lies inside the host allocation (one past the end included).
    [[nodiscard]] bool contains(void const *host_ptr) const noexcept;

    /// @brief The device address that mirrors @p host_ptr, which must lie inside the allocation.
    [[nodiscard]] void *translate(void const *host_ptr) const;

    /**
     * @brief Make the device copy current for a kernel that reads it; returns the device base.
     *
     * Uploads the whole allocation when the device copy is stale.
     */
    void *for_device_read();

    /**
     * @brief Ready the device copy for a kernel that writes it; returns the device base.
     *
     * Afterwards the host copy is stale. @p covers_all says the kernel overwrites every byte of
     * the allocation without reading it, which is the one case the stale device copy need not be
     * brought up to date first; any partial write (a view) must pass false.
     */
    void *for_device_write(bool covers_all = false);

    /// @brief Make the host copy current for reading: downloads when only the device copy is.
    void for_host_read();

    /// @brief Make the host copy current, then mark the device copy stale: the host will write.
    void for_host_write();

    /// @brief Forget the device copy's contents (it is stale now) without copying anything.
    void invalidate_device();

  private:
    void upload_locked();
    void download_locked();

    void              *_host{nullptr};
    void              *_device{nullptr};
    std::size_t        _bytes{0};
    Validity           _validity{Validity::Host};
    mutable std::mutex _mutex;
};

/**
 * @brief The mirror in @p slot, creating it for @p bytes at @p host_base when there is none.
 *
 * @p slot is a storage block's mirror slot (detail::StorageBase::mirror). Creation and lookup
 * are serialized process-wide, so two threads reaching the same storage at once get one mirror.
 * A slot whose mirror covers a different range (the storage relocated without dropping it) is
 * replaced.
 */
EINSUMS_EXPORT std::shared_ptr<Mirror> ensure_mirror(std::shared_ptr<Mirror> &slot, void *host_base, std::size_t bytes);

/// @brief The mirror in @p slot, or null; serialized against @ref ensure_mirror.
EINSUMS_EXPORT std::shared_ptr<Mirror> find_mirror(std::shared_ptr<Mirror> const &slot);

/**
 * @brief The live mirror whose allocation holds all of [@p ptr, @p ptr + @p bytes), or null.
 *
 * For code that has only an operand's host address (an executor's extracted pointers). The
 * mirror stays alive as long as the storage that owns it, so the caller must hold the operand's
 * tensor for as long as it uses the result.
 */
EINSUMS_EXPORT Mirror *mirror_containing(void const *ptr, std::size_t bytes);

/// @brief Bytes moved by every mirror since start-up (or the last @ref reset_residency_counters).
struct ResidencyCounters {
    std::uint64_t uploads{0};          ///< Host-to-device copies.
    std::uint64_t downloads{0};        ///< Device-to-host copies.
    std::uint64_t bytes_uploaded{0};   ///< Bytes copied host to device.
    std::uint64_t bytes_downloaded{0}; ///< Bytes copied device to host.
    std::uint64_t mirrors{0};          ///< Mirrors alive now.
    std::uint64_t mirror_bytes{0};     ///< Device bytes they hold.
};

EINSUMS_EXPORT ResidencyCounters residency_counters();
EINSUMS_EXPORT void              reset_residency_counters();

namespace detail {
EINSUMS_EXPORT extern std::atomic<std::size_t> live_mirrors;
EINSUMS_EXPORT void                            host_read_slow(void const *ptr, std::size_t bytes);
EINSUMS_EXPORT void                            host_write_slow(void const *ptr, std::size_t bytes);
} // namespace detail

/**
 * @brief Make the host copy of every resident allocation that overlaps [@p ptr, @p ptr + @p bytes)
 * current, for code about to read it on the host.
 *
 * Costs one relaxed atomic load when nothing is resident, so it is cheap enough for every eager
 * kernel and every host-side graph node.
 */
inline void host_read(void const *ptr, std::size_t bytes) {
    if (detail::live_mirrors.load(std::memory_order_relaxed) != 0) {
        detail::host_read_slow(ptr, bytes);
    }
}

/**
 * @brief As @ref host_read, and then mark the device copies stale: the host is about to write.
 */
inline void host_write(void const *ptr, std::size_t bytes) {
    if (detail::live_mirrors.load(std::memory_order_relaxed) != 0) {
        detail::host_write_slow(ptr, bytes);
    }
}

/// @brief Make the host copy of the storage whose mirror slot is @p slot current for reading.
inline void slot_host_read(std::shared_ptr<Mirror> const &slot) {
    if (detail::live_mirrors.load(std::memory_order_relaxed) != 0) {
        if (auto const m = find_mirror(slot)) {
            m->for_host_read();
        }
    }
}

/// @brief As @ref slot_host_read, then mark the device copy stale: the host is about to write.
inline void slot_host_write(std::shared_ptr<Mirror> const &slot) {
    if (detail::live_mirrors.load(std::memory_order_relaxed) != 0) {
        if (auto const m = find_mirror(slot)) {
            m->for_host_write();
        }
    }
}

EINSUMS_NAMESPACE_END(gpu)
