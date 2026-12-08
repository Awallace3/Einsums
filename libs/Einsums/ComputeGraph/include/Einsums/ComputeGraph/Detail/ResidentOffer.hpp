//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <functional>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/**
 * @brief The resident model's offer of the device to a node's own executor.
 *
 * Some nodes know their operands only inside their executor: a grouped GEMM's members, and the
 * element offsets of its blocked form, live in the executor's closure and nowhere on the node.
 * For those the runner does not decide placement itself. It installs an offer on the thread and
 * calls the executor, which must answer exactly once, before touching any operand:
 *
 * - @ref accept : it queued the work on the device (operands translated through their mirrors);
 * - @ref decline : it will compute on the host, so the runner's host preparation runs first,
 *   making every operand's host copy current and marking written ones host-owned.
 *
 * The runner offers only to node kinds whose executor answers; an executor that never answers
 * would read stale host data, which the runner reports.
 *
 * @versionadded{2.0.0}
 */
class ResidentOffer {
  public:
    explicit ResidentOffer(std::function<void()> prepare_host) : _prepare_host(std::move(prepare_host)) {}

    void accept() noexcept {
        _answered = true;
        _taken    = true;
    }

    void decline() {
        if (!_answered) {
            _answered = true;
            _prepare_host();
        }
    }

    [[nodiscard]] bool taken() const noexcept { return _taken; }
    [[nodiscard]] bool answered() const noexcept { return _answered; }

  private:
    std::function<void()> _prepare_host;
    bool                  _answered{false};
    bool                  _taken{false};
};

/// The offer standing on this thread, or null when the node in progress was not offered one.
EINSUMS_EXPORT ResidentOffer *current_resident_offer() noexcept;

/// Installs @p offer for the executor called inside the scope.
class EINSUMS_EXPORT ResidentOfferScope {
  public:
    explicit ResidentOfferScope(ResidentOffer &offer) noexcept;
    ~ResidentOfferScope();
    ResidentOfferScope(ResidentOfferScope const &)            = delete;
    ResidentOfferScope &operator=(ResidentOfferScope const &) = delete;

  private:
    ResidentOffer *_previous;
};

EINSUMS_NAMESPACE_END(compute_graph::detail)
