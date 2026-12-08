//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/GPU/Error.hpp>
#include <Einsums/GPU/Stream.hpp>

EINSUMS_NAMESPACE_BEGIN(gpu)

// ===========================================================================
// Thread-local stream management
// ===========================================================================

#if defined(EINSUMS_HAVE_CUDA)

namespace {

// One compute stream for the process: every cuBLAS/cuSOLVER call and every device kernel
// Einsums issues is ordered on it, so the order the executor reaches device nodes in is the order
// the device runs them, with no event bookkeeping. It is a BLOCKING stream (cudaStreamCreate, not
// cudaStreamNonBlocking) on purpose: the synchronous cudaMemcpy the transfer helpers use runs on
// the legacy default stream, and a blocking stream orders against it, so an upload is complete
// before a kernel queued after it reads, and a download waits for the kernels queued before it.
//
// Leaked deliberately: destroying a stream from a static destructor races the CUDA runtime's own
// teardown at process exit.
cudaStream_t compute_stream() {
    static cudaStream_t const stream = [] {
        cudaStream_t s{};
        gpu_catch(cudaStreamCreate(&s));
        return s;
    }();
    return stream;
}

// cuBLAS and cuSOLVER handles are not safe to share between threads that call at the same time,
// and the executors run device nodes from several threads. Each thread gets its own pair, every
// one bound to the compute stream, so the work still lands in one queue. Created on first use;
// destroyed when the thread exits, ignoring errors (a thread that outlives the runtime's teardown
// cannot destroy cleanly, and nothing can be done about it then).
struct ThreadHandles {
    cublasHandle_t     blas{nullptr};
    cusolverDnHandle_t solver{nullptr};

    ThreadHandles()                                 = default;
    ThreadHandles(ThreadHandles const &)            = delete;
    ThreadHandles &operator=(ThreadHandles const &) = delete;
    ~ThreadHandles() {
        if (blas != nullptr) {
            (void)cublasDestroy(blas);
        }
        if (solver != nullptr) {
            (void)cusolverDnDestroy(solver);
        }
    }
};

ThreadHandles &thread_handles() {
    thread_local ThreadHandles handles;
    return handles;
}

} // namespace

stream_t get_stream() {
    return compute_stream();
}
stream_t get_stream(int) {
    return compute_stream();
}
blas_handle_t get_blas_handle() {
    ThreadHandles &h = thread_handles();
    if (h.blas == nullptr) {
        gpu_blas_catch(cublasCreate(&h.blas));
        gpu_blas_catch(cublasSetStream(h.blas, compute_stream()));
    }
    return h.blas;
}
solver_handle_t get_solver_handle() {
    ThreadHandles &h = thread_handles();
    if (h.solver == nullptr) {
        gpu_solver_catch(cusolverDnCreate(&h.solver));
        gpu_solver_catch(cusolverDnSetStream(h.solver, compute_stream()));
    }
    return h.solver;
}

void stream_wait(stream_t stream) {
    gpu_catch(cudaStreamSynchronize(stream));
}
void stream_wait(bool) {
    gpu_catch(cudaStreamSynchronize(compute_stream()));
}
void all_stream_wait() {
    gpu_catch(cudaDeviceSynchronize());
}

#else // Mock and MPS backends use int type aliases

stream_t get_stream() {
    return 0;
}
stream_t get_stream(int) {
    return 0;
}
blas_handle_t get_blas_handle() {
    return 0;
}
solver_handle_t get_solver_handle() {
    return 0;
}

void stream_wait(stream_t) {
}
void stream_wait(bool) {
}
void all_stream_wait() {
}

#endif

// ===========================================================================
// Stream creation/destruction
// MPS: creates real MTLCommandQueues internally, returns int handles.
// Mock: returns sequential ints.
// ===========================================================================

stream_t create_stream() {
#if defined(EINSUMS_HAVE_CUDA)
    cudaStream_t s;
    gpu_catch(cudaStreamCreate(&s));
    return s;
#else
    // MPS and mock: return sequential int handles.
    // MPS command queues are managed internally by MPSBackend.mm.
    static int stream_counter = 0;
    return ++stream_counter;
#endif
}

void destroy_stream(stream_t stream) {
#if defined(EINSUMS_HAVE_CUDA)
    gpu_catch(cudaStreamDestroy(stream));
#else
    (void)stream;
#endif
}

// ===========================================================================
// Events
// ===========================================================================

event_t create_event() {
#if defined(EINSUMS_HAVE_CUDA)
    cudaEvent_t e;
    gpu_catch(cudaEventCreate(&e));
    return e;
#else
    static int event_counter = 0;
    return ++event_counter;
#endif
}

void destroy_event(event_t event) {
#if defined(EINSUMS_HAVE_CUDA)
    gpu_catch(cudaEventDestroy(event));
#else
    (void)event;
#endif
}

void record_event(event_t event, stream_t stream) {
#if defined(EINSUMS_HAVE_CUDA)
    gpu_catch(cudaEventRecord(event, stream));
#else
    (void)event;
    (void)stream;
#endif
}

void stream_wait_event(stream_t stream, event_t event) {
#if defined(EINSUMS_HAVE_CUDA)
    gpu_catch(cudaStreamWaitEvent(stream, event, 0));
#else
    (void)stream;
    (void)event;
#endif
}

bool event_completed(event_t event) {
#if defined(EINSUMS_HAVE_CUDA)
    cudaError_t err = cudaEventQuery(event);
    return err == cudaSuccess;
#else
    (void)event;
    return true; // MPS and mock: synchronous execution, always complete.
#endif
}

EINSUMS_NAMESPACE_END(gpu)
