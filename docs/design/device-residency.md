# Device residency for ComputeGraph (design draft, 2026-12-08)

Goal: let a CUDA build run DLPNO-CCSD(T) (examples/dlpno) with the working set
on the GPU across graph replays, across graphs, and across the Python loop that
drives them, so that the per-iteration cost is kernel time and a few scalars
crossing the bus. The bar is psi4's hand-written GPU DLPNO (branch
dlpno-gpu-phase2), which keeps every phase resident.

## What exists and why it is not enough

* `DeviceShadowMap` (per `Graph`, keyed by `TensorId`) holds device buffers and
  `DeviceCoherence` tracks HostOnly/Both/DeviceOnly per tensor. Both are reset
  in `NodeRunner::prepare_device_work` at the start of EVERY replay, so a loop
  that replays a graph N times uploads its inputs N times.
* Shadows are per graph. DLPNO's LCCSD iteration is four graphs (iteration,
  step, antisymmetrize, energy) over the same amplitude and integral tensors,
  plus host DIIS between them; a per-graph mirror cannot carry a tensor from
  one to the next.
* Shadows are per `TensorId`, i.e. per registered tensor object. DLPNO writes
  through views of bucket stores (`T[b][:, :, k]`, `reshape_view`); two views of
  one allocation get two shadows, so a device write through one is invisible
  through the other. `NodeRunner::prepare_choices` sidesteps this by refusing
  to place any node that touches a view, which is every hot DLPNO node.
* Five device paths: rank-2 GEMM/GEMV einsum, strided-batched einsum, Scale,
  Axpby. DLPNO's work is grouped/batched GEMM, gathers/scatters, permutes,
  element-wise binaries, outer sums, dots and LAPACK (inventory:
  examples/dlpno op census, 2026-12-08).
* Device nodes run synchronously: each uploads, computes and (via
  TransferInsertion) downloads around itself.

## Design

### 1. Residency is a property of host ALLOCATIONS, process-wide

A new `gpu_residency` component (ComputeGraph/Detail, CUDA builds only; a no-op
stub otherwise) owns one table for the process:

```
allocation  [host_base, host_base + bytes)  ->  { device_base, state, last_writer_event }
```

* Lookup is by address interval, so any `TensorImpl` - a tensor, a view, a
  `reshape_view`, a pool carve - resolves to `device_base + (ptr - host_base)`
  with its own strides. Two views of one allocation share one mirror, which is
  what makes view-heavy graphs placeable.
* Coherence is tracked per allocation (one state for the whole buffer). Finer
  tracking (per view range) is deliberately deferred: DLPNO stores are written
  either whole or by device nodes, and coarse state is always correct, at worst
  copying more than needed.
* Allocations enter the table when first used by a device node, using the
  extent the allocator recorded: `BufferAllocator`/`MemoryPool` record
  `(base, bytes)` on allocate and drop it on free (a sorted map under a shared
  mutex; only consulted when the table is non-empty). A buffer the allocator
  never saw (numpy-owned memory wrapped by `from_numpy`) registers its own
  extent and is never aliased by a view, so it is still exact.
* Freeing a host allocation frees its mirror (allocator hook), so a recycled
  address can never alias a stale mirror.
* Mirrors persist until the host allocation dies or an explicit
  `einsums.gpu.release(t)` / `release_all()`; a budget (option
  `einsums:gpu:residency-budget`, default: free memory minus 10%) evicts
  clean (Both) allocations LRU and downloads-then-evicts dirty ones.

### 2. Coherence at the host boundary

State per allocation: HostOnly, Both, DeviceOnly. Rules:

| Event | Action |
|---|---|
| device node reads | HostOnly -> upload, Both |
| device node writes | -> DeviceOnly (whole allocation) |
| CPU node / eager op reads | DeviceOnly -> sync + download, Both |
| CPU node / eager op writes | download if DeviceOnly, then -> HostOnly |
| Python buffer export (`np.asarray`, `ten.view`) | download if DeviceOnly; writable export -> HostOnly |
| `einsums.gpu.mark_host_written(t)` | -> HostOnly (escape hatch for writes the hooks cannot see) |

Hook points, all cheap when the table is empty (one relaxed atomic load):

* `NodeRunner` for every node (replaces the per-replay `DeviceCoherence`).
* The buffer-protocol data hooks of `RuntimeTensor` (`exported_data`) and
  `RuntimeTensorView` (`data`), the `APIARY_BUFFER_PROTOCOL_STD` routes numpy
  uses into tensor memory.
* The eager entry points (`detail::eager_*`, `dispatch::erased_string_einsum`,
  the eager LAPACK wrappers): read operands made host-current, written operands
  marked HostOnly. Still to verify: that every eager op reaches one of these
  (an audit item before the hooks are trusted).

A writable buffer export invalidates the device copy even if Python only
reads; that is conservative and correct, and the fix for a hot path that does
it is to export read-only (`ten.view(t, writable=False)`).

### 3. Execution: device nodes enqueue, they do not wait

* One CUDA stream per replay (the replay's `RunContext` owns it; bodies share
  the parent's). A device node enqueues its kernels and returns; its outputs
  are "complete" once enqueued, so dependent device nodes simply enqueue after
  it. The executors' dependency order is therefore the stream order.
* A host consumer of a device-written allocation calls
  `cudaStreamSynchronize` (or waits on the writer's event) before the
  download. The end of `Graph::execute` does NOT synchronize: the tensors stay
  DeviceOnly, and the next host touch pays for exactly what it reads.
* Scalars the host needs every iteration (residual norms, pair energies, DIIS
  overlaps) are produced into small device buffers and downloaded together in
  one copy at the end of the replay (`cg.scalar_out` / `dot_into` targets in
  pinned memory), so an LCCSD iteration is one sync, not one per dot.
* Placement: a node runs on the device when every operand is device-eligible
  (dense, contiguous-in-allocation, f32/f64/complex) and its kind has a device
  kernel; there is no per-node cost model at first. View-touching nodes ARE
  placeable now. A node without a kernel runs on the host with its operands
  made host-current - correct everywhere, and the transfer tally names the
  missing kernel.
* Opt-in: `graph.set_device(policy="resident")` (or the option
  `einsums:gpu:residency=on`) turns this on for a graph; with it off nothing
  changes, so CPU behaviour and every existing test are untouched.

### 4. Kernels, in the order DLPNO's time says

Backed by cuBLAS/cuSOLVER where a library call exists; small custom kernels
otherwise. Candidate first wave (to be re-ordered by the H200 baseline):

1. `grouped_batched_gemm`, `batched_gemm(_blocked)`, `gemm` (OpKind::Gemm) ->
   `cublasDgemmGroupedBatched` / strided-batched / gemm. Pointer arrays built
   once per replay plan and cached on the node (the descriptors are fixed after
   capture), uploaded once.
2. Element-wise family: `axpby`, `scale`, `direct_product`, `direct_division`,
   `shift`, `outer_sum`, `grouped_axpby`, `grouped_direct_*`: one templated
   strided element-wise kernel with a grouped launcher (one launch per group,
   descriptor array on device).
3. Data movement: `gather`, `scatter`, `scatter_add`, `reshape`, `permute`,
   `grouped_permute`, `grouped_gather_rotate`: one strided-copy kernel family;
   permutes up to rank 6 via a tiled transpose kernel.
4. Reductions: `dot`, `grouped_dot` -> one segmented-reduction kernel writing
   all results to one device array (pairs with the batched scalar download).
5. General two-operand `einsum` not covered by (strided-)batched GEMM:
   permute-to-GEMM on device (TTGT) using 3 and the GEMM path.
6. LAPACK: `syev`/batched eigh -> `cusolverDnXsyevBatched`; `gesv`,
   `getrf`/`getrs` -> cuSOLVER (batched where the graph holds many).
7. `grouped_sandwich` (S^T X S): two grouped GEMMs on device.

DIIS: `DiisAccelerator` gets a device path (vectors stay where the tensors are;
the overlap row is a `grouped_dot`, the small Pulay solve stays on the host).

### 5. DLPNO port changes (examples/dlpno)

* Run the hot graphs with residency on; keep setup/sparsity on the host.
* Replace host round trips in the iteration loops: residual norms and energies
  via device reductions + one scalar download; DIIS device path; the (T) skip
  logic stays on the host but reads only the scalar arrays.
* Feed cuEST integrals in device-resident: a DLPack import
  (`einsums.from_dlpack`) for the psi4 `cuESTRawDF` output, so `(Q|iu)` is
  never copied to the host (psi4 side: return a DLPack capsule from
  `cuESTRawDF.compute_device`).

## Implementation status (2026-12-08)

Done, opt-in via `einsums:gpu:residency` (tests: ComputeGraph `GpuResidency`, mock backend):

* `gpu::Mirror` on `StorageBase` (not an allocator table: the storage block is
  what every view shares, and it already drops its state on relocation), plus a
  process-wide address index for pointer-only callers (`host_read`/`host_write`,
  `mirror_containing`).
* Hooks: buffer export (`exported_data` on tensors and views) and every host
  node through `NodeRunner`. Eager ops are NOT hooked yet.
* One blocking compute stream; per-thread cuBLAS/cuSOLVER handles bound to it.
* Device kernels: rank-2 GEMM, GEMV (strided vectors), strided-batched einsum,
  scale (any BLAS-vector view), axpby (packed operands), uniform
  `batched_gemm`, and `grouped_batched_gemm` (plain and blocked) via
  `cublas<t>gemmGroupedBatched`.
* Nodes whose operands live only in their executor (the batched GEMM family)
  get a `detail::ResidentOffer`: the executor translates its own member
  pointers through the mirrors and accepts, or declines and the runner makes
  the operands host-current first.

## Correctness gates

* Every new kernel: unit test against `reference_einsum`/`reference_permute`
  (CPU build runs the host path of the same test, CUDA build the device path,
  `last_dispatch_route`-style assertion that the device route fired).
* Residency: tests for view aliasing (write through one view, read through
  another), buffer export invalidation, eager-op coherence, free/realloc of a
  resident allocation, eviction under a tiny budget.
* DLPNO: CUDA run reproduces the CPU energies to 1e-9 Eh on the fixtures,
  cachy (RTX 3090, sm_86) under compute-sanitizer memcheck on water dimer.

## Open questions

1. Coarse (per-allocation) coherence downloads a whole bucket store when one
   view is read on the host. Fine for DLPNO's patterns as far as the census
   shows; revisit if a transfer tally says otherwise.
2. MemoryPool carves inside one arena: register carves, not the arena, so a
   carve's free drops its mirror.
3. Multi-stream overlap (psi4 uses up to 8 streams for many tiny GEMMs) is a
   later optimization; grouped kernels should make it unnecessary for most
   phases.
