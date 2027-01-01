// hip-aql.h - the AQL dispatch path for captured HIP graphs on RDNA4 (GGML_HIP_AQL=1).
//
// A captured graph is walked once into a tape: each kernel node's code object, launch geometry and
// kernel argument block, kept in host memory. Replaying the tape writes the packets straight into
// an HSA queue this backend owns instead of calling hipGraphLaunch. The kernels in the tape that
// carry the chain prologue (hip-aql-chain.cuh) run without the packet processor's barrier bit and
// without its acquire, so a kernel boundary costs the launch floor (~1.4 us on gfx1201, measured by
// bench/aql-bench) instead of the 2.65 us a HIP graph node costs.
//
// The AQL queue is ordered against the HIP stream by two gate kernels: one on the stream before the
// replay (it signals the queue's first packet that the stream's earlier work is done), one after it
// (it spins until the queue's last packet has written the completion word).
//
// Ported in part from Radiance (Apache-2.0, see NOTICE): the code-object reader in hip-aql-code.h
// and the chain record layout in hip-aql-chain.cuh.
#pragma once

#if defined(GGML_USE_HIP)

namespace ggml_hip_aql {

// Whether GGML_HIP_AQL is set (and the queue came up on this device).
bool enabled();

// Walk a captured graph into a tape for `device`; null when the graph has a node this path cannot
// dispatch (the caller then replays the HIP graph).
void* tape_build(void* graph, int device);

// Play the tape on the queue of `device`, ordered against `stream`. False when the tape is null or
// the queue is not up, so the caller launches the HIP graph instead.
bool tape_play(void* tape, void* stream, int device);

void tape_free(void* tape);

// One line on what the AQL path did so far (tapes, replays, kernels, chained kernels, fallbacks).
void log_stats();

}  // namespace ggml_hip_aql

#endif  // GGML_USE_HIP
