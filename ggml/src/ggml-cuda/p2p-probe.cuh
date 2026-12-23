#pragma once

#include <string>

// [p2p-probe] GGML_CUDA_P2P_PROBE=1 (with GGML_CUDA_P2P): before a pair's peer access is used, 64 KiB go over the
// link both ways by peer DMA and by kernels reading and writing the peer through UVA. A pair whose words come back
// different is disabled both ways and its copies go through the host. A link that corrupts silently otherwise
// shows up as wrong logits, not as an error.
bool ggml_cuda_p2p_probe_pair(int a, int b, std::string & reason);
