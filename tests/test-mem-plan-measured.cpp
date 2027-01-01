// [mem-plan] The warm-up's measurements outlive a start: written to the file the next plan of the same shape reads,
// and a line a warm-up could not measure keeps the last good figure instead of erasing it. The arena peak and the
// snapshot planes are high-water marks across runs: a smaller new figure keeps the stored larger one. A file measured
// for another shape is not used.
//
// No model, no server.

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "test-mem-plan-measured";
    fs::remove_all(dir);
    fs::create_directories(dir);

    common_params params;
    params.mem_plan_measured = (dir / "measured.txt").string();
    CHECK(common_mem_plan_measured_path(params) == params.mem_plan_measured, "the given path is the file");

    // without --mem-plan-measured the file is the one under --slot-save-path, and without that there is none
    {
        common_params p;
        CHECK(common_mem_plan_measured_path(p).empty(), "no path without --slot-save-path");
        p.slot_save_path = dir.string() + "/";
        CHECK(common_mem_plan_measured_path(p) == dir.string() + "//mem-plan-measured.txt", "the path under --slot-save-path: %s",
              common_mem_plan_measured_path(p).c_str());
    }

    common_mem_plan_measured m;
    CHECK(!common_mem_plan_measured_read(params, m), "nothing to read before the first warm-up");

    m.kept_graph_host = 4 << 20;
    m.dev_warm        = (700 << 20) + (11 << 20);
    m.dev_pools       = 700 << 20;
    m.dev_graph       = 18 << 20;
    m.dev_graph_dft   = 1 << 20;
    m.dev_graphs      = 12;
    m.dev_graphs_tgt  = 8;
    m.dev_graphs_dft  = 8;
    m.dev_graphs_captured = 63;
    m.arena_peak      = 3392ll << 20;
    m.dev_snap        = 120ll << 20;
    common_mem_plan_measured_write(params, m);
    CHECK(fs::exists(params.mem_plan_measured), "the file is written");

    common_mem_plan_measured r;
    CHECK(common_mem_plan_measured_read(params, r), "read back");
    CHECK(r.kept_graph_host == m.kept_graph_host && r.dev_warm == m.dev_warm && r.dev_pools == m.dev_pools &&
          r.dev_graph == m.dev_graph && r.dev_graph_dft == m.dev_graph_dft && r.dev_graphs == m.dev_graphs &&
          r.dev_graphs_tgt == m.dev_graphs_tgt && r.dev_graphs_dft == m.dev_graphs_dft &&
          r.dev_graphs_captured == m.dev_graphs_captured && r.arena_peak == m.arena_peak &&
          r.dev_snap == m.dev_snap,
          "read %lld %lld %lld %lld %lld %d %d %d %d %lld %lld", (long long) r.kept_graph_host, (long long) r.dev_warm,
          (long long) r.dev_pools, (long long) r.dev_graph, (long long) r.dev_graph_dft, r.dev_graphs,
          r.dev_graphs_tgt, r.dev_graphs_dft, r.dev_graphs_captured, (long long) r.arena_peak, (long long) r.dev_snap);

    // a warm-up that kept no new graph, or ran without a device, measures nothing for those lines: the file keeps them
    common_mem_plan_measured n;
    n.kept_graph_host = -1;
    n.dev_pools       = -1;
    n.dev_graph       = -1;
    n.dev_warm        = 300 << 20;
    n.dev_graphs      = 40;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r), "read back after a partial measurement");
    CHECK(r.kept_graph_host == m.kept_graph_host, "the kept graph figure was kept: %lld", (long long) r.kept_graph_host);
    CHECK(r.dev_pools == m.dev_pools, "the pools figure was kept: %lld", (long long) r.dev_pools);
    CHECK(r.dev_graph == m.dev_graph, "the graph figure was kept: %lld", (long long) r.dev_graph);
    CHECK(r.dev_graph_dft == m.dev_graph_dft, "the draft graph figure was kept: %lld", (long long) r.dev_graph_dft);
    CHECK(r.dev_graphs_tgt == m.dev_graphs_tgt && r.dev_graphs_dft == m.dev_graphs_dft,
          "the graph counts were kept: %d %d", r.dev_graphs_tgt, r.dev_graphs_dft);
    CHECK(r.dev_warm == n.dev_warm && r.dev_graphs == n.dev_graphs, "the measured lines are the new ones: %lld %d",
          (long long) r.dev_warm, r.dev_graphs);
    CHECK(r.arena_peak == m.arena_peak, "the arena peak the warm-up did not measure was kept: %lld", (long long) r.arena_peak);
    CHECK(r.dev_snap == m.dev_snap, "the snapshot planes the warm-up did not measure were kept: %lld", (long long) r.dev_snap);

    // the arena peak and the snapshot planes are high-water marks across runs: a short run that measured less keeps
    // the stored larger figure
    n.arena_peak = 512ll << 20;
    n.dev_snap   = 60ll << 20;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r), "read back after a smaller measurement");
    CHECK(r.arena_peak == m.arena_peak, "a smaller arena peak keeps the stored larger one: %lld", (long long) r.arena_peak);
    CHECK(r.dev_snap == m.dev_snap, "a smaller snapshot figure keeps the stored larger one: %lld", (long long) r.dev_snap);

    // a zero is no measurement either: a warm-up whose host pages shrank while it ran, and one without a device
    n.kept_graph_host = 0;
    n.dev_warm        = -1;
    n.dev_graph       = 0;
    n.dev_graph_dft   = 0;
    n.dev_graphs_tgt  = 0;
    n.dev_graphs_dft  = 0;
    n.arena_peak      = 4096ll << 20;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.kept_graph_host == m.kept_graph_host && r.dev_warm == (300 << 20) &&
          r.dev_graph == m.dev_graph && r.dev_graph_dft == m.dev_graph_dft &&
          r.dev_graphs_tgt == m.dev_graphs_tgt && r.dev_graphs_dft == m.dev_graphs_dft &&
          r.arena_peak == (4096ll << 20),
          "a zero or a -1 keeps the last figure: %lld %lld %lld %lld %d %d %lld", (long long) r.kept_graph_host,
          (long long) r.dev_warm, (long long) r.dev_graph, (long long) r.dev_graph_dft, r.dev_graphs_tgt,
          r.dev_graphs_dft, (long long) r.arena_peak);
    CHECK(r.dev_snap == m.dev_snap, "a -1 snapshot figure keeps the last: %lld", (long long) r.dev_snap);

    // a larger snapshot figure replaces the stored one; a zero keeps it: the planes only grow, so the stored figure is
    // the high-water mark across runs
    n.dev_snap = 200ll << 20;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.dev_snap == (200ll << 20),
          "a larger snapshot figure replaces the stored one: %lld", (long long) r.dev_snap);
    n.dev_snap = 0;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.dev_snap == (200ll << 20),
          "a zero snapshot figure keeps the stored high-water mark: %lld", (long long) r.dev_snap);

    // the captured graphs of the map are a high-water mark too: the plan prices the map at how many graphs the maps
    // really held captured, which the warm-up alone does not reach
    n.dev_graphs_captured = 9;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.dev_graphs_captured == m.dev_graphs_captured,
          "a smaller captured count keeps the stored larger one: %d", r.dev_graphs_captured);
    n.dev_graphs_captured = 100;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.dev_graphs_captured == 100,
          "a larger captured count replaces the stored one: %d", r.dev_graphs_captured);
    n.dev_graphs_captured = 0;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.dev_graphs_captured == 100,
          "a zero captured count keeps the stored high-water mark: %d", r.dev_graphs_captured);

    // the device graph map is priced by the count the warm-up measured times the per-graph bytes, never above the cap
    CHECK(common_mem_plan_graph_map_bytes(11ll << 20, 0, 64) == (704ll << 20), "an unmeasured count prices the cap");
    CHECK(common_mem_plan_graph_map_bytes(17910016, 8, 64) == 17910016ll * 8, "8 measured graphs of 17.1 MiB");
    CHECK(common_mem_plan_graph_map_bytes(17910016, 80, 64) == 17910016ll * 64, "a count above the cap is the cap");
    CHECK(common_mem_plan_graph_map_bytes(17910016, 8, 0) == 0, "an uncapped map is not priced");
    // target 8 x 17.1 MiB + draft 8 x 0.4 MiB = 140 MiB against the 64 x 11 MiB = 704 MiB cap price
    CHECK(common_mem_plan_graph_map_bytes(17910016, 8, 64) + common_mem_plan_graph_map_bytes(419430, 8, 64) == 17910016ll * 8 + 419430ll * 8,
          "the two contexts are priced apart");

    // another shape: not used, and said
    common_params other = params;
    other.n_ubatch = params.n_ubatch + 512;
    CHECK(!common_mem_plan_measured_read(other, r), "a file of another shape is not used");

    // a corrupt line is not used either, instead of throwing
    {
        std::ofstream f(params.mem_plan_measured, std::ios::app);
        f << "dev_warm=seven\n";
    }
    CHECK(!common_mem_plan_measured_read(params, r), "a bad line is refused");

    fs::remove_all(dir);
    fprintf(stderr, "ok\n");
    return 0;
}
