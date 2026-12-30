// [mem-plan] The warm-up's measurements outlive a start: written to the file the next plan of the same shape reads,
// and a line a warm-up could not measure keeps the last good figure instead of erasing it. A file measured for
// another shape is not used.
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
    m.dev_graphs      = 12;
    m.arena_peak      = 3392ll << 20;
    common_mem_plan_measured_write(params, m);
    CHECK(fs::exists(params.mem_plan_measured), "the file is written");

    common_mem_plan_measured r;
    CHECK(common_mem_plan_measured_read(params, r), "read back");
    CHECK(r.kept_graph_host == m.kept_graph_host && r.dev_warm == m.dev_warm && r.dev_pools == m.dev_pools &&
          r.dev_graph == m.dev_graph && r.dev_graphs == m.dev_graphs && r.arena_peak == m.arena_peak,
          "read %lld %lld %lld %lld %d %lld", (long long) r.kept_graph_host, (long long) r.dev_warm, (long long) r.dev_pools,
          (long long) r.dev_graph, r.dev_graphs, (long long) r.arena_peak);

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
    CHECK(r.dev_warm == n.dev_warm && r.dev_graphs == n.dev_graphs, "the measured lines are the new ones: %lld %d",
          (long long) r.dev_warm, r.dev_graphs);
    CHECK(r.arena_peak == m.arena_peak, "the arena peak the warm-up did not measure was kept: %lld", (long long) r.arena_peak);

    // a zero is no measurement either: a warm-up whose host pages shrank while it ran, and one without a device
    n.kept_graph_host = 0;
    n.dev_warm        = -1;
    n.dev_graph       = 0;
    n.arena_peak      = 4096ll << 20;
    common_mem_plan_measured_write(params, n);
    CHECK(common_mem_plan_measured_read(params, r) && r.kept_graph_host == m.kept_graph_host && r.dev_warm == (300 << 20) &&
          r.dev_graph == m.dev_graph && r.arena_peak == (4096ll << 20),
          "a zero or a -1 keeps the last figure: %lld %lld %lld %lld", (long long) r.kept_graph_host, (long long) r.dev_warm,
          (long long) r.dev_graph, (long long) r.arena_peak);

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
