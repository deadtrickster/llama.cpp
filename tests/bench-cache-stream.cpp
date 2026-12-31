// bench-cache-stream: how fast a restore's row groups come out of the pack store, read locally or from a peer
// over the cache tier's HTTP routes, under the stream the sliced install uses.
//
//   bench-cache-stream --dir DIR [--groups N] [--group-mib M] [--run R] [--http] [--rate MBPS]
//                      [--workers W] [--ring R] [--pass-ms P] [--slice-ms S] [--install-us U] [--reps K]
//   bench-cache-stream --record FILE [--dir DIR] [--draft] ...   stream a real record's groups from its packs
//
// --record  the spill record whose own group list is streamed out of the packs in its directory (--dir, or the
//           record's directory), as a restore reads it
// --draft   stream the record's draft row groups instead of the target's
//
// --run R   groups written per pack before it rolls: a long conversation's groups sit in many packs in runs
// --http    serve DIR on 127.0.0.1 and read it back as a peer would
// --rate    cap the reader's transfers at MBPS (the process-wide bucket the tests use to stand in for a link)
// --workers the stream's reader mode: 0 = a thread per pack file, W > 0 = W readers taking the next turn
// --pass-ms the loop's pass length between install slices (0 = a loop with nothing else to do)
// --share PCT  [install-share] each slice may take PCT% of the pass before it, waiting for groups inside it
// --interleave K  read the packs round robin, K groups of each at a time (0 = pack after pack)
// --peer URL  read DIR back through a serve that is already running over it (a llama-cache-serve), not one in process

#include "cache-pack.h"
#include "cache-vfs.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

static const std::string MODEL  = "bench-model-0000";
static const int32_t     WINDOW = 256;

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// [read-size] the group lists out of a spill record's header, as the server reads them: the packed tokens, then
// the checkpoints, then the target's row groups and the draft's
static bool read_record_groups(const std::string & path, std::vector<cache_group_id> & target,
                               std::vector<cache_group_id> & draft) {
    std::ifstream f(path, std::ios::binary);
    uint32_t      magic = 0, version = 0;
    uint64_t      hlen = 0;

    if (!f.read(reinterpret_cast<char *>(&magic), 4) || !f.read(reinterpret_cast<char *>(&version), 4) ||
        !f.read(reinterpret_cast<char *>(&hlen), 8) || magic != 0x4C325350u) { // "L2SP"
        return false;
    }

    std::vector<char> hdr((size_t) hlen);

    if (hlen == 0 || !f.read(hdr.data(), (std::streamsize) hlen)) {
        return false;
    }

    size_t p = 0;
    const auto get = [&](void * dst, size_t n) {
        if (p + n > hdr.size()) {
            return false;
        }
        memcpy(dst, hdr.data() + p, n);
        p += n;
        return true;
    };
    const auto get_bytes = [&]() {
        uint64_t n = 0;
        if (!get(&n, 8) || p + n > hdr.size()) {
            return false;
        }
        p += (size_t) n;
        return true;
    };

    if (!get_bytes()) {
        return false;
    }

    uint32_t n_ckpt = 0;
    if (!get(&n_ckpt, 4)) {
        return false;
    }
    for (uint32_t i = 0; i < n_ckpt; ++i) {
        int64_t  n_tokens = 0;
        int32_t  id_task = 0, pos_min = 0, pos_max = 0;
        uint64_t n_bytes = 0;
        if (!get(&n_tokens, 8) || !get(&id_task, 4) || !get(&pos_min, 4) || !get(&pos_max, 4) || !get(&n_bytes, 8)) {
            return false;
        }
        if (version >= 8) {
            uint8_t named = 0;
            if (!get(&named, 1)) {
                return false;
            }
            if (named) {
                int32_t  pos_lo = 0;
                uint64_t hi = 0, lo = 0;
                if (!get(&pos_lo, 4) || !get(&hi, 8) || !get(&lo, 8)) {
                    return false;
                }
            }
        }
    }

    uint8_t deep = 0;
    if (!get(&deep, 1)) {
        return false;
    }

    const auto get_list = [&](std::vector<cache_group_id> & list) {
        uint32_t n = 0;
        if (!get(&n, 4)) {
            return false;
        }
        list.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            int32_t  pos = 0, win = 0;
            uint64_t hi = 0, lo = 0;
            if (!get(&pos, 4) || !get(&win, 4) || !get(&hi, 8) || !get(&lo, 8)) {
                return false;
            }
            cache_group_id g;
            g.key.pos_lo  = (llama_pos) pos;
            g.key.n_window = win;
            g.hash_hi     = hi;
            g.hash_lo     = lo;
            list.push_back(g);
        }
        return true;
    };

    if (version >= 5 && !get_list(target)) {
        return false;
    }
    if (version >= 9 && !get_list(draft)) {
        return false;
    }
    return true;
}

// the model key the packs of a directory are named by: pkp-<model_key>-<six digits>.pack
static std::string model_key_in_dir(const std::string & dir) {
    std::error_code ec;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("pkp-", 0) == 0 && name.size() > 16 && name.compare(name.size() - 5, 5, ".pack") == 0) {
            return name.substr(4, name.size() - 16);
        }
    }
    return std::string();
}

static void drop_cache(const std::string & dir) {
    std::error_code ec;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) {
        const int fd = ::open(e.path().c_str(), O_RDONLY);
        if (fd >= 0) {
            ::fdatasync(fd);
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }
}

int main(int argc, char ** argv) {
    std::string dir;
    size_t      n_groups   = 200;
    double      group_mib  = 7.5;
    size_t      run        = 10;
    bool        http       = false;
    double      rate       = 0.0;
    int         workers    = 0;
    size_t      ring       = 8;
    int         pass_ms    = 0;
    int         slice_ms   = 20;
    int         share      = 0;
    int         install_us = 1100;
    int         reps       = 3;
    size_t      interleave = 0;
    std::string peer;
    std::string record;
    bool        draft_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto              v = [&]() { return i + 1 < argc ? argv[++i] : (char *) "0"; };
        if (a == "--dir") {
            dir = v();
        } else if (a == "--groups") {
            n_groups = std::strtoull(v(), nullptr, 10);
        } else if (a == "--group-mib") {
            group_mib = std::atof(v());
        } else if (a == "--run") {
            run = std::max<size_t>(1, std::strtoull(v(), nullptr, 10));
        } else if (a == "--http") {
            http = true;
        } else if (a == "--rate") {
            rate = std::atof(v());
        } else if (a == "--workers") {
            workers = std::atoi(v());
        } else if (a == "--ring") {
            ring = std::strtoull(v(), nullptr, 10);
        } else if (a == "--pass-ms") {
            pass_ms = std::atoi(v());
        } else if (a == "--share") {
            share = std::atoi(v());
        } else if (a == "--slice-ms") {
            slice_ms = std::atoi(v());
        } else if (a == "--install-us") {
            install_us = std::atoi(v());
        } else if (a == "--interleave") {
            interleave = std::strtoull(v(), nullptr, 10);
        } else if (a == "--peer") {
            peer = v();
            http = true;
        } else if (a == "--reps") {
            reps = std::atoi(v());
        } else if (a == "--record") {
            record = v();
        } else if (a == "--draft") {
            draft_only = true;
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    if (dir.empty()) {
        if (record.empty()) {
            fprintf(stderr, "--dir is required\n");
            return 2;
        }
        dir = std::filesystem::path(record).parent_path().string();
    }

    size_t      group_bytes = (size_t) (group_mib * 1048576.0) / 4096 * 4096;
    size_t      pack_max    = run * (group_bytes + 65536);
    std::string model_key   = MODEL;
    int32_t     window      = WINDOW;

    std::error_code ec;

    std::vector<cache_group_id> ids;

    if (!record.empty()) {
        // [read-size] a real record: its own group list, streamed out of the packs in its directory
        std::vector<cache_group_id> target, draft;

        if (!read_record_groups(record, target, draft)) {
            fprintf(stderr, "cannot read the record's groups: %s\n", record.c_str());
            return 1;
        }
        ids = draft_only ? draft : target;
        if (ids.empty()) {
            fprintf(stderr, "the record names no row groups of that kind\n");
            return 1;
        }
        model_key  = model_key_in_dir(dir);
        window     = ids[0].key.n_window;
        group_bytes = 0;
        if (model_key.empty()) {
            fprintf(stderr, "no pack in %s names a model key\n", dir.c_str());
            return 1;
        }
        for (auto & g : ids) {
            g.key.model_key = model_key;
        }
        printf("record %s: %zu %s groups, model %s, window %d\n", record.c_str(), ids.size(),
               draft_only ? "draft" : "target", model_key.c_str(), (int) window);
    } else {
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);

        cache_pack_store w(dir, MODEL, WINDOW, pack_max);
        std::string      err;
        if (!w.open(err)) {
            fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        std::vector<uint8_t> buf(group_bytes);
        std::mt19937_64      rng(42);
        for (size_t g = 0; g < n_groups; ++g) {
            for (size_t k = 0; k + 8 <= buf.size(); k += 8) {
                const uint64_t r = rng();
                memcpy(buf.data() + k, &r, 8);
            }
            cache_group_key key;
            key.model_key = MODEL;
            key.pos_lo    = (llama_pos) (g * WINDOW);
            key.n_window  = WINDOW;
            cache_group_append res;
            if (!w.append(key, buf.data(), buf.size(), res, err)) {
                fprintf(stderr, "append %zu: %s\n", g, err.c_str());
                return 1;
            }
            ids.push_back(res.id);
        }
    }

    // a record whose groups come back from its packs in turns of `interleave`, as a conversation that grew over
    // hours does: a pack holds its early windows and some later ones, so its reader is needed again later
    if (interleave > 0 && record.empty()) {
        std::vector<cache_group_id> order;
        const size_t                n_packs = (ids.size() + run - 1) / run;
        for (size_t at = 0; order.size() < ids.size(); at += interleave) {
            for (size_t p = 0; p < n_packs; ++p) {
                for (size_t k = at; k < at + interleave && k < run && p * run + k < ids.size(); ++k) {
                    order.push_back(ids[p * run + k]);
                }
            }
        }
        ids.swap(order);
    }

    std::unique_ptr<cache_vfs_server> srv;
    std::string                       src = dir;

    if (!peer.empty()) {
        src = peer + "/d0";
        if (rate > 0.0) {
            cache_vfs_set_rate(rate);
        }
    } else if (http) {
        int port = 0;
        for (int tries = 0; tries < 50 && !srv; ++tries) {
            port = 20000 + (int) ((now_us() / 7 + tries * 131) % 20000);
            auto        s = std::make_unique<cache_vfs_server>(std::vector<std::string>{ dir },
                                                        [](const std::string &) { return true; }, nullptr);
            std::string err;
            if (s->start("127.0.0.1:" + std::to_string(port), err)) {
                srv = std::move(s);
            }
        }
        if (!srv) {
            fprintf(stderr, "no port to serve on\n");
            return 1;
        }
        src = "http://127.0.0.1:" + std::to_string(port) + "/d0";
        if (rate > 0.0) {
            cache_vfs_set_rate(rate);
        }
    }

    cache_pack_store r(std::vector<std::string>{ src }, model_key, window, pack_max, "pkp-", /*read_only*/ true);
    {
        std::string err;
        if (!r.open(err)) {
            fprintf(stderr, "open %s: %s\n", src.c_str(), err.c_str());
            return 1;
        }
    }

    cache_pack_store::stream::set_workers(workers);

    const double total_mib = record.empty() ? (double) n_groups * group_bytes / 1048576.0 : 0.0;

    for (int rep = 0; rep < reps; ++rep) {
        drop_cache(dir);

        cache_pack_store::stream s;
        const int64_t            t0 = now_us();

        if (!s.begin(r, ids, ring)) {
            fprintf(stderr, "the stream did not start\n");
            return 1;
        }

        size_t n_out  = 0;
        size_t passes = 0;
        size_t bytes  = 0;

        while (n_out < ids.size()) {
            if (pass_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(pass_ms));
            }
            passes++;
            // [install-share] the slice may take this share of the pass it follows, and waits for groups inside it
            const int64_t budget   = std::max<int64_t>((int64_t) slice_ms * 1000, (int64_t) share * pass_ms * 10);
            const int64_t deadline = now_us() + budget;
            bool          end      = false;
            while (now_us() < deadline) {
                const int64_t left = deadline - now_us();
                if (!s.wait_ready(pass_ms == 0 ? 100000 : share > 0 ? std::max<int64_t>(200, left) : 200)) {
                    break;
                }
                size_t           i = 0;
                cache_group_view buf;
                std::string      why;
                if (!s.next(i, buf, why)) {
                    if (!why.empty()) {
                        fprintf(stderr, "stream failed: %s\n", why.c_str());
                        return 1;
                    }
                    end = true;
                    break;
                }
                bytes += buf.size();
                n_out++;
                if (install_us > 0) {
                    const int64_t until = now_us() + install_us;
                    while (now_us() < until) {
                    }
                }
            }
            if (end) {
                break;
            }
        }

        const double ms = (now_us() - t0) / 1000.0;
        const double mib = record.empty() ? total_mib : (double) bytes / 1048576.0;
        const double per_group = record.empty() ? group_bytes / 1048576.0
                                                : (n_out > 0 ? (double) bytes / n_out / 1048576.0 : 0.0);
        printf("%s workers=%d run=%zu groups=%zu x %.2f MiB ring=%zu pass=%dms share=%d%%: %.0f ms, %.2f GB/s, disk %.0f ms "
               "(%.1f in flight), verify %.0f ms, %zu passes, %.1f groups/pass\n",
               http ? "http " : "local", workers, run, n_out, per_group, ring, pass_ms, share, ms,
               mib / 1024.0 / (ms / 1000.0), s.disk_us() / 1000.0, s.disk_us() / 1000.0 / ms,
               s.verify_us() / 1000.0, passes, (double) n_out / std::max<size_t>(1, passes));
        fflush(stdout);
    }

    if (srv) {
        srv->stop();
    }

    if (record.empty()) {
        std::filesystem::remove_all(dir, ec);
    }

    return 0;
}
