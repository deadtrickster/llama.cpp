#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "build-info.h"
#include "common.h"

#include "../src/llama-ext.h"

#include "fit.h"
#include "granule-arena.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "unicode.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

// the CPU-placed weights stay in the model file: page cache is reclaimable, a pinned host buffer is not
static bool common_cpu_weights_file(const common_params & params) {
    return params.cpu_weights_file >= 0 ? params.cpu_weights_file == 1 : params.mem_static;
}

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__

/**
 * Returns number of CPUs on system that are useful for math.
 */
int32_t common_cpu_get_num_math() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            int result = cpu_count_math_cpus(n_cpu);
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__riscv) && defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    int32_t n_a100 = 0;
    while (std::getline(cpuinfo, line)) {
        std::istringstream fields(line);
        std::string key;
        std::string separator;
        uint64_t marchid;
        if (fields >> key >> separator >> std::hex >> marchid &&
            key == "marchid" && separator == ":" && marchid == UINT64_C(0x8000000041000002)) {
            ++n_a100;
        }
    }
    if (n_a100 > 0) {
        return n_a100;
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
// only wildcards recurse, too many wildcards: no match
static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= COMMON_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1)) return true;
                if (*str == '\0') return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1)) return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end)) return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[') return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str) return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

void fs_write_atomic(const std::filesystem::path & path, const std::string & data, bool owner_only) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
#if !defined(_WIN32)
    if (owner_only && file.is_open()) {
        // before the data is written, the rename keeps the permissions
        std::filesystem::permissions(path_tmp, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
        if (ec) {
            file.setstate(std::ios::failbit);
        }
    }
#else
    (void) owner_only;
#endif
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

static std::filesystem::path fs_get_config_root() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory;
}

std::filesystem::path fs_get_legacy_config_directory() {
    return fs_get_config_root() / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    return fs_get_config_root() / "llama";
}

std::filesystem::path fs_get_data_directory() {
    std::filesystem::path data_directory = common_get_env("LLAMA_HOME");
    if (!data_directory.empty()) {
        return data_directory;
    }
#if defined(_WIN32)
    data_directory = common_get_env("LOCALAPPDATA");
    if (data_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
    return data_directory / "llama";
#else
    return get_home_directory() / ".llama";
#endif
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
    { COMMON_DECISION_TYPE_VLLM_DECISION2, "vllm-decision2" },
    { COMMON_DECISION_TYPE_VLLM_D3,        "vllm-d3"        },
    { COMMON_DECISION_TYPE_LFM2_D1,        "lfm2-d1"       },
    { COMMON_DECISION_TYPE_LFM2_D1_OMNI,   "lfm2-d1-omni"  },
    { COMMON_DECISION_TYPE_GRANITE_SWITCH, "granite-switch"},
    { COMMON_DECISION_TYPE_H2O_LIGHTNING,  "h2o-lightning" },
    { COMMON_DECISION_TYPE_NEMOTRON_DECISION, "nvidia-nemotron-decision" },
    { COMMON_DECISION_TYPE_MINICPM_OCR_JEV, "openbmb-minicpm-ocr-jev" },
    { COMMON_DECISION_TYPE_LFM3_D1,        "lfm3-d1"       },
    { COMMON_DECISION_TYPE_LFM3_D1_OMNI,   "lfm3-d1-omni"  },
    { COMMON_DECISION_TYPE_CLEF_OMNI,      "cloudflare-clef-omni" },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

common_gguf_info common_get_gguf_info(const std::string & fname) {
    common_gguf_info info;

    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(fname.c_str(), gguf_params));
    if (!gguf_ctx) {
        return info; // missing or unreadable file
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return info;
    }

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), (arch + ".decision.type").c_str());
    if (type_id < 0) {
        info.decision_type = COMMON_DECISION_TYPE_NONE;
    } else if (gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING) {
        info.decision_type = common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
    }

    // same key and type as the model loader
    const int64_t ctx_id = gguf_find_key(gguf_ctx.get(), (arch + ".context_length").c_str());
    if (ctx_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), ctx_id) == GGUF_TYPE_UINT32) {
        info.n_ctx_train = gguf_get_val_u32(gguf_ctx.get(), ctx_id);
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = gguf_find_key(gguf_ctx.get(), "tokenizer.chat_template") >= 0;

    // a saved model writes the key with LLAMA_TOKEN_NULL (-1); only a real decoder start token makes
    // the model an encoder-decoder (upstream 7bc939427 read the key's presence alone)
    const int64_t dec_id = gguf_find_key(gguf_ctx.get(), (arch + ".decoder_start_token_id").c_str());
    if (dec_id >= 0) {
        const enum gguf_type t = gguf_get_kv_type(gguf_ctx.get(), dec_id);
        if (t == GGUF_TYPE_UINT32) {
            info.is_enc_dec = gguf_get_val_u32(gguf_ctx.get(), dec_id) != (uint32_t) LLAMA_TOKEN_NULL;
        } else if (t == GGUF_TYPE_INT32) {
            info.is_enc_dec = gguf_get_val_i32(gguf_ctx.get(), dec_id) != (int32_t) LLAMA_TOKEN_NULL;
        }
    }

    return info;
}

void common_moe_cache_fit(common_params & params) {
    if (!params.moe_cache_fit) {
        return;
    }
    // once: a second load with the same params (e.g. the server after a sleep) keeps what was picked
    params.moe_cache_fit = false;

    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        LOG_WRN("%s: the MoE cache does not support tensor parallelism, nothing is changed\n", __func__);
        return;
    }

    constexpr int64_t MiB = 1024*1024;
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths = params.model.get_paths();
    const auto & keep = params.moe_cache_fit_keep;

    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    // the memory that the model and its context need with the current params, without allocating it
    // mem has one entry per device, then the host
    struct measurement {
        std::vector<ggml_backend_dev_t> devs;
        common_device_memory_data_vec   mem;
        uint32_t n_expert = 0;
        // per device: what a draft context needs more if it cannot share the compute buffers of the main context, 0 if mem has it
        std::vector<int64_t> dft_own;
    };
    // a context size that is not given: --fit gives each sequence the context that the model was trained with, see common_fit_params
    // without --fit the sequences have it together, which is what a context of size 0 is measured with
    uint32_t n_ctx_fit = 0; // not known before the first measurement
    auto measure = [&](measurement & m) {
        uint32_t n_gpu_layers = 0;
        uint32_t n_skip       = 0;
        uint32_t n_ctx_train  = 0;
        try {
            auto mparams = common_model_params_to_llama(params);
            auto cparams = common_context_params_to_llama(params);
            const uint32_t n_streams  = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
            const bool     n_ctx_auto = params.fit_params && cparams.n_ctx == 0 && n_streams > 1;
            if (n_ctx_auto) {
                cparams.n_ctx = n_ctx_fit;
            }
            // a paired draft context is created with the main context as its ctx_other, which stays loaded for it
            common_fit_loaded loaded_main;
            common_fit_loaded * keep_main = (has_draft || spec_mtp) && params.speculative.draft.ctx_paired ? &loaded_main : nullptr;
            m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            if (n_ctx_auto && n_ctx_fit == 0) {
                n_ctx_fit     = (uint32_t) std::min<uint64_t>((uint64_t) n_ctx_train*n_streams, UINT32_MAX);
                cparams.n_ctx = n_ctx_fit;
                m.mem = common_get_device_memory_data(paths, &mparams, &cparams, m.devs, n_gpu_layers, n_skip, n_ctx_train, m.n_expert, keep_main, log_level);
            }
            m.dft_own.assign(m.devs.size(), 0);

            // a draft model or an MTP context uses the same devices
            if (has_draft || spec_mtp) {
                common_params params_dft = common_base_params_to_speculative(params);
                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq  = 0;
                cparams_dft.n_ctx     = cparams.n_ctx != 0 ? cparams.n_ctx : n_ctx_train;
                // the context of some draft models (e.g. DFlash) cannot be created without it
                cparams_dft.ctx_other = loaded_main.ctx.get();

                std::vector<ggml_backend_dev_t> devs_dft;
                uint32_t n_expert_dft = 0;
                const auto mem_dft = common_get_device_memory_data(params_dft.model.get_paths(), &mparams_dft, &cparams_dft, devs_dft,
                    n_gpu_layers, n_skip, n_ctx_train, n_expert_dft, nullptr, log_level);
                // it allocates its graphs in the compute buffers of the main context if the program pairs the two contexts,
                // unless the cache keeps experts in them
                const bool shared = params.speculative.draft.ctx_paired && devs_dft == m.devs &&
                    m.mem.back().compute_shareable && mem_dft.back().compute_shareable;
                for (size_t j = 0; j < devs_dft.size(); j++) {
                    for (size_t i = 0; i < m.devs.size(); i++) {
                        if (devs_dft[j] == m.devs[i]) {
                            m.mem[i].model   += has_draft ? mem_dft[j].model : 0; // an MTP context runs on the weights of the main model
                            m.mem[i].context += mem_dft[j].context;
                            if (shared) {
                                m.dft_own[i]     = (int64_t) std::min(m.mem[i].compute, mem_dft[j].compute);
                                m.mem[i].compute = std::max(m.mem[i].compute, mem_dft[j].compute);
                            } else {
                                m.mem[i].compute += mem_dft[j].compute;
                            }
                        }
                    }
                }
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: failed to measure the memory use: %s\n", __func__, e.what());
            return false;
        }
        return true;
    };

    auto margin = [&](size_t i) {
        return (int64_t) params.fit_params_target[std::min(i, params.fit_params_target.size() - 1)];
    };
    auto used = [](const common_device_memory_data & d) {
        return (int64_t) (d.model + d.context + d.compute);
    };
    // the host weights that a load reads into the RAM: tensors that are read on demand stay in the mapped file
    auto host_weights = [](const measurement & m) {
        return (int64_t) m.mem.back().model - (int64_t) m.mem.back().model_lazy;
    };
    // the part of the cache that device i gets, as llama_moe_cache splits its size: by --tensor-split if it is given,
    // else by the memory that the device has free when the cache is created, after the model and the context
    auto weight = [&](const measurement & m, size_t i) {
        if (std::any_of(params.tensor_split, params.tensor_split + m.devs.size(), [](float x) { return x != 0.0f; })) {
            return (double) std::max(params.tensor_split[i], 0.0f);
        }
        return (double) std::max<int64_t>(m.mem[i].free - (int64_t) (m.mem[i].model + m.mem[i].context), 1);
    };
    // what device i has left after the margin, and 64 MiB less so that --fit still sees the margin when the free memory moves a little
    // the free memory of an integrated GPU is the RAM, which the host weights need too
    // dft_own: a draft context does not share the compute buffers of the main context
    auto room_dev = [&](const measurement & m, size_t i, bool dft_own = false) {
        const auto & host = m.mem.back();
        const int64_t shared = ggml_backend_dev_type(m.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? host_weights(m) + (int64_t) (host.context + host.compute) : 0;
        return m.mem[i].free - used(m.mem[i]) - margin(i) - 64*MiB - shared - (dft_own ? m.dft_own[i] : 0);
    };
    // the largest cache that leaves this on every device, an estimate: a size is checked with the cache in place, see fits
    auto room = [&](const measurement & m, bool dft_own = false) {
        double sum = 0.0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            sum += weight(m, i);
        }
        int64_t res = INT64_MAX;
        for (size_t i = 0; i < m.devs.size(); i++) {
            const int64_t r = room_dev(m, i, dft_own);
            if (r <= 0) {
                return r;
            }
            const double w = weight(m, i);
            if (w > 0.0) {
                res = std::min(res, (int64_t) std::min((double) r*sum/w, 1e18));
            }
        }
        return res == INT64_MAX ? (int64_t) 0 : res;
    };
    // whether a measurement with the cache in place leaves the margin on every device
    // it has the cache of each device as llama_moe_cache splits it, and the compute buffers of a draft context that cannot share those of the cache
    auto fits = [&](const measurement & mc) {
        for (size_t i = 0; i < mc.devs.size(); i++) {
            if (room_dev(mc, i) < 0) {
                return false;
            }
        }
        return true;
    };

    auto & tbo = params.tensor_buft_overrides;
    const bool   placement_user = !tbo.empty() && tbo[0].pattern != nullptr;
    const size_t size_user      = params.moe_cache_size;

    // the params as given, if no cache can be set up
    const int32_t         n_ubatch_user     = params.n_ubatch;
    const int32_t         n_batch_user      = params.n_batch;
    const int32_t         n_ubatch_dft_user = params.speculative.draft.n_ubatch; // 0: the draft context has the ubatch of the main context
    const llama_load_mode load_mode_user    = params.load_mode;
    const float           cpu_share_user    = params.moe_cache_cpu_share;
    const int32_t         threads_user[]    = { params.cpuparams.n_threads, params.cpuparams_batch.n_threads };
    auto restore = [&]() {
        if (!placement_user && !tbo.empty()) {
            tbo[0] = { nullptr, nullptr };
        }
        params.moe_cache_size             = size_user;
        params.n_ubatch                   = n_ubatch_user;
        params.n_batch                    = n_batch_user;
        params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        params.load_mode                  = load_mode_user;
        params.moe_cache_cpu_share        = cpu_share_user;
        params.cpuparams.n_threads        = threads_user[0];
        params.cpuparams_batch.n_threads  = threads_user[1];
    };

    // without the cache first: what the model needs as it is
    measurement m;
    params.moe_cache_size = 0;
    const bool measured = measure(m);
    params.moe_cache_size = size_user;
    if (!measured) {
        return;
    }
    if (m.devs.empty() || m.n_expert == 0) {
        LOG_WRN("%s: %s, nothing is changed\n", __func__, m.devs.empty() ? "no device to offload to" : "the model has no experts");
        return;
    }
    const int64_t host_before = host_weights(m);

    std::string line_placement = "kept as given";
    if (!placement_user) {
        bool fits = true;
        int64_t free_sum = 0;
        int64_t used_sum = 0;
        for (size_t i = 0; i < m.devs.size(); i++) {
            fits      = fits && room_dev(m, i) + 64*MiB >= 0;
            free_sum += m.mem[i].free;
            used_sum += used(m.mem[i]);
        }
        if (fits && size_user == 0) {
            LOG_INF("%s: the model fits in the device memory (%" PRId64 " of %" PRId64 " MiB free), no experts are kept in the CPU and the MoE cache is not used\n",
                __func__, used_sum/MiB, free_sum/MiB);
            return;
        }

        // all the experts in the CPU, as -cmoe
        if (tbo.size() < llama_max_tensor_buft_overrides()) {
            tbo.resize(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
        }
        tbo[0] = llm_ffn_exps_cpu_override();
        params.moe_cache_size = 0;
        const bool ok = measure(m);
        params.moe_cache_size = size_user;
        if (!ok || (room(m) <= 0 && size_user == 0)) {
            restore();
            LOG_WRN("%s: the model does not fit in the device memory without its experts either, nothing is changed\n", __func__);
            return;
        }
        line_placement = string_format("all, as -cmoe (the model needs %" PRId64 " MiB, the devices have %" PRId64 " MiB free)", used_sum/MiB, free_sum/MiB);
    }
    const int64_t host_model   = host_weights(m);
    const int64_t host_experts = placement_user ? host_model : host_model - host_before;

    // ubatch: a prompt uploads the experts that it uses once per ubatch, so larger is faster, and the compute buffers of the devices grow with it
    // devices that lend their compute buffers to the cache while only small ubatches run (see llama_moe_cache::borrow) lose no cache to them during generation:
    // there the largest of 8192, 4096, 2048 and 1024 is taken that costs at most half of the room of the cache, and the batch size grows with it if it is not given
    // on other devices: the batch size (at most 2048) or 1024, when it costs at most a quarter of the room of the cache
    // a draft context has compute buffers of its own when the cache keeps experts in those of the main context, which is taken as given for the larger ubatches
    // its ubatch does not grow with the one of the main context, unless it is given: it has no MoE cache, so it uploads no experts per ubatch,
    // and its larger compute buffers would take memory from the cache of the main context
    // a preset can set the ubatch and the batch size too
    static const int32_t n_ubatch_default = common_params().n_ubatch;
    static const int32_t n_batch_default  = common_params().n_batch;
    // the ubatches of up to n_lent tokens keep experts in the compute buffers, 0 if a device does not lend its buffer or with more sequences than that
    uint32_t n_lent = m.devs.empty() ? 0 : UINT32_MAX;
    for (size_t i = 0; i < m.devs.size(); i++) {
        n_lent = std::min(n_lent, m.mem[i].moe_borrow_n_tokens);
    }
    if ((uint32_t) std::max(params.n_parallel, 1) > n_lent) {
        n_lent = 0;
    }
    // the size of the experts that the cache keeps in the compute buffers during generation with the current params
    // measured with the cache in place, at the size that it has if a draft context shares the compute buffers: a smaller cache keeps at least as many layers there
    measurement m_cache; // the last measurement with the cache in place, without one if there is none
    auto measure_lent = [&](const measurement & m) {
        m_cache = m;
        if (n_lent == 0 || params.n_ubatch <= (int32_t) n_lent) {
            return (int64_t) 0;
        }
        const int64_t size = size_user > 0 ? (int64_t) size_user : std::min(room(m) - 8*MiB, host_model);
        if (size <= 0) {
            return (int64_t) 0;
        }
        params.moe_cache_size = (size_t) size;
        measurement mc;
        const bool ok = measure(mc);
        params.moe_cache_size = size_user;
        if (!ok) {
            return (int64_t) 0;
        }
        int64_t res = 0;
        for (size_t i = 0; i < mc.devs.size(); i++) {
            res += (int64_t) mc.mem[i].moe_borrow;
        }
        m_cache = mc;
        return res;
    };
    int64_t lent = -1; // not measured
    const bool    ubatch_fit = !keep.n_ubatch && params.n_ubatch == n_ubatch_default;
    const int32_t b_base     = params.n_batch;
    if (ubatch_fit) {
        const int32_t ub_base   = params.n_ubatch;
        // the draft context keeps this ubatch while the one of the main context is raised
        // m is measured with it: a draft ubatch that is not given is the one of the main context
        if ((has_draft || spec_mtp) && n_ubatch_dft_user == 0) {
            params.speculative.draft.n_ubatch = ub_base;
        }
        if (std::any_of(m.dft_own.begin(), m.dft_own.end(), [](int64_t v) { return v > 0; })) {
            lent = measure_lent(m);
        }
        const int64_t room_base = room(m, lent > 0);
        // the batch size limits the ubatch, unless it can grow with it
        const bool    b_free = n_lent > 0 && !keep.n_batch && b_base == n_batch_default;
        const int32_t ub_max = b_free ? 8192 : n_lent > 0 ? b_base : std::min(b_base, (int32_t) 2048);
        int32_t ub_prev = 0;
        for (int32_t ub : { 8192, 4096, 2048, 1024 }) {
            ub = std::min(ub, ub_max);
            if (ub == ub_prev || ub <= ub_base || params.n_ubatch != ub_base || (params.n_ctx > 0 && ub > params.n_ctx)) {
                continue;
            }
            ub_prev = ub;
            params.n_ubatch       = ub;
            params.n_batch        = std::max(b_base, ub);
            params.moe_cache_size = 0;
            measurement m_ub;
            bool ok = measure(m_ub);
            params.moe_cache_size = size_user;
            if (ok && size_user > 0) {
                // a size that is given: the ubatch has to leave the margin on every device with that cache in place
                measurement mc_ub;
                ok = measure(mc_ub) && fits(mc_ub);
            } else if (ok) {
                // the size follows the ubatch, it is checked with the cache in place below
                const int64_t room_ub = room(m_ub, n_lent > 0);
                ok = room_base - room_ub <= room_base/(n_lent > 0 ? 2 : 4);
            }
            if (ok) {
                m    = m_ub;
                lent = -1;
            } else {
                params.n_ubatch = ub_base;
                params.n_batch  = b_base;
            }
        }
        if (params.n_ubatch == ub_base) {
            // not raised: the draft ubatch stays as given
            params.speculative.draft.n_ubatch = n_ubatch_dft_user;
        }
    }
    if (lent < 0) {
        lent = measure_lent(m);
    }

    // load mode: the lookup within the graph and the fastest uploads need the host experts in pinned memory of the device (CUDA only)
    bool cuda = true;
    bool igpu = false;
    for (ggml_backend_dev_t dev : m.devs) {
        cuda = cuda && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
        igpu = igpu || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    const int64_t ram_avail = (int64_t) llama_get_memory_available();
    const int64_t ram_need  = host_model + (int64_t) (m.mem.back().context + m.mem.back().compute);
    const bool host_pinned = !params.no_host && !common_cpu_weights_file(params);
    std::string line_load = string_format("%s, kept as given", llama_load_mode_name(params.load_mode));
    if (!keep.load_mode) {
        if (cuda && host_pinned && ram_avail > 0 && ram_need + 4096*MiB <= ram_avail) {
            // without direct I/O the file stays in the page cache and the next load is fast, if the RAM holds it next to the pinned copy
            params.load_mode = 2*ram_need + 4096*MiB <= ram_avail ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_DIRECT_IO;
            line_load = string_format("%s (%" PRId64 " MiB of host weights in pinned memory, %" PRId64 " MiB of RAM available)",
                llama_load_mode_name(params.load_mode), host_model/MiB, ram_avail/MiB);
        } else {
            line_load = string_format("%s (%s)", llama_load_mode_name(params.load_mode),
                !cuda ? "pinned host experts only help the CUDA backend" :
                params.no_host ? "--no-host" :
                !host_pinned ? "the CPU-placed weights are read from the model file" :
                "the host weights + 4096 MiB do not fit in the available RAM");
        }
    }
    const bool pinned = cuda && host_pinned && (params.load_mode == LLAMA_LOAD_MODE_NONE ||
        params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    // CPU share: not chosen here, it stays 0. Whether the CPU helps with the misses depends on the machine (its RAM against the
    // link to the device, what the calls of the host cost) and is not measured here: scripts/moe-cache-tune.py measures it
    // the script is named while the cache holds less than half of the experts: with most of them cached a share only costs
    // the compute buffers that are lent to the cache hold experts during generation too
    const int64_t size_first = size_user > 0 ? (int64_t) size_user : std::min(room(m, lent > 0) - 8*MiB, host_model);
    const double  cached     = host_experts > 0 ? std::min((double) (size_first + lent)/(double) host_experts, 1.0) : 1.0;
    std::string line_share = string_format("%.2f, kept as given", (double) params.moe_cache_cpu_share);
    bool tune_hint = false;
    if (!keep.cpu_share) {
        // not on an integrated GPU: the device copies the misses within the RAM, faster than the CPU computes them
        // not with host experts that the RAM cannot hold: the CPU would read them from the file
        tune_hint  = !igpu && cached < 0.5 && (pinned || (ram_avail > 0 && ram_need <= ram_avail));
        line_share = string_format("%.2f (not measured on this machine)", (double) params.moe_cache_cpu_share);
    }

    // threads: the CPU share runs within the graph only if the threads leave 2 CPUs free
    // decode runs on --threads; --threads-batch only matters for ubatches of 2 to 8 tokens
    const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency();
    std::string line_threads = string_format("%d, batch %d (not changed)", params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    if (params.moe_cache_cpu_share > 0.0f && pinned && m.devs.size() == 1 && n_cpu > 2) {
        const int32_t limit = n_cpu - 2;
        if (params.cpuparams.n_threads > limit && keep.threads) {
            line_threads = string_format("%d, batch %d (kept as given, fewer than 2 of %d CPUs are free for a CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, n_cpu);
        } else {
            bool changed = false;
            if (params.cpuparams.n_threads > limit) {
                params.cpuparams.n_threads = limit;
                changed = true;
            }
            if (!keep.threads_batch && params.cpuparams_batch.n_threads > limit) {
                params.cpuparams_batch.n_threads = limit;
                changed = true;
            }
            line_threads = string_format("%d, batch %d (%s, 2 of %d CPUs stay free for the CPU share within the graph)",
                params.cpuparams.n_threads, params.cpuparams_batch.n_threads, changed ? "lowered" : "not changed", n_cpu);
        }
    }

    // cache size: what the devices have left, checked with the cache in place
    std::string line_size = string_format("%zu, kept as given", (size_t) (size_user/MiB));
    if (size_user == 0) {
        // size_first is 8 MiB under the room: the state of the cache on the device is not part of its size
        int64_t size = size_first;
        bool    ok   = false;
        bool    used_cache = true;
        for (int i = 0; i < 4 && size > 0 && !ok; i++) {
            params.moe_cache_size = (size_t) size;
            measurement mc;
            if (!measure(mc)) {
                break;
            }
            m_cache = mc;
            // the device that is short lowers the size by its part of the cache
            double scale = 1.0;
            int64_t cache = 0;
            for (size_t id = 0; id < mc.devs.size(); id++) {
                const int64_t cache_dev = (int64_t) mc.mem[id].context - (int64_t) m.mem[id].context;
                const int64_t deficit   = -room_dev(mc, id);
                cache += cache_dev;
                if (deficit > 0) {
                    scale = std::min(scale, cache_dev > deficit ? (double) (cache_dev - deficit)/(double) cache_dev : 0.0);
                }
            }
            used_cache = cache > 0;
            ok         = used_cache && scale == 1.0;
            if (!ok) {
                size = used_cache ? (int64_t) ((double) size*scale) - MiB : 0;
            }
        }
        if (!ok) {
            restore();
            LOG_WRN("%s: %s, nothing is changed\n", __func__,
                used_cache ? "the devices have no room for a MoE cache" : "no layer keeps all of its experts in the CPU");
            return;
        }
        params.moe_cache_size = (size_t) size;
        if (m.devs.size() == 1) {
            const auto & d = m.mem[0];
            line_size = string_format("%" PRId64 " (%" PRId64 " free - %" PRId64 " model - %" PRId64 " context - %" PRId64 " compute - %" PRId64 " margin - 72, at most the %" PRId64 " MiB of host weights)",
                size/MiB, d.free/MiB, (int64_t) d.model/MiB, (int64_t) d.context/MiB, (int64_t) m_cache.mem[0].compute/MiB, margin(0)/MiB, host_model/MiB);
        } else {
            line_size = string_format("%" PRId64 " (what %zu devices have free after the model, the context, the compute buffers and the margins)", size/MiB, m.devs.size());
        }
    }

    const bool  ub_dft_kept = params.speculative.draft.n_ubatch != n_ubatch_dft_user;
    std::string line_ubatch = string_format("%d, kept as given", params.n_ubatch);
    if (ubatch_fit) {
        int64_t compute    = 0;
        int64_t experts    = 0;
        bool    dft_shared = false;
        for (size_t i = 0; i < m_cache.devs.size(); i++) {
            compute   += (int64_t) m_cache.mem[i].compute;
            experts   += (int64_t) m_cache.mem[i].moe_borrow;
            dft_shared = dft_shared || m_cache.dft_own[i] > 0;
        }
        line_ubatch = string_format("%d%s%s (%" PRId64 " MiB of compute buffers on the devices%s%s)", params.n_ubatch,
            params.n_batch != b_base ? string_format(", with --batch-size %d", params.n_batch).c_str() : "",
            ub_dft_kept ? string_format(", the draft context keeps %d", params.speculative.draft.n_ubatch).c_str() : "", compute/MiB,
            dft_shared ? ", shared with the draft context" : "",
            experts > 0 ? string_format(", the cache keeps %" PRId64 " MiB of experts in them during generation", experts/MiB).c_str() : "");
    }

    LOG_INF("%s: MoE cache arguments, %" PRId64 " MiB of %s in the CPU:\n", __func__, host_experts/MiB, placement_user ? "weights" : "experts");
    LOG_INF("%s:   experts in the CPU     : %s\n", __func__, line_placement.c_str());
    LOG_INF("%s:   --ubatch-size          : %s\n", __func__, line_ubatch.c_str());
    LOG_INF("%s:   --load-mode            : %s\n", __func__, line_load.c_str());
    LOG_INF("%s:   --moe-cache-cpu-share  : %s\n", __func__, line_share.c_str());
    LOG_INF("%s:   --threads              : %s\n", __func__, line_threads.c_str());
    LOG_INF("%s:   --moe-cache-mib        : %s\n", __func__, line_size.c_str());
    LOG_INF("%s: same as: %s--moe-cache-mib %zu --moe-cache-cpu-share %.2f -lm %s -t %d -tb %d -ub %d%s%s\n", __func__, placement_user ? "" : "-cmoe ",
        (size_t) (params.moe_cache_size/MiB), (double) params.moe_cache_cpu_share, llama_load_mode_name(params.load_mode),
        params.cpuparams.n_threads, params.cpuparams_batch.n_threads, params.n_ubatch,
        params.n_batch != n_batch_user ? string_format(" -b %d", params.n_batch).c_str() : "",
        ub_dft_kept ? string_format(" --spec-draft-n-ubatch %d", params.speculative.draft.n_ubatch).c_str() : "");
    if (tune_hint) {
        const double part = host_experts > 0 ? (double) ((int64_t) params.moe_cache_size + std::max<int64_t>(lent, 0))/(double) host_experts : 1.0;
        LOG_INF("%s: the cache holds %.0f%% of the %s in the CPU: --moe-cache-cpu-share may be faster on this machine, "
                "scripts/moe-cache-tune.py measures it (see docs/moe-cache.md)\n",
                __func__, 100.0*std::min(part, 1.0), placement_user ? "weights" : "experts");
    }
}

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams) {
    if (!params.fit_params) {
        return;
    }

    COM_TRC("%s", "fitting params to device memory ...\n");
    COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");

    // the draft context is created from the same base params and follows the main context, fit both together
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    common_params params_dft = common_base_params_to_speculative(params);

    auto mparams_dft = common_model_params_to_llama(params_dft);
    auto cparams_dft = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_dft.n_rs_seq = 0;

    const common_fit_extra_model extra = {
        /*.paths_model    =*/ params_dft.model.get_paths(),
        /*.mparams        =*/ &mparams_dft,
        /*.cparams        =*/ &cparams_dft,
        /*.shares_model   =*/ !has_draft, // an MTP context runs on the weights of the main model
        /*.shares_compute =*/ params.speculative.draft.ctx_paired,
    };

    common_fit_params(params.model.get_paths(), &mparams, &cparams,
        params.tensor_split,
        params.tensor_buft_overrides.data(),
        params.fit_params_target.data(),
        params.fit_params_min_ctx,
        params.fit_params_seq,
        has_draft || spec_mtp ? &extra : nullptr,
        params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR);
}

// a /proc/meminfo field in bytes, 0 when absent
static size_t common_meminfo_bytes(const char * field) {
    size_t kib = 0;
    if (FILE * f = std::fopen("/proc/meminfo", "r")) {
        const size_t n = strlen(field);
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (strncmp(line, field, n) == 0 && line[n] == ':') {
                std::sscanf(line + n + 1, "%zu", &kib);
                break;
            }
        }
        std::fclose(f);
    }
    return kib << 10;
}

size_t common_mem_cma_free() {
    return common_meminfo_bytes("CmaFree");
}

// [mem-plan] the memory in use on every device but the CPU (total less free, per device), in bytes
int64_t common_mem_device_used() {
    int64_t used = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(d, &fr, &tot);
        used += (int64_t) tot - (int64_t) fr;
    }
    return used;
}

// [mem] the CUDA/HIP backend's own counters: the bytes its runtime-alloc sites hold and the bytes its device
// pools keep cached. Weak symbols: a CPU-only build links neither and reads 0, and a build that loads its
// backends as plugins falls back to dlsym(RTLD_DEFAULT)
#if defined(__GNUC__) || defined(__clang__)
#include <dlfcn.h>
extern "C" int64_t ggml_cuda_runtime_bytes(void) __attribute__((weak));
extern "C" int64_t ggml_cuda_pool_bytes(void) __attribute__((weak));
extern "C" void    ggml_cuda_graph_map_stats(int64_t *, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *) __attribute__((weak));
extern "C" void    ggml_cuda_graph_map_captured(int64_t *, int64_t *) __attribute__((weak));
extern "C" int64_t ggml_cuda_graph_map_dropped(void) __attribute__((weak));
#endif

int64_t common_mem_device_runtime_bytes() {
#if defined(__GNUC__) || defined(__clang__)
    if (ggml_cuda_runtime_bytes != nullptr) {
        return ggml_cuda_runtime_bytes();
    }
    if (auto fn = (int64_t (*)(void)) dlsym(RTLD_DEFAULT, "ggml_cuda_runtime_bytes")) {
        return fn();
    }
#endif
    return 0;
}

int64_t common_mem_device_pool_bytes() {
#if defined(__GNUC__) || defined(__clang__)
    if (ggml_cuda_pool_bytes != nullptr) {
        return ggml_cuda_pool_bytes();
    }
    if (auto fn = (int64_t (*)(void)) dlsym(RTLD_DEFAULT, "ggml_cuda_pool_bytes")) {
        return fn();
    }
#endif
    return 0;
}

bool common_mem_graph_map_stats(common_graph_map_stats & out) {
    out = common_graph_map_stats();
#if defined(__GNUC__) || defined(__clang__)
    void (*fn)(int64_t *, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *) = nullptr;
    if (ggml_cuda_graph_map_stats != nullptr) {
        fn = ggml_cuda_graph_map_stats;
    } else {
        fn = (decltype(fn)) dlsym(RTLD_DEFAULT, "ggml_cuda_graph_map_stats");
    }
    if (fn != nullptr) {
        fn(&out.entries, &out.entries_peak, &out.cap_entries, &out.bytes, &out.bytes_peak, &out.cap_bytes);
        void (*cap)(int64_t *, int64_t *) = ggml_cuda_graph_map_captured;
        if (cap == nullptr) {
            cap = (decltype(cap)) dlsym(RTLD_DEFAULT, "ggml_cuda_graph_map_captured");
        }
        if (cap != nullptr) {
            cap(&out.captured, &out.captured_peak);
        }
        int64_t (*dropped)(void) = ggml_cuda_graph_map_dropped;
        if (dropped == nullptr) {
            dropped = (decltype(dropped)) dlsym(RTLD_DEFAULT, "ggml_cuda_graph_map_dropped");
        }
        if (dropped != nullptr) {
            out.dropped = dropped();
        }
        return true;
    }
#endif
    return false;
}

// [mem-plan] MemAvailable less CmaFree in bytes now, 0 when it cannot be read: MemAvailable counts free CMA pages,
// which only movable allocations can take
size_t common_mem_available() {
    const size_t avail = common_meminfo_bytes("MemAvailable");
    const size_t cma   = common_mem_cma_free();
    return avail > cma ? avail - cma : 0;
}

// [mem-plan] the warm-up's measurements, kept beside the checkpoints (--slot-save-path) or under --mem-plan-measured for
// the next plan of the same shape: the plan runs before the context exists and cannot measure touched pages or device
// pools itself
std::string common_mem_plan_measured_path(const common_params & params) {
    if (!params.mem_plan_measured.empty()) {
        return params.mem_plan_measured;
    }
    return params.slot_save_path.empty() ? std::string() : params.slot_save_path + "/mem-plan-measured.txt";
}

static std::string common_mem_plan_key(const common_params & params) {
    const char * gw = getenv("LLAMA_GRAPH_WIDTH_CACHE_MAX");
    const char * gm = getenv("GGML_CUDA_GRAPH_MAX");
    std::string devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs += std::string(ggml_backend_dev_description(d)) + ";";
        }
    }
    return string_format("model=%s ub=%d b=%d seqs=%d per_slot=%d n_max=%d ngl=%d graphs=%s map=%s devs=%s",
        params.model.path.c_str(), params.n_ubatch, params.n_batch, params.n_seq_max_eff(), params.kv_unified_per_slot,
        common_speculative_n_max(&params.speculative), params.n_gpu_layers, gw ? gw : "-", gm ? gm : "-", devs.c_str());
}

static bool common_mem_plan_measured_read(const common_params & params, common_mem_plan_measured & out, bool quiet) {
    const std::string path = common_mem_plan_measured_path(params);
    if (path.empty()) {
        return false;
    }
    std::ifstream f(path);
    std::string line, key;
    common_mem_plan_measured m;
    while (std::getline(f, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        try {
            if (k == "key") {
                key = v;
            } else if (k == "kept_graph_host") {
                m.kept_graph_host = std::stoll(v);
            } else if (k == "dev_warm") {
                m.dev_warm = std::stoll(v);
            } else if (k == "dev_pools") {
                m.dev_pools = std::stoll(v);
            } else if (k == "dev_graph") {
                m.dev_graph = std::stoll(v);
            } else if (k == "dev_graph_dft") {
                m.dev_graph_dft = std::stoll(v);
            } else if (k == "dev_graphs") {
                m.dev_graphs = std::stoi(v);
            } else if (k == "dev_graphs_tgt") {
                m.dev_graphs_tgt = std::stoi(v);
            } else if (k == "dev_graphs_dft") {
                m.dev_graphs_dft = std::stoi(v);
            } else if (k == "dev_graphs_captured") {
                m.dev_graphs_captured = std::stoi(v);
            } else if (k == "arena_peak") {
                m.arena_peak = std::stoll(v);
            } else if (k == "ckpt_tier") {
                m.ckpt_tier = std::stoi(v);
            } else if (k == "dev_snap") {
                m.dev_snap = std::stoll(v);
            }
        } catch (const std::exception &) {
            if (!quiet) {
                COM_WRN("[mem-plan] %s has a bad %s line, not used\n", path.c_str(), k.c_str());
            }
            return false;
        }
    }
    if (key.empty()) {
        return false;
    }
    if (key != common_mem_plan_key(params)) {
        if (!quiet) {
            COM_INF("[mem-plan] %s was measured for another shape, not used\n", path.c_str());
        }
        return false;
    }
    // [ckpt-tier] a peak measured while every checkpoint state stayed resident does not size the arena a tiered run
    // holds: the arena is sized from the cap this start configured, and the first tiered run measures its own peak
    if (m.ckpt_tier != (params.cache_ckpt_tier ? 1 : 0)) {
        m.arena_peak = -1;
    }
    out = m;
    return true;
}

bool common_mem_plan_measured_read(const common_params & params, common_mem_plan_measured & out) {
    return common_mem_plan_measured_read(params, out, false);
}

void common_mem_plan_measured_write(const common_params & params, const common_mem_plan_measured & m) {
    const std::string path = common_mem_plan_measured_path(params);
    if (path.empty()) {
        return;
    }
    // what this warm-up could not measure stays what the last one did: a start whose host pages were trimmed
    // while it warmed must not erase a good figure. The state arena peak and the snapshot planes are high-water
    // marks across runs: a short run that used little of either must not shrink the size the next start is built from
    common_mem_plan_measured keep, out = m;
    out.ckpt_tier = params.cache_ckpt_tier ? 1 : 0;
    if (common_mem_plan_measured_read(params, keep, true)) {
        if (out.kept_graph_host <= 0) {
            out.kept_graph_host = keep.kept_graph_host;
        }
        if (out.dev_pools < 0) {
            out.dev_pools = keep.dev_pools;
        }
        if (out.dev_graph <= 0) {
            out.dev_graph = keep.dev_graph;
        }
        if (out.dev_graph_dft <= 0) {
            out.dev_graph_dft = keep.dev_graph_dft;
        }
        if (out.dev_graphs_tgt <= 0) {
            out.dev_graphs_tgt = keep.dev_graphs_tgt;
        }
        if (out.dev_graphs_dft <= 0) {
            out.dev_graphs_dft = keep.dev_graphs_dft;
        }
        if (out.dev_warm < 0) {
            out.dev_warm = keep.dev_warm;
        }
        if (out.arena_peak <= 0) {
            out.arena_peak = keep.arena_peak;
        } else if (keep.ckpt_tier == out.ckpt_tier && keep.arena_peak > out.arena_peak) {
            out.arena_peak = keep.arena_peak;
        }
        if (out.dev_snap < 0) {
            out.dev_snap = keep.dev_snap;
        } else if (keep.dev_snap > out.dev_snap) {
            out.dev_snap = keep.dev_snap;
        }
        if (out.dev_graphs_captured < keep.dev_graphs_captured) {
            out.dev_graphs_captured = keep.dev_graphs_captured;
        }
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        f << "key=" << common_mem_plan_key(params) << "\n";
        f << "kept_graph_host=" << out.kept_graph_host << "\n";
        f << "dev_warm=" << out.dev_warm << "\n";
        f << "dev_pools=" << out.dev_pools << "\n";
        f << "dev_graph=" << out.dev_graph << "\n";
        f << "dev_graph_dft=" << out.dev_graph_dft << "\n";
        f << "dev_graphs=" << out.dev_graphs << "\n";
        f << "dev_graphs_tgt=" << out.dev_graphs_tgt << "\n";
        f << "dev_graphs_dft=" << out.dev_graphs_dft << "\n";
        f << "dev_graphs_captured=" << out.dev_graphs_captured << "\n";
        f << "arena_peak=" << out.arena_peak << "\n";
        f << "ckpt_tier=" << (params.cache_ckpt_tier ? 1 : 0) << "\n";
        f << "dev_snap=" << out.dev_snap << "\n";
        if (!f) {
            COM_WRN("[mem-plan] cannot write %s\n", tmp.c_str());
            return;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        COM_WRN("[mem-plan] cannot write %s: %s\n", path.c_str(), ec.message().c_str());
    }
}

int64_t common_mem_plan_graph_map_bytes(int64_t per_graph_bytes, int32_t measured_count, int64_t map_max) {
    if (per_graph_bytes <= 0 || map_max <= 0) {
        return 0;   // an uncapped map is not priced
    }
    const int64_t count = measured_count > 0 ? std::min<int64_t>(measured_count, map_max) : map_max;
    return per_graph_bytes * count;
}

// [mem-plan] what a context of n_ctx cells costs beside the weights, measured without allocating: context and compute
// buffers per device and on the host, the MTP or draft context included. A draft model's weights load after the
// context, so they are reported apart as `dft_model`
struct common_mem_plan_cost {
    std::vector<ggml_backend_dev_t> devs;
    std::vector<int64_t>            dev;      // per device: context + compute
    int64_t                         host = 0; // context + compute in host buffers
    int64_t                         dft_model = 0;
    int64_t                         host_struct = 0; // the memory modules' own heap (the cells' bookkeeping), target and draft
    // the graphs each context keeps by shape: the target first, then the draft or MTP context
    struct graphs {
        const char * name;
        uint32_t     keep_n;
        bool         capped;
        size_t       meta;
        uint32_t     nodes;
    };
    std::vector<graphs> ctx_graphs;
};

static bool common_mem_plan_measure(common_params & params, uint32_t n_ctx, common_mem_plan_cost & out) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    try {
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        cparams.n_ctx = n_ctx;
        uint32_t n_gpu_layers = 0, n_skip = 0, n_ctx_train = 0, n_expert = 0;
        common_fit_loaded loaded_main;
        common_fit_loaded * keep_main = (has_draft || spec_mtp) && params.speculative.draft.ctx_paired ? &loaded_main : nullptr;
        const auto mem = common_get_device_memory_data(params.model.get_paths(), &mparams, &cparams, out.devs,
            n_gpu_layers, n_skip, n_ctx_train, n_expert, keep_main, log_level);
        out.dev.assign(out.devs.size(), 0);
        std::vector<int64_t> compute(out.devs.size(), 0);
        for (size_t i = 0; i < out.devs.size(); i++) {
            out.dev[i] = (int64_t) mem[i].context;
            compute[i] = (int64_t) mem[i].compute;
        }
        out.host = (int64_t) (mem.back().context + mem.back().compute);
        out.host_struct = (int64_t) mem.back().host_struct;
        out.ctx_graphs.push_back({ "target", mem.back().graph_keep_n, mem.back().graph_keep_capped,
                                   mem.back().graph_meta, mem.back().graph_nodes });
        if (has_draft || spec_mtp) {
            common_params params_dft = common_base_params_to_speculative(params);
            auto mparams_dft = common_model_params_to_llama(params_dft);
            auto cparams_dft = common_context_params_to_llama(params_dft);
            if (spec_mtp) {
                cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            }
            cparams_dft.n_rs_seq  = 0;
            cparams_dft.n_ctx     = n_ctx;
            cparams_dft.ctx_other = loaded_main.ctx.get();
            std::vector<ggml_backend_dev_t> devs_dft;
            uint32_t n_expert_dft = 0;
            const auto mem_dft = common_get_device_memory_data(params_dft.model.get_paths(), &mparams_dft, &cparams_dft,
                devs_dft, n_gpu_layers, n_skip, n_ctx_train, n_expert_dft, nullptr, log_level);
            const bool shared = params.speculative.draft.ctx_paired && devs_dft == out.devs &&
                mem.back().compute_shareable && mem_dft.back().compute_shareable;
            for (size_t j = 0; j < devs_dft.size(); j++) {
                for (size_t i = 0; i < out.devs.size(); i++) {
                    if (devs_dft[j] == out.devs[i]) {
                        out.dev[i] += (int64_t) mem_dft[j].context;
                        compute[i]  = shared ? std::max(compute[i], (int64_t) mem_dft[j].compute)
                                             : compute[i] + (int64_t) mem_dft[j].compute;
                        out.dft_model += has_draft ? (int64_t) mem_dft[j].model : 0;
                    }
                }
            }
            // a shared compute buffer is counted once, by the target: the draft's host compute lives in it
            out.host      += (int64_t) mem_dft.back().context + (shared ? 0 : (int64_t) mem_dft.back().compute);
            out.host_struct += (int64_t) mem_dft.back().host_struct;
            out.ctx_graphs.push_back({ spec_mtp ? "mtp" : "draft", mem_dft.back().graph_keep_n,
                                       mem_dft.back().graph_keep_capped, mem_dft.back().graph_meta,
                                       mem_dft.back().graph_nodes });
            out.dft_model += has_draft ? (int64_t) (mem_dft.back().model - mem_dft.back().model_lazy) : 0;
        }
        for (size_t i = 0; i < out.devs.size(); i++) {
            out.dev[i] += compute[i];
        }
    } catch (const std::exception & e) {
        COM_ERR("[mem-plan] the dry run at %u cells failed: %s\n", n_ctx, e.what());
        return false;
    }
    return true;
}

static int64_t common_mem_plan_env(const char * name, int64_t def) {
    const char * v = getenv(name);
    return v ? (int64_t) strtoll(v, nullptr, 10) : def;
}

// the devices whose backend captures graphs into a per-context map (GGML_CUDA_GRAPH_MAX)
static bool common_mem_plan_graph_map_dev(ggml_backend_dev_t dev) {
    const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    return getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr && reg != nullptr &&
        (!strcmp(reg, "CUDA") || !strcmp(reg, "ROCm") || !strcmp(reg, "MUSA") || !strcmp(reg, "HGGC"));
}

// [mem-plan] -c from memory, after the weights are in: what is available less the margin, the context's fixed cost and
// the server's capped buffers, divided by what one cell costs, measured by two dry runs. On an integrated GPU the device
// buffers are RAM too. False refuses the start: the plan does not hold the fixed seats at the per-slot cap
static bool common_mem_plan_apply(common_params & params, llama_context_params & cparams, const llama_model * model) {
    constexpr double MiB  = 1024.0 * 1024.0;
    constexpr int64_t STEP = 4096;
    const int64_t avail   = (int64_t) common_mem_available();
    const int64_t cma     = (int64_t) common_mem_cma_free();
    if (params.fit_params) {
        COM_WRN("%s", "[mem-plan] --fit is on: it runs against the -c ceiling before the plan and can move weights to "
                "the host; use --fit off with --mem-plan\n");
    }
    common_mem_plan_measured meas;
    const bool have_meas = common_mem_plan_measured_read(params, meas);
    if (!have_meas) {
        const std::string where = common_mem_plan_measured_path(params);
        if (where.empty()) {
            COM_WRN("%s", "[mem-plan] nowhere to keep a warm-up's measurements (--slot-save-path or --mem-plan-measured): "
                    "the kept graphs and the device pools are estimated at every start\n");
        } else {
            COM_INF("[mem-plan] no measurements from a warm-up yet (%s): the kept graphs and the device pools are estimated\n",
                    where.c_str());
        }
    }
    const int64_t margin  = (int64_t) params.mem_plan_margin_mib << 20;
    if (margin == 0) {
        COM_WRN("%s", "[mem-plan] no margin: the pool takes everything available after the fixed buffers\n");
    }
    const uint32_t per_slot = cparams.n_ctx_seq_max;
    const uint32_t c1 = (uint32_t) GGML_PAD(std::max<uint32_t>(per_slot, 16384), STEP);
    const uint32_t c2 = c1 + 65536;

    common_mem_plan_cost m1, m2;
    if (!common_mem_plan_measure(params, c1, m1) || !common_mem_plan_measure(params, c2, m2)) {
        return false;
    }
    const size_t nd = m1.devs.size();
    std::vector<double> dev_pc(nd), dev_fx(nd);
    for (size_t i = 0; i < nd; i++) {
        dev_pc[i] = (double) (m2.dev[i] - m1.dev[i]) / (c2 - c1);
        dev_fx[i] = m1.dev[i] - dev_pc[i] * c1;
    }
    const double host_pc = (double) (m2.host - m1.host) / (c2 - c1);
    const double host_fx = m1.host - host_pc * c1;
    // the cells' bookkeeping on the host (a few hundred bytes per cell): the dry runs made the memory modules with
    // the cells they were given, so their heap is measured like the buffers, and only a positive slope is a cell's cost
    const double struct_pc = (double) (m2.host_struct - m1.host_struct) / (c2 - c1);
    const double struct_fx = (double) m1.host_struct - struct_pc * c1;
    // the device memory the runtime-alloc sites hold after the warm-up (pools and scratches), when measured, else 512 MiB
    const bool pools_meas = params.mem_plan_pools_mib < 0 && nd > 0 && have_meas && meas.dev_pools >= 0;
    const int64_t pools  = params.mem_plan_pools_mib >= 0 ? (int64_t) params.mem_plan_pools_mib << 20
                         : pools_meas ? meas.dev_pools : (nd > 0 ? (int64_t) 512 << 20 : 0);
    const int64_t srv_host = params.mem_plan_host_fixed;
    const int64_t srv_dev  = params.mem_plan_dev_fixed;
    // the in-pass checkpoint snapshot planes: lazy, so a run holds the columns its decodes asked for and a warm-up
    // that asked for none holds none. Measured after the last run; unmeasured is priced at none, as it was before
    const bool    snap_meas = have_meas && meas.dev_snap >= 0;
    const int64_t snap      = snap_meas ? meas.dev_snap : 0;

    // the graphs each context keeps by shape, at the cap: a meta buffer and a scheduler each, on the host. Their
    // device compute is the shared compute buffers, which the dry runs count
    constexpr int64_t KEPT_SCHED_PER_NODE = 512;
    int64_t kept_host = 0;
    std::string kept_desc;
    for (const auto & g : m1.ctx_graphs) {
        if (g.keep_n == 0) {
            continue;
        }
        // the warm-up measures the touched pages of the target's kept graphs; the others scale by their nodes
        const uint32_t tgt_nodes_k = m1.ctx_graphs.front().nodes;
        const bool meas_k = params.mem_plan_kept_graph_mib < 0 && have_meas && meas.kept_graph_host > 0;
        const int64_t per = params.mem_plan_kept_graph_mib >= 0 ? (int64_t) params.mem_plan_kept_graph_mib << 20
                          : meas_k ? (int64_t) (meas.kept_graph_host * std::min(1.0, tgt_nodes_k > 0 ? (double) g.nodes / tgt_nodes_k : 1.0))
                          : (int64_t) g.meta + KEPT_SCHED_PER_NODE * g.nodes;
        kept_host += per * g.keep_n;
        kept_desc += string_format("%s%s %u x %.1f MiB%s%s", kept_desc.empty() ? "" : ", ", g.name, g.keep_n,
            per / MiB, meas_k ? " measured" : "", g.capped ? "" : " (uncapped: every key of one sequence set)");
        if (&g == &m1.ctx_graphs.front()) {
            params.mem_plan_kept_graph = per;
        }
    }

    // the device graph map: each context's captured graphs, priced at the count the warm-up measured and the bytes
    // one captured graph of it holds, never above GGML_CUDA_GRAPH_MAX; the node property spares each map keeps on
    // the host. The runtime pools are a line of their own (pools above), off the backend's own counter, so a graph
    // is counted here whatever the warm-up ran it for
    const int64_t map_max   = common_mem_plan_env("GGML_CUDA_GRAPH_MAX", 64);
    // the default matches ggml_graph_cache_limits_env(): the spares are a reuse cache of small node property
    // vectors, and the plan prices every map's at this cap
    const int64_t map_spare = common_mem_plan_env("GGML_CUDA_GRAPH_SPARE_MB", 8) << 20;
    const bool    map_meas  = params.mem_plan_graph_map_mib < 0 && have_meas && meas.dev_graph > 0;
    const int64_t map_per   = params.mem_plan_graph_map_mib >= 0 ? (int64_t) params.mem_plan_graph_map_mib << 20
                            : map_meas ? meas.dev_graph : (int64_t) 11 << 20;
    const uint32_t tgt_nodes = m1.ctx_graphs.empty() ? 0 : m1.ctx_graphs.front().nodes;
    std::vector<int64_t> map_dev(nd, 0);
    int64_t map_host = 0;
    std::string map_desc;
    for (size_t i = 0; i < nd; i++) {
        if (!common_mem_plan_graph_map_dev(m1.devs[i])) {
            continue;
        }
        const bool first = map_desc.empty();
        for (size_t gi = 0; gi < m1.ctx_graphs.size(); gi++) {
            const auto & g = m1.ctx_graphs[gi];
            const bool tgt_ctx = gi == 0;
            const double scale = tgt_nodes > 0 ? (double) g.nodes / tgt_nodes : 1.0;
            // per-graph bytes: the warm-up's measurement of that context's captured graph, else the target's scaled
            int64_t per;
            if (params.mem_plan_graph_map_mib >= 0) {
                per = map_per;
            } else if (map_meas && !tgt_ctx && meas.dev_graph_dft > 0) {
                per = meas.dev_graph_dft;
            } else if (map_meas) {
                per = (int64_t) (map_per * std::min(1.0, scale));
            } else {
                per = map_per;
            }
            // the map holds at most GGML_CUDA_GRAPH_MAX graphs a context. The count is the captured graphs the maps
            // held in the last run (a high-water mark: the warm-up alone only captures the shapes it runs), else the
            // shapes the warm-up captured
            const int32_t meas_warm = tgt_ctx ? meas.dev_graphs_tgt : meas.dev_graphs_dft;
            const bool    from_cap  = meas.dev_graphs_captured > 0;
            const int32_t meas_n    = from_cap ? meas.dev_graphs_captured : meas_warm;
            const bool    have_n    = map_meas && meas_n > 0 && map_max > 0;
            const int64_t count     = have_n ? std::min<int64_t>(meas_n, map_max) : map_max;
            map_dev[i] += common_mem_plan_graph_map_bytes(per, have_n ? meas_n : 0, map_max);
            map_host   += map_spare;
            if (first) {
                map_desc += string_format("%s%s %lld x %.1f MiB%s", map_desc.empty() ? "" : ", ", g.name,
                    (long long) count, per / MiB,
                    map_meas ? (have_n ? (from_cap ? " measured, captured" : " measured") : " measured graph") : "");
            }
        }
    }
    params.mem_plan_graph_map = map_desc.empty() ? 0 : map_per;
    if (map_max <= 0 && !map_desc.empty()) {
        COM_WRN("%s", "[mem-plan] GGML_CUDA_GRAPH_MAX=0 leaves the device graph map uncapped: it is not counted\n");
    }

    // the PLE row prefetch: queued jobs and spares, each up to one announce of n_batch + 16 positions
    const int64_t ple = model != nullptr ? (int64_t) llama_model_ple_prefetch_bytes_max(model, params.n_batch + 16) : 0;
    // what the request path grows into after the load: the glibc arenas of the HTTP and worker threads (each keeps its
    // high-water mark), their stacks, and the per-request buffers no cap names. The audit line's (lowest - floor) is
    // this figure measured; --mem-plan-heap-mib sets it. The disk index is a line of its own inside this figure
    const int64_t heap_mib = (int64_t) std::max(0, params.mem_plan_heap_mib) << 20;
    const int64_t index    = std::max<int64_t>(0, params.mem_plan_index_bytes);
    const int64_t heap     = std::max<int64_t>(0, heap_mib - index);

    // the RAM: every host buffer, and on an integrated GPU every device buffer too
    double ram_pc = host_pc + std::max(0.0, struct_pc);
    double ram_fx = host_fx + std::max(0.0, struct_fx) + srv_host + m1.dft_model + kept_host + map_host + ple + heap + index;
    for (size_t i = 0; i < nd; i++) {
        if (ggml_backend_dev_type(m1.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            ram_pc += dev_pc[i];
            ram_fx += dev_fx[i] + pools + srv_dev + map_dev[i] + snap;
        }
    }
    if (nd == 0) {
        ram_fx += srv_dev + snap;
    }
    int64_t cells = ram_pc > 0 ? (int64_t) ((avail - margin - ram_fx) / ram_pc) : INT64_MAX;
    const char * bound = "memory available";

    // each device: its free memory (GTT on an integrated GPU) less 1 GiB
    std::vector<int64_t> dev_free(nd), dev_total(nd), dev_cells(nd, INT64_MAX);
    for (size_t i = 0; i < nd; i++) {
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(m1.devs[i], &fr, &tot);
        dev_free[i]  = (int64_t) fr;
        dev_total[i] = (int64_t) tot;
        if (dev_pc[i] > 0 && fr > 0) {
            dev_cells[i] = (int64_t) ((dev_free[i] - (1ll << 30) - dev_fx[i] - pools - srv_dev - map_dev[i] - snap) / dev_pc[i]);
            if (dev_cells[i] < cells) {
                cells = dev_cells[i];
                bound = "device memory";
            }
        }
    }
    if (params.n_ctx > 0 && cells > (int64_t) params.n_ctx) {
        cells = params.n_ctx;
        bound = "-c (a ceiling)";
    }
    cells = std::max<int64_t>(0, cells) / STEP * STEP;
    // every fixed seat holds a conversation at the per-slot cap
    const int64_t floor_cells = std::max<int64_t>((int64_t) per_slot * std::max(1, params.n_parallel), STEP);
    const bool ok = cells >= floor_cells;

    std::string b;
    b += string_format("[mem-plan] MemAvailable after the weights and the fixed buffers: %10.1f MiB (CmaFree %.1f MiB "
        "left out)\n", avail / MiB, cma / MiB);
    b += string_format("[mem-plan]  - margin (--mem-plan-margin-mib)                  %10.1f MiB\n", margin / MiB);
    b += string_format("[mem-plan]  - context, fixed, host (compute, outputs)         %10.1f MiB\n", host_fx / MiB);
    if (std::max(0.0, struct_fx) + std::max(0.0, struct_pc) * cells > 0) {
        b += string_format("[mem-plan]  - KV cells' bookkeeping, host                   %10.1f MiB (%.0f B per cell, %.0f fixed)\n",
            (std::max(0.0, struct_fx) + std::max(0.0, struct_pc) * cells) / MiB, std::max(0.0, struct_pc), std::max(0.0, struct_fx) / MiB);
    }
    for (size_t i = 0; i < nd; i++) {
        b += string_format("[mem-plan]  - context, fixed, %-8s (%s) %10.1f MiB%s\n", ggml_backend_dev_name(m1.devs[i]),
            ggml_backend_dev_type(m1.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? "RAM " : "own ", dev_fx[i] / MiB,
            ggml_backend_dev_type(m1.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? "" : " (not RAM)");
    }
    b += string_format("[mem-plan]  - device runtime pools (scratches, graph scratches) %8.1f MiB%s\n", pools / MiB,
        pools_meas ? string_format(" (measured at the last warm-up: %d graphs captured)", meas.dev_graphs).c_str() : "");
    if (snap > 0) {
        b += string_format("[mem-plan]  - checkpoint snapshot planes                    %10.1f MiB (measured after the last run)\n",
            snap / MiB);
    }
    b += string_format("[mem-plan]  - server buffers made after the context (host)  %10.1f MiB\n", srv_host / MiB);
    b += string_format("[mem-plan]  - server buffers made after the context (device)%10.1f MiB\n", srv_dev / MiB);
    if (m1.dft_model > 0) {
        b += string_format("[mem-plan]  - draft model weights                          %10.1f MiB\n", m1.dft_model / MiB);
    }
    b += string_format("[mem-plan]  - kept graphs, host                            %10.1f MiB%s%s%s\n", kept_host / MiB,
        kept_desc.empty() ? " (none kept: LLAMA_GRAPH_WIDTH_CACHE off)" : " (", kept_desc.c_str(),
        kept_desc.empty() ? "" : ", --mem-plan-kept-graph-mib)");
    for (size_t i = 0; i < nd; i++) {
        if (map_dev[i] > 0) {
            b += string_format("[mem-plan]  - device graph map, %-8s (%s)          %10.1f MiB (%s, GGML_CUDA_GRAPH_MAX, "
                "--mem-plan-graph-map-mib)\n", ggml_backend_dev_name(m1.devs[i]),
                ggml_backend_dev_type(m1.devs[i]) == GGML_BACKEND_DEVICE_TYPE_IGPU ? "RAM " : "own ", map_dev[i] / MiB,
                map_desc.c_str());
        }
    }
    if (map_host > 0) {
        b += string_format("[mem-plan]  - device graph map, host spares                %10.1f MiB (GGML_CUDA_GRAPH_SPARE_MB per map)\n",
            map_host / MiB);
    }
    if (ple > 0) {
        b += string_format("[mem-plan]  - PLE row prefetch                             %10.1f MiB (jobs and spares capped in bytes)\n",
            ple / MiB);
    }
    if (index > 0) {
        b += string_format("[mem-plan]  - disk index (%lld views x %lld B)            %10.1f MiB (--cache-tier-index-entries; "
            "count x fixed entry)\n", (long long) params.mem_plan_index_entries,
            (long long) params.mem_plan_index_entry_bytes, index / MiB);
    }
    if (heap > 0) {
        b += string_format("[mem-plan]  - request path growth (arenas, stacks)      %10.1f MiB (--mem-plan-heap-mib; the audit's "
            "lowest less the floor, measured)\n", heap / MiB);
    }
    b += string_format("[mem-plan] per cell: %.0f B host", host_pc);
    for (size_t i = 0; i < nd; i++) {
        b += string_format(" + %.0f B %s", dev_pc[i], ggml_backend_dev_name(m1.devs[i]));
    }
    b += string_format(" = %.0f B of RAM, %.0f cells per GiB (dry runs at %u and %u cells)\n", ram_pc,
        ram_pc > 0 ? (1024.0 * MiB) / ram_pc : 0.0, c1, c2);
    for (size_t i = 0; i < nd; i++) {
        b += string_format("[mem-plan] %s: %.1f of %.1f MiB free, room for %lld cells\n", ggml_backend_dev_name(m1.devs[i]),
            dev_free[i] / MiB, dev_total[i] / MiB, (long long) dev_cells[i]);
    }
    b += string_format("[mem-plan] -c %lld (%s bound, steps of %lld), floor %lld (the fixed seats at the per-slot cap): %s\n",
        (long long) cells, bound, (long long) STEP, (long long) floor_cells, ok ? "fits" : "REFUSED");
    if (ok) {
        COM_INF("%s", b.c_str());
    } else {
        COM_ERR("%s", b.c_str());
        return false;
    }
    params.n_ctx  = (int32_t) cells;
    cparams.n_ctx = (uint32_t) cells;
    params.mem_plan_floor = (int64_t) (avail - ram_fx - ram_pc * (double) cells);
    COM_INF("[mem-plan] predicted MemAvailable floor: %.1f MiB (the margin, and what the steps and the bound leave)\n",
        params.mem_plan_floor / MiB);
    return true;
}

common_init_result::common_init_result(common_params & params, bool model_only) :
    pimpl(new impl{}) {
    common_moe_cache_fit(params);

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    common_fit_apply(params, mparams, cparams);

    llama_model * model = common_model_load(params.model.get_paths(), mparams);
    if (model == NULL) {
        return;
    }

    pimpl->model.reset(model);

    if (model_only) {
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF ||
        decision_type == COMMON_DECISION_TYPE_CLEF_OMNI ||
        decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 ||
        decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        const auto pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;

        params.embedding    = true;
        params.pooling_type = pooling_type;

        cparams.embeddings            = true;
        cparams.pooling_type          = pooling_type;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    // 0 is n_batch
    if ((decision_type == COMMON_DECISION_TYPE_LFM3_D1 || decision_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) && cparams.n_outputs_max != 0) {
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, (uint32_t) COMMON_DECISION_LFM3_D1_MAX_OUTPUTS);
    }

    if (llama_model_classifier_free_guidance(model)) {
        params.kv_unified   = true;
        cparams.kv_unified  = true;
        cparams.n_seq_max  *= 2;
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
        pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
        pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
    }

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    if (params.mem_plan && !common_mem_plan_apply(params, cparams, model)) {
        COM_ERR("%s", "[mem-plan] the plan does not fit: refusing to start\n");
        return;
    }

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return;
    }

    pimpl->context.reset(lctx);

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        llama_sampler_reset(common_sampler_get(pimpl->samplers[i].get()));
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

// only for warmup and probe decodes, fill zeros as dummy input
static void common_batch_set_zero_state(common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
    zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
    for (int32_t i = 0; i < batch.size(); ++i) {
        batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
    }
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only) {
    common_init_result_ptr res(new common_init_result(params, model_only));

    llama_model * model = res->model();
    if (model == NULL) {
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model));
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                params.control_vector_layer_start,
                params.control_vector_layer_end);
        if (err) {
            return res;
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        // [mem-plan] what the warm-up makes the devices allocate is the pools (scratch, work spaces), which the dry
        // runs cannot see: measured here for the warm-up's file, since it grows before the graph warm-up starts
        const int64_t dev0 = params.mem_plan ? common_mem_device_used() : 0;

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            if (params.warmup_ubatch) {
                // one ubatch at the prefill width: pools and buffers grow here, not under the first user's prompt
                const uint32_t n_seq_ctx = std::max<uint32_t>(1, llama_n_ctx(lctx) / std::max<uint32_t>(1, llama_n_seq_max(lctx)));
                const size_t n = std::min<size_t>({ (size_t) llama_n_ubatch(lctx), (size_t) n_seq_ctx, (size_t) params.n_batch });
                const int64_t t0 = ggml_time_us();
                std::vector<llama_token> full(std::max<size_t>(n, 1), tmp.back());
                common_batch batch = common_batch_get_one(lctx, full);
                std::vector<float> zeros;
                common_batch_set_zero_state(batch, model, zeros);
                llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                llama_synchronize(lctx);
                COM_INF("[prefault] warmup decoded %zu tokens in %.1f ms\n", full.size(), (ggml_time_us() - t0) / 1000.0);
                llama_memory_clear(llama_get_memory(lctx), true);
            }
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();

        if (params.mem_plan) {
            params.mem_plan_dev_pools = std::max<int64_t>(common_mem_device_used() - dev0, 0);
            COM_INF("[mem-plan] the load-time warmup grew device memory by %.1f MiB\n", params.mem_plan_dev_pools / (1024.0 * 1024.0));
        }
    }

    return res;
}

int32_t common_warm_graphs(llama_context * ctx, llama_seq_id seq_id, const std::vector<std::pair<int32_t, int32_t>> & shapes,
                           int32_t reps, llama_context * ctx_also) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token   bos   = llama_vocab_bos(vocab);
    const llama_token   tok   = bos != LLAMA_TOKEN_NULL ? bos : 0;
    const auto rm = [&](llama_context * c) {
        if (c != nullptr && llama_get_memory(c) != nullptr) {
            llama_memory_seq_rm(llama_get_memory(c), seq_id, -1, -1);
        }
    };
    int32_t n_fail = 0;
    std::vector<float> zeros;
    for (const auto & [n_tokens, n_outputs] : shapes) {
        for (int32_t r = 0; r < std::max(1, reps); r++) {
            common_batch batch(ctx);
            for (int32_t i = 0; i < n_tokens; i++) {
                batch.add(tok, i, seq_id, i >= n_tokens - n_outputs);
            }
            common_batch_set_zero_state(batch, model, zeros);
            const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            llama_synchronize(ctx);
            rm(ctx);
            rm(ctx_also);
            if (ret != 0) {
                n_fail++;
                break;
            }
        }
    }
    llama_perf_context_reset(ctx);
    return n_fail;
}

common_init_result::~common_init_result() = default;

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    if (llama_n_rs_seq(ctx) > 0) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    common_context_seq_rm_type res = COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    int ret;
    {
        common_batch batch = common_batch_get_one(ctx, tmp);
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }
    if (ret != 0) {
        COM_ERR("llama_process() failed: %d\n", ret);
        res = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        goto done;
    }

    // try to remove the last tokens
    if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        res = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        goto done;
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);

    return res;
}

static void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

static void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

static void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

// groups first, in --tp-devices order, then the plain devices: from --device if given, else every GPU
void common_build_tp_devices(common_params & params) {
    params.tp_devices.clear();
    params.tp_device_groups.clear();
    auto in_group = [&](ggml_backend_dev_t dev) {
        for (const auto & grp : params.tp_groups) {
            if (std::find(grp.begin(), grp.end(), dev) != grp.end()) {
                return true;
            }
        }
        return false;
    };
    for (size_t g = 0; g < params.tp_groups.size(); ++g) {
        for (ggml_backend_dev_t dev : params.tp_groups[g]) {
            params.tp_devices.push_back(dev);
            params.tp_device_groups.push_back((int32_t) g);
        }
    }
    std::vector<ggml_backend_dev_t> plain;
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev != nullptr) {
                plain.push_back(dev);
            }
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                plain.push_back(dev);
            }
        }
    }
    for (ggml_backend_dev_t dev : plain) {
        if (!in_group(dev)) {
            params.tp_devices.push_back(dev);
            params.tp_device_groups.push_back(-1);
        }
    }
    params.tp_devices.push_back(nullptr);
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    auto mparams = llama_model_default_params();

    if (!params.tp_groups.empty()) {
        // built once: earlier llama_model_params keep pointing into these vectors
        if (params.tp_devices.empty()) {
            common_build_tp_devices(params);
        }
        mparams.devices          = params.tp_devices.data();
        mparams.device_tp_groups = params.tp_device_groups.data();
    } else if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    mparams.lazy_mode = params.lazy_mode;
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;
    mparams.cpu_weights_file = common_cpu_weights_file(params);

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp || std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    return mparams;
}

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams) {
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0].c_str(), mparams);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_seq_max_eff();
    cparams.n_rs_seq          = params.speculative.need_n_rs_seq();
    // LLAMA_RS_SEQ=N: the recurrent rollback layout a draft would ask for, without the draft (tests of that path)
    if (const char * e = getenv("LLAMA_RS_SEQ"); e != nullptr && cparams.n_rs_seq == 0) {
        cparams.n_rs_seq = (uint32_t) std::max(0, atoi(e));
    }
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    // the server never lets a slot past this many cells, so the compute reserve need not cover a deeper sequence
    cparams.n_ctx_seq_max     = params.kv_unified && params.kv_unified_per_slot > 0 ? params.kv_unified_per_slot : 0;
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;
    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;
    cparams.kv_vmm            = params.kv_vmm;

    cparams.type_k = params.cache_type_k;
    cparams.type_v = params.cache_type_v;

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    cparams.kv_offload_dir = params.kv_offload_dir.empty() ? nullptr : params.kv_offload_dir.c_str();

    return cparams;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Detokenization failed: output text too large, detokenization result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(const common_control_vector_load_info & load_info, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            COM_ERR("direction tensor layer index %d exceeds the model layer count %d in %s\n", layer_idx, n_layer, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        if (ggml_n_dims(tensor) != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = ggml_nelements(tensor);
        } else if (ggml_nelements(tensor) != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        result.data.resize(std::max(result.data.size(), (size_t) result.n_embd * layer_idx), 0.0f);

        const float * src = (const float *) tensor->data;
        float * dst = result.data.data() + (size_t) result.n_embd * (layer_idx - 1);  // layer 1 at [0]
        for (int j = 0; j < result.n_embd; j++) {
            dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
        }

    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(const std::vector<common_control_vector_load_info> & load_infos, int32_t n_layer) {
    common_control_vector_data result = { -1, {} };

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    }

    return result;
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

void common_batch::clear() {
    tokens.clear();
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());

    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        add_seq(idx, seq_ids[s]);
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data != nullptr || tokens[idx].source) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool common_batch::set_embd_state(int32_t idx, llama_embd state) {
    if (idx < 0 || idx >= size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= size() || row < 0 || tokens[idx].state.data != nullptr || tokens[idx].state_row >= 0) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, embd, { nullptr, 0, 0 }, {} };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

int32_t common_batch::add_embd(const embd_source & source, int32_t row, size_t width, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    const int32_t idx = add_embd({ nullptr, 1, width }, pos, seq_id, output);
    tokens[idx].source = &source;
    tokens[idx].source_row = row;
    return idx;
}

int32_t common_batch::add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} };
    t.embd_row = row;
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off + n <= size());

    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);

    int32_t transferred = off;
    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];

        int32_t idx;
        if (t.id != LLAMA_TOKEN_NULL) {
            idx = llama_batch_ext_add_token(res, t.seq_id, t.id);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add token %d at index %d (error %d, n = %d)\n", __func__, t.id, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
            if (t.embd.data && !llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                GGML_ABORT("%s: failed to set the embedding of token %d at index %d\n", __func__, t.id, i);
            }
        } else if (t.source) {
            idx = i - off;
            if (i >= transferred) {
                transferred = i + 1;
                while (transferred < off + n && tokens[transferred].source == t.source &&
                        tokens[transferred].seq_id == t.seq_id && tokens[transferred].source_row == t.source_row + (transferred - i)) {
                    ++transferred;
                }
                if (t.source->transfer(res, t.seq_id, t.source_row, transferred - i) != idx) {
                    throw std::runtime_error("failed to transfer embedding rows");
                }
            }
        } else if (t.embd_row >= 0) {
            idx = llama_batch_ext_add_embd_row(res, t.seq_id, t.embd_row);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embd row %d at index %d (error %d, n = %d)\n", __func__, t.embd_row, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        } else {
            idx = llama_batch_ext_add_embd(res, t.seq_id, t.embd);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embedding at index %d (error %d, n = %d)\n", __func__, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        }
        GGML_ASSERT(idx == i - off);

        for (const llama_seq_id seq_id : t.seq_ids_extra) {
            if (!llama_batch_ext_add_seq(res, idx, seq_id)) {
                GGML_ABORT("%s: failed to add seq %d to the entry at index %d\n", __func__, seq_id, i);
            }
        }
        if (t.output) {
            llama_batch_ext_set_output_logits(res, idx, true);
        }
        if (t.state.data) {
            llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
        }
        if (t.state_row >= 0 && !llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
            GGML_ABORT("%s: failed to set the state row of the entry at index %d\n", __func__, i);
        }
        if (t.span != 0 && !(llama_batch_ext_set_pool_span(res, idx, t.span) && llama_batch_ext_set_pool_span_type(res, t.span, (llama_pool_span_type) t.span_type))) {
            GGML_ABORT("%s: failed to set the span of the entry at index %d\n", __func__, i);
        }
        if (t.attn_scope != 0 && !llama_batch_ext_set_attn_scope(res, idx, t.attn_scope)) {
            GGML_ABORT("%s: failed to set the attention scope of the entry at index %d\n", __func__, i);
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

size_t common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_spec.size();
}

bool common_prompt_checkpoint::empty() const {
    return !has_tgt();
}

void common_prompt_checkpoint::tier_set(uint64_t hi, uint64_t lo, uint64_t n) {
    tier_tgt.hi = hi;
    tier_tgt.lo = lo;
    tier_tgt.n  = n;
    tier_pending = false;
    // the store is the copy now: the arena slab goes back (clear() alone keeps the mapping)
    data_tgt.clear();
    data_tgt.shrink_to_fit();
}

void common_prompt_checkpoint::tier_clear() {
    tier_tgt     = {};
    tier_pending = false;
}

void common_prompt_checkpoint::clear() {
    n_tokens = 0;

    pos_min = 0;
    pos_max = 0;
    tier_tgt     = {};
    tier_pending = false;

    // the checkpoint is being dropped, not refilled: give its slab back instead of keeping the deepest one mapped
    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();
    data_tgt.shrink_to_fit();
    data_dft.shrink_to_fit();
    data_spec.shrink_to_fit();
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    tier_clear();
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_tgt.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_tgt.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    data_dft.resize(ckpt_size);

    const size_t n = llama_state_seq_get_data_ext(ctx, data_dft.data(), ckpt_size, seq_id, flags);
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

bool common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_tgt.empty()) {
        // [ckpt-tier] a state in the store is not resident: the caller reads it back and installs the bytes itself.
        // Answering true here (as an empty buffer does) would skip tokens nobody computed
        return !tiered_tgt();
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    return n == data_tgt.size();
}

bool common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_dft.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    return n == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
    data_spec.clear();
}

// [state-buf] Pinned, prefaulted, pooled byte buffers. See common.h for the
// measurements that motivate each part.
#include <sys/mman.h>
#include <mutex>

namespace {

// Free list of retired mappings, largest first. Bounded so a burst of large
// states cannot leave the process holding locked memory indefinitely.
struct state_buf_pool {
    // t_ms is when the slab entered the free list: taking one out of the pool and giving it back is the only
    // touch it gets, so an idle age is how long it has sat there unused
    struct slab { uint8_t * ptr; size_t cap; int64_t t_ms; bool pinned; };
    std::mutex        mtx;
    std::vector<slab> slabs;
    size_t            locked_total = 0;
    size_t            pooled_total = 0;   // bytes held by the free slabs: resident (MAP_POPULATE), owned by nobody
    size_t            live_total   = 0;   // bytes mapped by slabs a buffer owns right now
    size_t            n_live       = 0;
    size_t            pool_cap     = default_pool_cap();
    size_t            pinned_total = 0;   // bytes of slabs registered with the GPU backend, live or pooled
    size_t            pin_cap      = default_pin_cap();

    // [pool-gauges] the arena figures published for /metrics without the pool's mutex
    std::atomic<size_t> pub_arena_cap{0};
    std::atomic<size_t> pub_arena_used{0};
    std::atomic<size_t> pub_arena_peak_used{0};
    std::atomic<size_t> pub_arena_peak_need{0};
    void publish_arena() {
        pub_arena_cap.store(arena.n_g * decltype(arena)::G, std::memory_order_relaxed);
        pub_arena_used.store(arena.used, std::memory_order_relaxed);
        pub_arena_peak_used.store(arena.peak_used, std::memory_order_relaxed);
        pub_arena_peak_need.store(arena.peak_need, std::memory_order_relaxed);
    }

    // Slabs asked for pinned (the write-through staging) are registered with the GPU backend, so a device
    // read lands in them by one kernel at ~100 GB/s instead of per-copy DMA at 12-30 GB/s (gfx1151). The
    // registration maps pages that are already locked: it takes no GTT and no extra RAM, ~20 ms per 256 MiB
    // once per slab. LLAMA_STATE_BUF_PIN_MIB caps the registered bytes; 0 (the default) registers nothing.
    static size_t default_pin_cap() {
        if (const char * v = std::getenv("LLAMA_STATE_BUF_PIN_MIB")) {
            return (size_t) std::strtoull(v, nullptr, 10) << 20;
        }
        return 0;
    }

    using pin_fn_t   = bool (*)(void *, size_t);
    using unpin_fn_t = void (*)(void *);
    pin_fn_t   pin_fn   = nullptr;
    unpin_fn_t unpin_fn = nullptr;
    std::once_flag pin_once;

    void resolve_pin() {
        std::call_once(pin_once, [this] {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                auto * p = (pin_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_pin_host_buffer");
                auto * u = (unpin_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unpin_host_buffer");
                if (p && u) {
                    pin_fn   = p;
                    unpin_fn = u;
                    return;
                }
            }
        });
    }

    // register a slab within the cap; false leaves it as it was (still locked, plain DMA speed)
    bool try_pin(uint8_t * p, size_t cap) {
        if (pin_cap == 0 || arena.contains(p)) {
            return false;   // an arena block is registered with the arena or not at all
        }
        resolve_pin();
        if (!pin_fn) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (pinned_total + cap > pin_cap) {
                return false;
            }
            pinned_total += cap;
        }
        if (pin_fn(p, cap)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(mtx);
        pinned_total -= cap;
        return false;
    }

    // Cap on how much this process will keep locked. mlock competes with the
    // page cache, so an unbounded pool would be antisocial on a shared box.
    // locked pages cannot be swapped: never lock more than half of what was free at first use
    const size_t            locked_cap  = std::min<size_t>(24ull<<30, host_mem_available() / 2);
    // the free list's length; LLAMA_STATE_BUF_POOL_SLABS raises it where the byte cap is the real bound and every
    // slab unmapped here is mapped again by the next save of its size
    const size_t            MAX_SLABS   = [] {
        const char * v = std::getenv("LLAMA_STATE_BUF_POOL_SLABS");
        return v != nullptr && *v != '\0' ? (size_t) std::max(1ll, std::atoll(v)) : (size_t) 12;
    }();

    // Cap on how many BYTES the free slabs may hold, on top of the count. Measured 2026-09-18 on lab2x1:
    // with 262144-token conversations a slab is ~24 GB, twelve of them are ~290 GB, and the kernel
    // OOM-killed the server at 174 GB anonymous RSS while the prompt cache reported 45 GB - the rest was
    // this pool. 32 GiB keeps one deep conversation's slab warm for the next save (the 4x DMA path) and
    // no more; LLAMA_STATE_BUF_POOL_MIB overrides, 0 keeps nothing.
    static size_t default_pool_cap() {
        if (const char * v = std::getenv("LLAMA_STATE_BUF_POOL_MIB")) {
            return (size_t) std::strtoull(v, nullptr, 10) << 20;
        }
        // a fixed 32 GiB outgrew a box with ~20 GB beside its weights: an eighth of what was free at first use
        return std::min<size_t>(32ull<<30, host_mem_available() / 8);
    }

    // MemAvailable at first use, i.e. after the weights are in; SIZE_MAX when it cannot be read
    static size_t host_mem_available() {
        size_t kib = 0;
        if (FILE * f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                    break;
                }
            }
            std::fclose(f);
        }
        return kib ? kib << 10 : SIZE_MAX;
    }

    // [arena] LLAMA_STATE_BUF_ARENA_MIB: one mapping made at first use, carved by a buddy allocator in 2 MiB
    // granules. Every state buffer comes out of it and goes back into it, so the serving path maps nothing; a
    // request the arena cannot place (full or fragmented) falls back to a counted mapping of its own. Fixed-size
    // bookkeeping, no allocation on take or give
    struct arena_t {
        static constexpr size_t G = 2ull << 20;   // granule
        uint8_t * base = nullptr;
        size_t    n_g  = 0;                       // granules
        // [mem-static] exact: a request takes the run of granules it needs, best fit, instead of a power-of-two block
        bool          exact = false;
        granule_arena ga;
        std::vector<int32_t> next, prev;          // free-list links per granule index, -1 = none
        std::vector<int8_t>  free_order;          // order of a free block starting here, -1 = not a free head
        std::vector<int8_t>  used_order;          // order of an allocated block starting here, -1 = none
        std::vector<int8_t>  top_order;           // order of the top block containing granule i
        std::vector<int32_t> top_start;           // its first granule
        std::array<int32_t, 40> head;
        size_t used = 0;
        size_t n_fallback = 0;   // requests the arena could not place
        size_t n_refused  = 0;   // of those, refused outright (strict): the caller's "not now"
        // the bytes asked for, beside the power-of-two blocks that hold them: their gap is the buddy rounding,
        // and the peaks are what the arena has to be sized for
        std::vector<size_t> need_at;              // per block head: the bytes its request asked for
        size_t need_total = 0;
        size_t peak_used = 0;
        size_t peak_need = 0;
        bool   locked = false;                    // the whole mapping is mlocked

        bool contains(const uint8_t * p) const { return base != nullptr && p >= base && p < base + n_g * G; }

        void push(int32_t i, int k) {
            free_order[i] = (int8_t) k;
            prev[i] = -1;
            next[i] = head[k];
            if (head[k] >= 0) { prev[head[k]] = i; }
            head[k] = i;
        }
        void unlink(int32_t i, int k) {
            if (prev[i] >= 0) { next[prev[i]] = next[i]; } else { head[k] = next[i]; }
            if (next[i] >= 0) { prev[next[i]] = prev[i]; }
            free_order[i] = -1;
        }

        bool init(size_t bytes, bool exact_runs) {
            n_g = bytes / G;
            if (n_g == 0) {
                return false;
            }
            exact = exact_runs;
            // bounded by construction: the whole mapping is prefaulted and locked here, once at load. The serving path
            // never faults pages in or takes memory from the OS
            void * m = mmap(nullptr, n_g * G, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            if (m == MAP_FAILED) {
                n_g = 0;
                return false;
            }
            base = (uint8_t *) m;
            locked = mlock(base, n_g * G) == 0;
            need_at.assign(n_g, 0);
            if (exact) {
                ga.init((uint32_t) n_g);
                return true;
            }
            next.assign(n_g, -1); prev.assign(n_g, -1);
            free_order.assign(n_g, -1); used_order.assign(n_g, -1);
            top_order.assign(n_g, 0); top_start.assign(n_g, 0);
            head.fill(-1);
            // top blocks: the arena split greedily into powers of two, each its own buddy tree
            size_t at = 0;
            while (at < n_g) {
                int k = 0;
                while (((size_t) 1 << (k + 1)) <= n_g - at) { k++; }
                for (size_t j = at; j < at + ((size_t) 1 << k); ++j) { top_order[j] = (int8_t) k; top_start[j] = (int32_t) at; }
                push((int32_t) at, k);
                at += (size_t) 1 << k;
            }
            return true;
        }

        uint8_t * take(size_t need, size_t & cap) {
            const size_t ng = (need + G - 1) / G;
            if (exact) {
                const int64_t i = ga.take((uint32_t) ng);
                if (i < 0) {
                    return nullptr;
                }
                cap = ng * G;
                note_take((size_t) i, cap, need);
                return base + (size_t) i * G;
            }
            int k = 0;
            while (((size_t) 1 << k) < ng) { k++; }
            int j = k;
            while (j < (int) head.size() && head[j] < 0) { j++; }
            if (j >= (int) head.size()) {
                return nullptr;
            }
            int32_t i = head[j];
            unlink(i, j);
            while (j > k) {   // split, the upper half goes back free
                j--;
                push(i + (1 << j), j);
            }
            used_order[i] = (int8_t) k;
            cap = ((size_t) 1 << k) * G;
            note_take((size_t) i, cap, need);
            return base + (size_t) i * G;
        }

        void note_take(size_t i, size_t cap, size_t need) {
            used += cap;
            need_at[i] = need;
            need_total += need;
            peak_used = std::max(peak_used, used);
            peak_need = std::max(peak_need, need_total);
        }

        // exact runs only: extend the block at p in place to hold `need`; false leaves it as it was
        bool grow(uint8_t * p, size_t need, size_t & cap) {
            if (!exact) {
                return false;
            }
            const uint32_t i  = (uint32_t) ((p - base) / G);
            const uint32_t l  = ga.len(i);
            const size_t   ng = (need + G - 1) / G;
            if (!ga.grow(i, (uint32_t) ng)) {
                return false;
            }
            used += (ng - l) * G;
            need_total += need - need_at[i];
            need_at[i] = need;
            peak_used = std::max(peak_used, used);
            peak_need = std::max(peak_need, need_total);
            cap = ng * G;
            return true;
        }

        size_t largest_free() const {
            if (base == nullptr) {
                return 0;
            }
            if (exact) {
                return (size_t) ga.largest_free() * G;
            }
            for (int k = (int) head.size() - 1; k >= 0; --k) {
                if (head[k] >= 0) {
                    return ((size_t) 1 << k) * G;
                }
            }
            return 0;
        }

        size_t give(uint8_t * p) {
            int32_t i = (int32_t) ((p - base) / G);
            if (exact) {
                const size_t cap = (size_t) ga.give((uint32_t) i) * G;
                used -= cap;
                need_total -= need_at[i];
                need_at[i] = 0;
                return cap;
            }
            int k = used_order[i];
            used_order[i] = -1;
            const size_t cap = ((size_t) 1 << k) * G;
            used -= cap;
            need_total -= need_at[i];
            need_at[i] = 0;
            // coalesce with free buddies inside the same top block
            while (k < top_order[i]) {
                const int32_t rel   = i - top_start[i];
                const int32_t buddy = top_start[i] + (rel ^ (1 << k));
                if (free_order[buddy] != k) {
                    break;
                }
                unlink(buddy, k);
                i = std::min(i, buddy);
                k++;
            }
            push(i, k);
            return cap;
        }
    } arena;
    std::once_flag arena_once;
    // LLAMA_STATE_BUF_ARENA_STRICT=1: a request the arena cannot place is refused (common_state_buf_full) instead
    // of mapped; the server turns it into "not now" (a skipped checkpoint, a deferred write or restore)
    bool arena_strict = [] {
        const char * v = std::getenv("LLAMA_STATE_BUF_ARENA_STRICT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    // LLAMA_STATE_BUF_ARENA_EXACT=1: runs of granules, best fit, instead of the buddy blocks
    bool arena_exact = [] {
        const char * v = std::getenv("LLAMA_STATE_BUF_ARENA_EXACT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    size_t arena_bytes_cfg = SIZE_MAX;   // set by common_state_buf_arena_init, else the environment's
    bool   arena_made      = false;

    void arena_init() {
        std::call_once(arena_once, [this] {
            arena_made = true;
            size_t bytes = arena_bytes_cfg;
            if (bytes == SIZE_MAX) {
                const char * v = std::getenv("LLAMA_STATE_BUF_ARENA_MIB");
                bytes = (v != nullptr ? (size_t) std::strtoull(v, nullptr, 10) : 0) << 20;
            }
            if (bytes > 0 && arena.init(bytes, arena_exact)) {
                const size_t arena_bytes = arena.n_g * arena_t::G;
                bool pinned_ok = false;
                if (pin_cap >= arena_bytes) {
                    resolve_pin();
                    pinned_ok = pin_fn != nullptr && pin_fn(arena.base, arena_bytes);
                }
                std::lock_guard<std::mutex> lk(mtx);
                n_fresh++;
                b_fresh += arena_bytes;
                if (arena.locked) {
                    locked_total += arena_bytes;
                }
                if (pinned_ok) {
                    pinned_total += arena_bytes;
                    arena_pinned = true;
                }
                publish_arena();
            }
        });
    }
    bool arena_pinned = false;

    // grow an arena block in place: no second block, no copy, while the neighbour after it is free
    bool grow(uint8_t * p, size_t need, size_t & cap) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!arena.contains(p)) {
            return false;
        }
        const size_t before = arena.used;
        if (!arena.grow(p, need, cap)) {
            return false;
        }
        live_total += arena.used - before;
        publish_arena();
        return true;
    }

    // Best fit, and never a slab much bigger than the request: a small blob in a big slab sits resident behind a
    // small size() for its whole life. The slack is an eighth of the request over a floor of 2 MiB, and a deep
    // conversation keeps its 256 MiB floor so the next turn reuses its slab (the 4x DMA path)
    // a slab of the asked kind (pinned or not) first, then any that fits
    uint8_t * take(size_t need, size_t & cap_out, bool want_pin, bool & pinned_out) {
        arena_init();
        std::lock_guard<std::mutex> lk(mtx);
        if (arena.base != nullptr) {
            uint8_t * a = arena.take(need, cap_out);
            if (a != nullptr) {
                pinned_out = arena_pinned;
                live_total += cap_out;
                n_live++;
                publish_arena();
                return a;
            }
            arena.n_fallback++;
            if (arena_strict) {
                arena.n_refused++;
                return nullptr;
            }
        }
        const size_t floor = need >= (256ull<<20) ? (256ull<<20) : (2ull<<20);
        const size_t waste_bound = need + std::max<size_t>(need / 8, floor);
        auto best = slabs.end();
        for (auto it = slabs.begin(); it != slabs.end(); ++it) {
            if (it->cap < need || it->cap > waste_bound) {
                continue;
            }
            if (best == slabs.end() || (it->pinned == want_pin && best->pinned != want_pin) ||
                    (it->pinned == best->pinned && it->cap < best->cap)) {
                best = it;
            }
        }
        if (best == slabs.end()) {
            return nullptr;
        }
        uint8_t * p = best->ptr; cap_out = best->cap; pinned_out = best->pinned;
        pooled_total -= best->cap;
        live_total   += best->cap;
        n_live++;
        slabs.erase(best);
        return p;                        // already populated and locked
    }

    void give(uint8_t * p, size_t cap, bool pinned) {
        std::unique_lock<std::mutex> lk(mtx);
        if (arena.contains(p)) {
            const size_t c = arena.give(p);
            if (live_total >= c) live_total -= c; else live_total = 0;
            if (n_live > 0) n_live--;
            publish_arena();
            (void) cap; (void) pinned;
            return;
        }
        const int64_t now = ggml_time_ms();
        if (live_total >= cap) live_total -= cap; else live_total = 0;
        if (n_live > 0) n_live--;
        if (pooled_total + cap > pool_cap) {
            lk.unlock();
            unmap(p, cap, pinned);
            return;
        }
        // the count cap keeps the free list short, not small: when it is full, the smallest slab goes, and
        // only if the incoming one is bigger - twelve 2 MiB checkpoint blobs must not push a 13 GB
        // conversation slab out (measured 2026-09-19: "pooled 0.3 GiB in 12", every save page-faulting afresh)
        if (slabs.size() >= MAX_SLABS) {
            auto smallest = std::min_element(slabs.begin(), slabs.end(), [](const slab & a, const slab & b) { return a.cap < b.cap; });
            if (smallest->cap >= cap) {
                lk.unlock();
                unmap(p, cap, pinned);
                return;
            }
            const slab out = *smallest;
            pooled_total -= out.cap;
            slabs.erase(smallest);
            slabs.push_back({p, cap, now, pinned});
            pooled_total += cap;
            lk.unlock();
            unmap(out.ptr, out.cap, out.pinned);
            return;
        }
        slabs.push_back({p, cap, now, pinned});
        pooled_total += cap;
    }

    // hand pooled slabs back to the OS: the byte cap first, smallest first so the deep conversation's warm slab
    // is the last to go (the same rule the count cap uses), then any slab that has sat here for idle_ms. A cap of
    // 0 leaves pool_cap as it is - 0 means "off", not "keep nothing"
    common_state_buf_trim trim(size_t cap_bytes, int64_t idle_ms) {
        common_state_buf_trim out;
        std::vector<slab> drop;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (cap_bytes > 0) {
                pool_cap = cap_bytes;   // give() honours it from now on: the flag is the cap, not only the trim
            }
            out.pooled_before = pooled_total;
            const int64_t now = ggml_time_ms();
            if (idle_ms > 0) {
                for (auto it = slabs.begin(); it != slabs.end();) {
                    if (now - it->t_ms >= idle_ms) {
                        drop.push_back(*it);
                        pooled_total -= it->cap;
                        it = slabs.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            while (!slabs.empty() && pooled_total > pool_cap) {
                auto smallest = std::min_element(slabs.begin(), slabs.end(),
                    [](const slab & a, const slab & b) { return a.cap < b.cap; });
                drop.push_back(*smallest);
                pooled_total -= smallest->cap;
                slabs.erase(smallest);
            }
            out.pooled_after = pooled_total;
        }
        for (const auto & s : drop) {
            unmap(s.ptr, s.cap, s.pinned);
            out.bytes_released += s.cap;
        }
        out.n_slabs_released = drop.size();
        return out;
    }

    // drop free slabs, smallest first, until the pool holds at most `keep`; the cap stays as it is
    size_t release_to(size_t keep) {
        std::vector<slab> drop;
        {
            std::lock_guard<std::mutex> lk(mtx);
            while (!slabs.empty() && pooled_total > keep) {
                auto smallest = std::min_element(slabs.begin(), slabs.end(),
                    [](const slab & a, const slab & b) { return a.cap < b.cap; });
                drop.push_back(*smallest);
                pooled_total -= smallest->cap;
                slabs.erase(smallest);
            }
        }
        size_t n = 0;
        for (const auto & s : drop) {
            unmap(s.ptr, s.cap, s.pinned);
            n += s.cap;
        }
        return n;
    }

    // drop free slabs until the pool is under `cap` (set_cap, and a cap of 0 empties it)
    void trim_to(size_t cap) {
        std::vector<slab> drop;
        {
            std::lock_guard<std::mutex> lk(mtx);
            pool_cap = cap;
            while (!slabs.empty() && pooled_total > pool_cap) {
                drop.push_back(slabs.back());
                pooled_total -= slabs.back().cap;
                slabs.pop_back();
            }
        }
        for (const auto & s : drop) {
            unmap(s.ptr, s.cap, s.pinned);
        }
    }

    void unmap(uint8_t * p, size_t cap, bool pinned) {
        if (pinned && unpin_fn) {
            unpin_fn(p);            // before the pages go: the device mapping must not outlive them
        }
        munlock(p, cap);
        munmap(p, cap);
        std::lock_guard<std::mutex> lk(mtx);
        if (locked_total >= cap) locked_total -= cap; else locked_total = 0;
        if (pinned) {
            if (pinned_total >= cap) pinned_total -= cap; else pinned_total = 0;
        }
    }

    size_t n_fresh = 0;       // slabs mapped since start, and their bytes: a steady state maps none
    size_t b_fresh = 0;

    uint8_t * fresh(size_t need) {
        void * p = mmap(nullptr, need, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (p == MAP_FAILED) {
            return nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            n_fresh++;
            b_fresh += need;
            live_total += need;
            n_live++;
            if (locked_total + need <= locked_cap && mlock(p, need) == 0) {
                locked_total += need;        // pinned: the 4x
            }
            // If the cap is reached or mlock is refused, the mapping is still
            // valid and prefaulted - it just runs at ~11 GiB/s instead of ~25.
        }
        return (uint8_t *) p;
    }
};

state_buf_pool & pool() { static state_buf_pool p; return p; }

} // namespace

void common_state_buf_pool_stats(size_t & n_slabs, size_t & bytes) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    n_slabs = p.slabs.size();
    bytes = 0;
    for (const auto & s : p.slabs) {
        bytes += s.cap;
    }
}

void common_state_buf_live_stats(size_t & n_live, size_t & bytes) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    n_live = p.n_live;
    bytes  = p.live_total;
}

void common_state_buf_pool_set_cap(size_t bytes) {
    pool().trim_to(bytes);
}

common_state_buf_trim common_state_buf_pool_trim(size_t cap_bytes, int64_t idle_ms) {
    return pool().trim(cap_bytes, idle_ms);
}

void common_state_buf_arena_stats(size_t & size, size_t & used, size_t & n_fallback) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    size       = p.arena.n_g * decltype(p.arena)::G;
    used       = p.arena.used;
    n_fallback = p.arena.n_fallback;
}

void common_state_buf_arena_peaks(size_t & need, size_t & peak_used, size_t & peak_need) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    need      = p.arena.need_total;
    peak_used = p.arena.peak_used;
    peak_need = p.arena.peak_need;
}

void common_state_buf_arena_gauges(size_t & cap, size_t & used, size_t & peak_used, size_t & peak_need) {
    auto & p = pool();
    cap       = p.pub_arena_cap.load(std::memory_order_relaxed);
    used      = p.pub_arena_used.load(std::memory_order_relaxed);
    peak_used = p.pub_arena_peak_used.load(std::memory_order_relaxed);
    peak_need = p.pub_arena_peak_need.load(std::memory_order_relaxed);
}

bool common_state_buf_arena_init(size_t bytes, bool exact, bool strict) {
    auto & p = pool();
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        if (p.arena_made) {
            return false;
        }
        p.arena_bytes_cfg = bytes;
        p.arena_exact     = exact;
        p.arena_strict    = strict;
    }
    p.arena_init();
    std::lock_guard<std::mutex> lk(p.mtx);
    return p.arena.base != nullptr;
}

size_t common_state_buf_arena_bytes_for_peak(size_t peak_bytes, size_t margin_bytes, size_t cap_bytes) {
    constexpr size_t G = 2ull << 20;
    if (peak_bytes == 0 || cap_bytes == 0) {
        return cap_bytes;
    }
    const size_t want = ((peak_bytes + margin_bytes + G - 1) / G) * G;
    return std::min(cap_bytes, want);
}

void common_state_buf_arena_frag(size_t & largest_free, bool & exact) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    largest_free = p.arena.largest_free();
    exact        = p.arena.exact;
}

bool common_state_buf_arena_strict() {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    return p.arena_strict;
}

bool common_state_buf_in_arena(const void * p) {
    auto & pl = pool();
    std::lock_guard<std::mutex> lk(pl.mtx);
    return pl.arena.contains(static_cast<const uint8_t *>(p));
}

void common_state_buf_fresh_stats(size_t & n_slabs, size_t & bytes) {
    auto & p = pool();
    std::lock_guard<std::mutex> lk(p.mtx);
    n_slabs = p.n_fresh;
    bytes   = p.b_fresh;
}

size_t common_state_buf_pool_release(size_t keep_bytes) {
    return pool().release_to(keep_bytes);
}

common_state_buf::payload::~payload() {
    if (ptr) pool().give(ptr, cap, pinned);
}

void common_state_buf::detach() {
    if (!buf_ || buf_.use_count() == 1) {
        return;                       // already unique
    }
    // Someone else shares this payload: take a private copy of the live bytes.
    // Only reached when a shared checkpoint is written to, which in practice
    // does not happen - captures write to freshly created checkpoints.
    // The old payload may still be held by the other owner, so its block can only be given back once the copy is
    // made; what this avoids is a second reference of our own (the move keeps the count at the one we own)
    auto old = std::move(buf_);
    const size_t n = size_;
    size_ = 0;
    resize(n);
    if (n && old->ptr) memcpy(buf_->ptr, old->ptr, n);
}

void common_state_buf::resize(size_t n, bool pin) {
    // A zero-length state needs no mapping: data() is nullptr and size() is 0,
    // which is exactly the default-constructed state callers already handle.
    // Allocating here instead would round the capacity to 0 and hand mmap a
    // zero length, which fails EINVAL - and the fallback retries with the same
    // 0 and fails identically, so the first empty resize aborted the process.
    if (n == 0) {
        size_ = 0;
        return;
    }

    if (buf_ && buf_.use_count() == 1 && n <= buf_->cap) {
        size_ = n;                    // reuse: no fault, no lock, no memset
        if (pin && !buf_->pinned) {
            buf_->pinned = pool().try_pin(buf_->ptr, buf_->cap);
        }
        return;
    }

    // an exact arena block grows into the free run after it, so a buffer re-saved a little larger needs no second block
    if (buf_ && buf_.use_count() == 1 && pool().grow(buf_->ptr, n, buf_->cap)) {
        size_ = n;
        return;
    }

    // a block we alone hold is given back before the new one is taken: under a strict arena the two blocks live
    // at once would refuse a grow the room for which exists once the old one is freed (nothing reads the old
    // bytes here - resize() never preserved them across a new mapping)
    if (buf_ && buf_.use_count() == 1) {
        buf_.reset();
        size_ = 0;
    }

    auto p = std::make_shared<payload>();

    size_t cap = 0;
    bool pinned = false;
    uint8_t * mem = pool().take(n, cap, pin, pinned);
    if (!mem && pool().arena_strict && pool().arena.base != nullptr) {
        throw common_state_buf_full(n);
    }
    if (!mem) {
        // size classes: 2 MiB granules, then eight classes per power of two (at most 1/8 over the request), so
        // every request of a class fits every slab of it and the pool's slabs are reused instead of re-mapped
        cap = ((n + (2ull<<20) - 1) >> 21) << 21;
        if (cap > (16ull<<20)) {
            size_t p2 = 1;
            while ((p2 << 1) <= cap) {
                p2 <<= 1;
            }
            const size_t step = p2 / 8;
            cap = ((cap + step - 1) / step) * step;
        }
        mem = pool().fresh(cap);
        if (!mem) { cap = n; mem = pool().fresh(cap); }
        if (!mem) { throw std::runtime_error("common_state_buf: mmap failed"); }
    }
    if (pin && !pinned) {
        pinned = pool().try_pin(mem, cap);
    }

    p->ptr    = mem;
    p->cap    = cap;
    p->pinned = pinned;
    buf_   = std::move(p);
    size_  = n;
}

