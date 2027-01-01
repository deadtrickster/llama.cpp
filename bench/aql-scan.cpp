// aql-scan.cpp - read a libggml-hip.so's .hip_fatbin and report what the AQL dispatch path would
// have to handle: kernel count, kernarg segment sizes, hidden argument kinds, dynamic stacks.
// Usage: aql-scan <path to libggml-hip.so> [isa, default amdgcn-amd-amdhsa--gfx1201]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "aql-code.h"

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: aql-scan <libggml-hip.so> [isa]\n"); return 1; }
    std::vector<std::string> isas = { argc > 2 ? argv[2] : "amdgcn-amd-amdhsa--gfx1201" };
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<unsigned char> elf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint64_t shoff = 0;
    uint16_t shentsize = 0, shnum = 0, shstrndx = 0;
    std::memcpy(&shoff, elf.data() + 40, 8);
    std::memcpy(&shentsize, elf.data() + 58, 2);
    std::memcpy(&shnum, elf.data() + 60, 2);
    std::memcpy(&shstrndx, elf.data() + 62, 2);
    uint64_t stroff = 0;
    std::memcpy(&stroff, elf.data() + shoff + (uint64_t)shstrndx * shentsize + 24, 8);
    const unsigned char* fat = nullptr;
    size_t fat_len = 0;
    for (uint16_t i = 0; i < shnum; ++i) {
        const unsigned char* sh = elf.data() + shoff + (uint64_t)i * shentsize;
        uint32_t name = 0;
        uint64_t off = 0, size = 0;
        std::memcpy(&name, sh, 4);
        std::memcpy(&off, sh + 24, 8);
        std::memcpy(&size, sh + 32, 8);
        if (std::strcmp((const char*)elf.data() + stroff + name, ".hip_fatbin") != 0) continue;
        fat = elf.data() + off;
        fat_len = (size_t)size;
    }
    if (!fat) { printf("no .hip_fatbin\n"); return 1; }
    printf("fatbin %zu MB\n", fat_len >> 20);

    size_t off = 0;
    int bundles = 0, kernels = 0, dyn = 0, toolarge = 0, nosym = 0, noarg = 0;
    uint32_t max_karg = 0;
    std::string max_name;
    std::map<std::string, int> hidden_kinds;
    std::map<std::string, int> kinds;
    std::map<std::string, int> sizes;
    int hostcall_kernels = 0;
    std::vector<std::string> hostcall_names;
    while (off + 32 <= fat_len && std::memcmp(fat + off, "__CLANG_OFFLOAD_BUNDLE__", 23) == 0) {
        size_t blen = 0;
        const void* co = nullptr;
        size_t co_size = 0;
        std::string why;
        if (!aql_code::bundle_code_object(fat + off, isas, &co, &co_size, &blen, &why)) {
            printf("bundle at %zu: %s\n", off, why.c_str());
            if (!blen) break;
            off += blen;
            continue;
        }
        ++bundles;
        std::vector<aql_code::KernelMeta> ks;
        if (!aql_code::code_object_kernels(co, co_size, &ks, &why)) {
            printf("bundle %d metadata: %s\n", bundles, why.c_str());
            off += blen;
            continue;
        }
        for (auto& k : ks) {
            ++kernels;
            if (k.dynamic_stack) ++dyn;
            if (k.kernarg_size > 768) { ++toolarge; printf("  too large: %s %u\n", k.symbol.c_str(), k.kernarg_size); }
            if (k.kernarg_size > max_karg) { max_karg = k.kernarg_size; max_name = k.symbol; }
            if (k.args.empty()) ++noarg;
            for (auto& a : k.args) {
                if (a.hidden != aql_code::Hidden::None) hidden_kinds[a.kind]++;
                else if (a.kind != "by_value") kinds[a.kind]++;
            }
            bool hostcall = false;
            for (auto& a : k.args) if (a.kind == "hidden_hostcall_buffer") hostcall = true;
            if (hostcall) {
                hostcall_kernels++;
                if (hostcall_names.size() < 12) hostcall_names.push_back(k.symbol);
                if (k.symbol.find("mul_mat_vec_q") != std::string::npos ||
                    k.symbol.find("quantize_q8_1") != std::string::npos ||
                    k.symbol.find("rms_norm") != std::string::npos) printf("HOTCALL: %s\n", k.symbol.c_str());
            }
        }
        off += blen;
    }
    printf("bundles %d, kernels %d, dynamic_stack %d, kernarg>768 %d, no-args %d, max kernarg %u (%s)\n",
           bundles, kernels, dyn, toolarge, noarg, max_karg, max_name.c_str());
    printf("hostcall kernels %d, e.g.:", hostcall_kernels);
    for (auto& n : hostcall_names) printf(" %s", n.c_str());
    printf("\nhidden kinds:");
    for (auto& kv : hidden_kinds) printf(" %s=%d", kv.first.c_str(), kv.second);
    printf("\nexplicit kinds:");
    for (auto& kv : kinds) printf(" %s=%d", kv.first.c_str(), kv.second);
    printf("\n");
    return 0;
}
