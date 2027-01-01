// hip-aql-code.h - reads AMDGPU code objects out of a HIP fat binary: the clang offload bundle, the
// ELF inside it, and the msgpack metadata note that gives each kernel's argument layout.
//
// Ported from Radiance (https://codeberg.org/StillDeadcode/radiance, commit fdf733d9, v2.13.0)
// core/device/aql_code.cpp, which is licensed under the Apache License, Version 2.0
// (see NOTICE and licenses/Apache-2.0.txt). Changes: names prefixed aql_, host-only use here.
//
// Nothing here touches a device.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ggml_hip_aql {
namespace code {

enum class Hidden : uint8_t {
    None,
    Pad,
    BlockCountX, BlockCountY, BlockCountZ,
    GroupSizeX, GroupSizeY, GroupSizeZ,
    RemainderX, RemainderY, RemainderZ,
    GlobalOffsetX, GlobalOffsetY, GlobalOffsetZ,
    GridDims,
    DynamicLds,
    Unsupported,
};

struct KernelArg {
    uint32_t offset = 0;
    uint32_t size   = 0;
    Hidden   hidden = Hidden::None;
    std::string kind;
};

struct KernelMeta {
    std::string symbol;            // "<name>.kd"
    uint32_t kernarg_size = 0;
    uint32_t group_size   = 0;
    uint32_t private_size = 0;
    bool     dynamic_stack = false;
    std::vector<KernelArg> args;
};

namespace detail {

constexpr char kHsaPrefix[] = "amdgcn-amd-amdhsa--";

struct TargetId {
    std::string proc;
    std::vector<std::pair<std::string, char>> feat;
};

inline TargetId parse_target_id(const std::string& s) {
    TargetId t;
    size_t i = s.find(':');
    t.proc = s.substr(0, i);
    while (i != std::string::npos) {
        const size_t j = s.find(':', i + 1);
        const std::string f = s.substr(i + 1, j == std::string::npos ? std::string::npos : j - i - 1);
        if (f.size() > 1 && (f.back() == '+' || f.back() == '-'))
            t.feat.emplace_back(f.substr(0, f.size() - 1), f.back());
        i = j;
    }
    return t;
}

inline std::string target_id_of(const std::string& name) {
    const size_t at = name.find(kHsaPrefix);
    if (at == std::string::npos) return std::string();
    return name.substr(at + sizeof kHsaPrefix - 1);
}

inline std::string isa_target(const std::string& isa) {
    const std::string id = target_id_of(isa);
    return id.empty() ? isa : id;
}

inline int target_fit(const TargetId& co, const TargetId& card) {
    if (co.proc != card.proc) return -1;
    for (const auto& f : co.feat) {
        bool ok = false;
        for (const auto& g : card.feat)
            if (g.first == f.first) { ok = g.second == f.second; break; }
        if (!ok) return -1;
    }
    return (int)co.feat.size();
}

struct MP {
    enum T : uint8_t { Nil, Bool, Int, Str, Arr, Map, Other } t = Nil;
    int64_t i = 0;
    const char* s = nullptr;
    uint32_t n = 0;
    std::vector<MP> a;

    const MP* get(const char* key) const {
        if (t != Map) return nullptr;
        const size_t kl = std::strlen(key);
        for (size_t k = 0; k + 1 < a.size(); k += 2)
            if (a[k].t == Str && a[k].n == kl && std::memcmp(a[k].s, key, kl) == 0) return &a[k + 1];
        return nullptr;
    }
    std::string str() const { return t == Str ? std::string(s, n) : std::string(); }
};

struct Reader {
    const unsigned char* p;
    const unsigned char* e;
    bool ok = true;

    uint64_t be(int nb) {
        if (e - p < nb) { ok = false; return 0; }
        uint64_t v = 0;
        for (int k = 0; k < nb; ++k) v = (v << 8) | p[k];
        p += nb;
        return v;
    }
    void str(MP* m, uint32_t n) {
        if ((uint64_t)(e - p) < n) { ok = false; return; }
        m->t = MP::Str; m->s = reinterpret_cast<const char*>(p); m->n = n; p += n;
    }
    void items(MP* m, uint32_t n, int depth) {
        m->a.resize(n);
        for (uint32_t k = 0; k < n && ok; ++k) read(&m->a[k], depth + 1);
    }
    void read(MP* m, int depth) {
        if (!ok || p >= e || depth > 64) { ok = false; return; }
        const unsigned char c = *p++;
        if (c <= 0x7f)                { m->t = MP::Int; m->i = c; return; }
        if (c >= 0xe0)                { m->t = MP::Int; m->i = (int8_t)c; return; }
        if ((c & 0xf0) == 0x80)       { m->t = MP::Map; items(m, 2u * (c & 0x0f), depth); return; }
        if ((c & 0xf0) == 0x90)       { m->t = MP::Arr; items(m, c & 0x0f, depth); return; }
        if ((c & 0xe0) == 0xa0)       { str(m, c & 0x1f); return; }
        switch (c) {
            case 0xc0: m->t = MP::Nil; return;
            case 0xc2: m->t = MP::Bool; m->i = 0; return;
            case 0xc3: m->t = MP::Bool; m->i = 1; return;
            case 0xcc: m->t = MP::Int; m->i = (int64_t)be(1); return;
            case 0xcd: m->t = MP::Int; m->i = (int64_t)be(2); return;
            case 0xce: m->t = MP::Int; m->i = (int64_t)be(4); return;
            case 0xcf: m->t = MP::Int; m->i = (int64_t)be(8); return;
            case 0xd0: m->t = MP::Int; m->i = (int8_t)be(1); return;
            case 0xd1: m->t = MP::Int; m->i = (int16_t)be(2); return;
            case 0xd2: m->t = MP::Int; m->i = (int32_t)be(4); return;
            case 0xd3: m->t = MP::Int; m->i = (int64_t)be(8); return;
            case 0xca: m->t = MP::Other; be(4); return;
            case 0xcb: m->t = MP::Other; be(8); return;
            case 0xd9: str(m, (uint32_t)be(1)); return;
            case 0xda: str(m, (uint32_t)be(2)); return;
            case 0xdb: str(m, (uint32_t)be(4)); return;
            case 0xc4: case 0xc5: case 0xc6: {
                const uint32_t n = (uint32_t)be(c == 0xc4 ? 1 : c == 0xc5 ? 2 : 4);
                str(m, n); m->t = MP::Other; return;
            }
            case 0xdc: m->t = MP::Arr; items(m, (uint32_t)be(2), depth); return;
            case 0xdd: m->t = MP::Arr; items(m, (uint32_t)be(4), depth); return;
            case 0xde: m->t = MP::Map; items(m, 2u * (uint32_t)be(2), depth); return;
            case 0xdf: m->t = MP::Map; items(m, 2u * (uint32_t)be(4), depth); return;
            default: ok = false; return;
        }
    }
};

inline Hidden hidden_kind(const std::string& k) {
    if (k.compare(0, 7, "hidden_") != 0) return Hidden::None;
    static const struct { const char* n; Hidden h; } kTab[] = {
        { "hidden_none",            Hidden::Pad },
        { "hidden_block_count_x",   Hidden::BlockCountX },
        { "hidden_block_count_y",   Hidden::BlockCountY },
        { "hidden_block_count_z",   Hidden::BlockCountZ },
        { "hidden_group_size_x",    Hidden::GroupSizeX },
        { "hidden_group_size_y",    Hidden::GroupSizeY },
        { "hidden_group_size_z",    Hidden::GroupSizeZ },
        { "hidden_remainder_x",     Hidden::RemainderX },
        { "hidden_remainder_y",     Hidden::RemainderY },
        { "hidden_remainder_z",     Hidden::RemainderZ },
        { "hidden_global_offset_x", Hidden::GlobalOffsetX },
        { "hidden_global_offset_y", Hidden::GlobalOffsetY },
        { "hidden_global_offset_z", Hidden::GlobalOffsetZ },
        { "hidden_grid_dims",       Hidden::GridDims },
        { "hidden_dynamic_lds_size", Hidden::DynamicLds },
    };
    for (const auto& t : kTab) if (k == t.n) return t.h;
    return Hidden::Unsupported;
}

}  // namespace detail

// One code object for the card from an offload bundle. `*bundle_len` gets the whole bundle's
// length (the fat binary holds several bundles back to back, one per translation unit).
inline bool bundle_code_object(const void* bundle, const std::vector<std::string>& isas,
                               const void** out, size_t* out_size, size_t* bundle_len,
                               std::string* why) {
    static const char kMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
    const unsigned char* b = static_cast<const unsigned char*>(bundle);
    *out = nullptr;
    *out_size = 0;
    if (bundle_len) *bundle_len = 0;
    if (!b) { *why = "null bundle"; return false; }
    if (std::memcmp(b, "CCOB", 4) == 0) {
        *why = "compressed offload bundle; build without --offload-compress";
        return false;
    }
    if (std::memcmp(b, kMagic, sizeof kMagic - 1) != 0) {
        *why = "not a clang offload bundle header";
        return false;
    }
    uint64_t n = 0;
    std::memcpy(&n, b + 24, 8);
    if (n == 0 || n > 4096) { *why = "implausible offload bundle entry count"; return false; }

    struct Entry { uint64_t off, size; detail::TargetId id; std::string text; };
    std::vector<Entry> ents;
    const unsigned char* p = b + 32;
    uint64_t end = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t off = 0, size = 0, tl = 0;
        std::memcpy(&off, p, 8);
        std::memcpy(&size, p + 8, 8);
        std::memcpy(&tl, p + 16, 8);
        if (tl > 4096) { *why = "implausible bundle entry triple"; return false; }
        const std::string triple(reinterpret_cast<const char*>(p + 24), (size_t)tl);
        p += 24 + tl;
        if (off + size > end) end = off + size;
        const std::string id = detail::target_id_of(triple);
        if (size == 0 || id.empty()) continue;
        ents.push_back({ off, size, detail::parse_target_id(id), id });
    }
    if (bundle_len) *bundle_len = (size_t)((end + 4095) & ~(uint64_t)4095);

    for (const std::string& isa : isas) {
        const detail::TargetId card = detail::parse_target_id(detail::isa_target(isa));
        const Entry* best = nullptr;
        int best_fit = -1;
        for (const Entry& e : ents) {
            const int f = detail::target_fit(e.id, card);
            if (f > best_fit) { best_fit = f; best = &e; }
        }
        if (best) {
            *out = b + best->off;
            *out_size = (size_t)best->size;
            return true;
        }
    }

    std::string have, want;
    for (const Entry& e : ents) have += (have.empty() ? "" : ", ") + e.text;
    for (const std::string& isa : isas)
        want += (want.empty() ? "" : ", ") + detail::isa_target(isa);
    *why = "the bundle has code objects for [" + (have.empty() ? std::string("none") : have) +
           "] and this card runs [" + want + "]";
    return false;
}

inline bool code_object_kernels(const void* elf, size_t size, std::vector<KernelMeta>* out,
                                std::string* why) {
    out->clear();
    const unsigned char* b = static_cast<const unsigned char*>(elf);
    if (size < 64 || std::memcmp(b, "\x7f" "ELF", 4) != 0 || b[4] != 2) {
        *why = "not a 64-bit ELF code object";
        return false;
    }
    uint64_t phoff = 0;
    uint16_t phentsize = 0, phnum = 0;
    std::memcpy(&phoff, b + 32, 8);
    std::memcpy(&phentsize, b + 54, 2);
    std::memcpy(&phnum, b + 56, 2);
    if (phentsize < 56 || phoff + (uint64_t)phentsize * phnum > size) {
        *why = "code object program headers run past its end";
        return false;
    }
    for (uint16_t h = 0; h < phnum; ++h) {
        const unsigned char* ph = b + phoff + (uint64_t)h * phentsize;
        uint32_t type = 0;
        uint64_t off = 0, fsz = 0;
        std::memcpy(&type, ph, 4);
        std::memcpy(&off, ph + 8, 8);
        std::memcpy(&fsz, ph + 32, 8);
        if (type != 4 || off + fsz > size) continue;
        const unsigned char* q = b + off;
        const unsigned char* qe = q + fsz;
        while (qe - q >= 12) {
            uint32_t namesz = 0, descsz = 0, ntype = 0;
            std::memcpy(&namesz, q, 4);
            std::memcpy(&descsz, q + 4, 4);
            std::memcpy(&ntype, q + 8, 4);
            const unsigned char* name = q + 12;
            const unsigned char* desc = name + ((namesz + 3u) & ~3u);
            const unsigned char* next = desc + ((descsz + 3u) & ~3u);
            if (next > qe) break;
            q = next;
            if (ntype != 32 || namesz != 7 || std::memcmp(name, "AMDGPU", 6) != 0) continue;

            detail::Reader r{ desc, desc + descsz };
            detail::MP root;
            r.read(&root, 0);
            if (!r.ok || root.t != detail::MP::Map) { *why = "malformed AMDGPU metadata"; return false; }
            const detail::MP* ks = root.get("amdhsa.kernels");
            if (!ks || ks->t != detail::MP::Arr) { *why = "metadata has no amdhsa.kernels"; return false; }
            for (const detail::MP& k : ks->a) {
                KernelMeta m;
                const detail::MP* sym = k.get(".symbol");
                if (!sym) continue;
                m.symbol = sym->str();
                if (const detail::MP* v = k.get(".kernarg_segment_size"))       m.kernarg_size = (uint32_t)v->i;
                if (const detail::MP* v = k.get(".group_segment_fixed_size"))   m.group_size   = (uint32_t)v->i;
                if (const detail::MP* v = k.get(".private_segment_fixed_size")) m.private_size = (uint32_t)v->i;
                if (const detail::MP* v = k.get(".uses_dynamic_stack"))         m.dynamic_stack = v->i != 0;
                if (const detail::MP* as = k.get(".args"); as && as->t == detail::MP::Arr) {
                    for (const detail::MP& a : as->a) {
                        KernelArg ka;
                        if (const detail::MP* v = a.get(".offset"))     ka.offset = (uint32_t)v->i;
                        if (const detail::MP* v = a.get(".size"))       ka.size   = (uint32_t)v->i;
                        if (const detail::MP* v = a.get(".value_kind")) ka.kind   = v->str();
                        ka.hidden = detail::hidden_kind(ka.kind);
                        m.args.push_back(std::move(ka));
                    }
                }
                out->push_back(std::move(m));
            }
            return true;
        }
    }
    *why = "code object has no AMDGPU metadata note";
    return false;
}

}  // namespace code
}  // namespace ggml_hip_aql
