#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// The per-render arena: a monotonic buffer the render's heap allocations bump through, reset after every
// render (LLAMA_RENDER_ARENA_MIB, default 16). A render that outgrows it falls back to the heap, counted for
// /metrics, and never fails the request.
namespace common_arena {

// activates this thread's arena; true when this call owns it (it was not already active)
bool enter();
void leave();
bool active();
void set_active(bool on);

// the operator new hook: nullptr when the arena is off or full (the caller falls back to the heap)
void * try_alloc(size_t n, size_t align);
// true for a pointer inside this thread's arena buffer: its delete is a no-op
bool owns(const void * p);

uint64_t overflow_allocs();
uint64_t overflow_bytes();
uint64_t renders();
size_t   capacity();
size_t   used();

// heap while paused: copies a result out of the arena before the arena is reset
struct pause {
    bool was;
    pause() : was(active()) {
        if (was) {
            set_active(false);
        }
    }
    ~pause() {
        if (was) {
            set_active(true);
        }
    }
    pause(const pause &) = delete;
    pause & operator=(const pause &) = delete;
};

// pauses the arena for the scope: a lazily initialized static inside it must land on the heap, because the
// next render resets the arena buffer and would overwrite it
struct heap_scope : pause {};

// a lazily initialized static that must land on the heap; bind it to a reference so nothing copies it in the arena
template <typename F>
decltype(auto) heap_static(F && init) {
    static const auto v = [&] {
        pause p;
        return init();
    }();
    return (v);
}

// runs f in the arena and copies its result to the heap before the arena is reset; an exception is copied
// out the same way and rethrown. A nested call shares the outer scope, which owns the reset.
template <typename F>
auto render(F && f) -> decltype(f()) {
    using R = decltype(f());
    if (!enter()) {
        return f();
    }
    bool left = false;
    struct guard {
        bool * left;
        ~guard() {
            if (!*left) {
                leave();
            }
        }
    } g{ &left };
    try {
        R v = f();
        R out;
        {
            // the pause ends before leave(): its destructor would switch the arena back on
            pause p;
            out = v;
        }
        left = true;
        leave();
        return out;
    } catch (...) {
        std::string msg;
        bool invalid_arg = false;
        {
            pause p;
            try {
                throw;
            } catch (const std::invalid_argument & e) {
                msg         = e.what();
                invalid_arg = true;
            } catch (const std::exception & e) {
                msg = e.what();
            } catch (...) {
                msg = "render failed";
            }
        }
        left = true;
        leave();
        if (invalid_arg) {
            throw std::invalid_argument(msg);
        }
        throw std::runtime_error(msg);
    }
}

} // namespace common_arena
