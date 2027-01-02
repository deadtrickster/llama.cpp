#pragma once

#include "server-common.h"
#include "server-task.h"
#include "cache-pack.h"
#include "cache-vfs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iosfwd>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_delta_link;

// [delta] a depth a delta turn's probe found: the checkpoint state there is pinned until the turn restores it
struct server_prompt_delta_pin {
    int64_t  n_tokens = 0;
    uint64_t id       = 0;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // [lora-id] the adapter config that the tokens were processed with. It follows the state to the prompt cache, its
    // index stubs and its record header, and back
    server_lora_id lora;

    // n_tokens of the checkpoints that survive distance-based thinning: placed where a prompt diverged from
    // the cached one with no checkpoint at or below the divergence, so the next prompt sharing that prefix
    // lands on it. kept here because checkpoints themselves are shared and immutable
    std::vector<int64_t> pinned_n_tokens;

    // [delta] checkpoints a delta turn's probe found and must restore at or above: tiering, thinning and seat
    // reuse leave a pinned depth alone until the turn restores (the pin is released at restore)
    std::vector<server_prompt_delta_pin> delta_pins;

    // the one preamble pin (--cache-tier-pin-preamble): a pinned depth is a state the thinning may never take, so a
    // conversation that took one per turn would hold one full state per turn. Replaced only by a strictly
    // lower depth, which is the shared prefix of the conversation getting shorter
    int64_t preamble_pin = -1;

    // n_tokens of the checkpoints at the start of a user message: where a retry, an edit or a regeneration
    // of that turn lands. survives thinning; the server keeps the last two turn boundaries
    std::vector<int64_t> turn_start_n_tokens;

    // true once this conversation has rolled back into its own deep history (a restore landed on a non-tip
    // context checkpoint). a conversation that never rolled back only grows append-only, so its deep
    // checkpoints are dead weight and shed first under cache pressure
    bool deep_reuse = false;

    // [shard] the directory of the box whose records this conversation was restored from, when that is another
    // box: with --cache-tier-peer-forward it stays the conversation's writer. "" = this box writes it
    std::string owner;

    // [ram-first] the last request on this conversation asked for batch/background priority
    bool batch = false;

    // [spill-cost] retention priority for the disk tier, 0..100: under the offload threshold (30, the scale
    // TRT-LLM's evictionPolicy uses) the entry is dropped rather than written - a one-shot request's state
    static constexpr uint8_t RETENTION_DEFAULT = 100;
    uint8_t retention = RETENTION_DEFAULT;

    // [ram-first] since when this conversation has state the disk does not hold (ms), 0 = none known
    int64_t t_unsaved_ms = 0;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;

    // [delta] the record of the response that left the conversation here, shared by every copy of this state
    std::shared_ptr<server_delta_link> delta;
    // [session-release] the X-Session-Id values whose conversation this state is. Empty: no session named it,
    // and DELETE /v1/sessions never touches it
    std::vector<std::string> sessions;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        owner.clear();
        t_unsaved_ms = 0;
        n_system = -1;
        last_user_pos = -1;
        delta.reset();
        delta_pins.clear();
        sessions.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            pinned_n_tokens,
            delta_pins,
            preamble_pin,
            turn_start_n_tokens,
            deep_reuse,
            owner,
            batch,
            retention,
            t_unsaved_ms,
            n_system,
            last_user_pos,
            delta,
            sessions,
        };
    }

    // clone() written into this prompt's own buffers: a seat that held a prompt as large allocates nothing
    void assign(const server_prompt & o) {
        if (this == &o) {
            return;
        }
        tokens.assign(o.tokens);
        checkpoints         = o.checkpoints;
        lora                = o.lora;
        pinned_n_tokens     = o.pinned_n_tokens;
        delta_pins          = o.delta_pins;
        preamble_pin        = o.preamble_pin;
        turn_start_n_tokens = o.turn_start_n_tokens;
        deep_reuse          = o.deep_reuse;
        owner               = o.owner;
        batch               = o.batch;
        retention           = o.retention;
        t_unsaved_ms        = o.t_unsaved_ms;
        n_system            = o.n_system;
        last_user_pos       = o.last_user_pos;
        delta               = o.delta;
        sessions            = o.sessions;
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // below: [ckpt-tier] only a checkpoint shorter than this depth is a candidate (a cut whose state could not be
    // read back asks again for the next one under it)
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min,
                                  int64_t below = INT64_MAX) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
};

// [session-release] add the sessions of `src` that `dst` lacks. An empty name is no session
inline bool server_sessions_union(std::vector<std::string> & dst, const std::vector<std::string> & src) {
    bool added = false;
    for (const auto & id : src) {
        if (!id.empty() && std::find(dst.begin(), dst.end(), id) == dst.end()) {
            dst.push_back(id);
            added = true;
        }
    }
    return added;
}

// the bytes an entry's session id list holds, as the caps count them: each string object plus its id
inline size_t server_sessions_bytes(const std::vector<std::string> & ids) {
    size_t res = 0;
    for (const auto & id : ids) {
        res += sizeof(std::string) + id.size();
    }
    return res;
}

struct server_prompt_data {
    common_state_buf main;
    common_state_buf drft;

    // rows between the last whole window and the tip, [groups.size()*window, n). They belong to this
    // conversation alone - a shorter prefix would name a different window - so they cannot share a pack
    common_state_buf tail;

    size_t size() const {
        return main.size() + drft.size() + tail.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // [l2-spill] when non-empty, the bulk buffers (data.main, data.drft) live in this file
    // instead of RAM. tokens and checkpoints stay resident, so prefix matching in load()
    // never touches the disk; the checkpoints are shared with the slot and immutable
    std::string spill_path;
    size_t      spill_bytes = 0;

    // the bulk is in RAM. orthogonal to the spill file: a mirrored entry is on disk AND resident
    bool resident = true;

    // [l2-spill] last time this entry was created or hit, for LRU selection
    int64_t t_last_used = 0;

    // a write to disk in flight on the writer thread: the entry's buffers live in the job until
    // poll_writes() applies the result on the server thread. after the positionally-initialized fields on
    // purpose: alloc() builds a state with a positional aggregate initializer
    uint64_t uid           = 0;
    bool     writing       = false;
    bool     write_release = false; // release the RAM copy once the file has landed

    // how far this entry has been degraded under memory pressure: 0 full, 1 = the MTP draft state is dropped,
    // which costs acceptance until MTP warms up. Nothing else is sheddable - a checkpoint is the only state
    // below the entry's tip, so thinning them leaves the conversation's next turn re-prefilling.
    int degrade_level = 0;

    // the checkpoints whose state the spill file carries, in the order it carries them, and their sizes. They
    // stay metadata until unspill() reads the bytes: a checkpoint object with an empty buffer is a trap,
    // load_tgt() answers true for it and the reuse loop would skip tokens it never computed.
    std::vector<common_prompt_checkpoint> spilled_checkpoints;
    std::vector<uint64_t>                 spilled_ckpt_bytes;

    // the checkpoints of a v8 record whose state lives in the checkpoint store rather than in the file, in the
    // same order: a zero hash says the state is inline. And every named state this entry keeps alive, whether the
    // entry came from a write that just landed or from the index, since a record is what holds a state
    std::vector<cache_group_id> spilled_ckpt_named;
    std::vector<cache_group_id> ckpt_groups;

    // [wear] states a superseded record of this conversation named, held for it by --cache-tier-ckpt-trail-keep. The
    // successor's own record does not name them (its trail is chosen from its own tip), so without this the punch
    // takes the bytes and the next record re-writes them to name the same depth. Dropped the moment a record names
    // a depth itself, and released with the entry
    std::vector<cache_group_id> ckpt_trail;

    // the record has a tail block after the checkpoint states: unspill() reads it into data.tail and
    // install_groups() installs it after the groups
    bool spilled_tail = false;

    // the groups the record names, in window order, when the entry was written as groups. Also the seat's write
    // cursor: a later write-through continues at groups.size() instead of re-extracting rows a pack already
    // holds. Empty for an entry indexed from a whole-state file, or whose record went away.
    std::vector<cache_group_id> groups;

    // v9: the draft context's rows the record names, window for window with `groups`, and the draft's own tail
    // rows which the record carries in a section of their own. Empty for a record without a draft context
    std::vector<cache_group_id> draft_groups;
    common_state_buf            drft_tail;
    bool                        spilled_drft_tail = false;

    // [wear] the row groups a superseded record of this conversation named, held for it by --cache-tier-wt-trail-keep. A
    // whole-state successor covers those rows in its own file and names no list, so without this the punch takes
    // them and the seat's own cursor - which still names them - re-extracts every window from its KV. Released when
    // the entry leaves, and replaced by the next supersession: the lists are nested prefixes, so the longest one
    // stands for the ones behind it
    std::vector<cache_group_id> wt_trail;

    // how many callers hold this entry across a poll: a sliced install, a read of its record, a write of its record.
    // While any does it may not leave the list under a reference: erase() marks it dropped and the LRU pickers pass
    // it by. A count, so a holder that ends inside another's hold neither drops that hold nor brings its own back
    uint32_t                    loading = 0;

    // something beyond the entry's own write holds it: an install or a read of the record. A restore may not pick such
    // an entry for a second seat, where a record merely being written is still one the restore waits for and reads
    bool held_by_install_or_read() const { return loading > (writing ? 1u : 0u); }

    // [l2-wear] a restore of this record read it back at least once. An entry that is superseded or dropped
    // without this was written and thrown away: the counter of those is the measure of what the write bought
    bool                        read_by_restore = false;

    // [trim] the record's last-use mark (unix seconds) already folded into t_last_used
    int64_t                     t_use_mark = 0;
    // [install-cells] restores of this record asked again after a group did not install: one, so a record whose
    // span cannot go in does not loop through reads
    int                         n_short_retries = 0;

    // an erase() that found it held: the entry is wanted gone and cannot leave while a caller holds it. Swept
    // once the last hold is given back, and never picked for a restore in between
    bool                        dropped = false;

    // the record came from a peer's directory: its rows and checkpoint states are read from that peer's stores,
    // and nothing about it is ours to write, refcount or punch
    bool                        from_peer = false;

    // [index-view] a record that lives only on disk - ours as well as a peer's - is a view: what a prefix match needs
    // and not the record's token list, a hash per block of tokens, the hash of the last partial block, the block's
    // length and the record's length. prompt.tokens is empty for such a view and the tokens are read back from the
    // record's header when the entry is picked for a restore, which is what makes the match exact then
    int                   view_tokens   = 0;
    uint64_t              view_tail     = 0;
    size_t                view_block    = 0;
    // [index-view] a fixed block of hashes per view: the entry's size does not grow with the record's length
    std::shared_ptr<std::array<uint64_t, 512>> view_blocks;
    size_t                view_n_blocks = 0;
    bool                  view_media    = false; // the recorded tokens carried media chunks
    bool                  view_has_mtmd = false; // ... and were tokenized by a server with a projector

    bool view_indexed() const { return view_tokens > 0; }

    // the entry's token count wherever it lives: the token list for a resident entry, the index for a view
    int n_tokens_indexed() const { return view_indexed() ? view_tokens : (int) prompt.tokens.size(); }

    // [shard] a tip record a takeover or a fallback wrote from its seat: the seat's release adopts it
    bool                        tip_adoptable = false;

    // [delta] the record came in as another box's forward: its writer may be a build that does not name the id its
    // turn continued, so it does not supersede a record whose id it does not carry
    bool                        ingested = false;

    // the record names row groups the store does not hold, so it cannot install: it is not a match, and it
    // supersedes nothing. A later record that lands whole clears it
    bool                        broken = false;

    // [preamble] the state at the end of a client's shared system/tools block, saved on its own so a new
    // conversation resumes there. A restore copies it and leaves it standing; nothing supersedes or reaps it
    bool                        preamble = false;

    // data.main is the record's PARTIAL_ONLY payload rather than whole rows, so saving the entry again as a v4
    // record would write that partial as if it were the KV. Only a fresh snapshot from a seat puts whole rows
    // back, and it writes its own record - so nothing here clears this.
    bool main_is_partial = false;

    // this entry came from a record whose manifest never landed: the scan kept only the whole row groups the
    // pack store still held, so the file names more groups than the entry does and its tail section is not part
    // of this conversation. Read-path only - the next save writes a record with a manifest.
    bool salvaged = false;

    // [session-release] the sessions this entry holds a conversation for, set where the entry is made and kept when
    // its prompt is cut to a stub. "*" stands for a reader the cache could not name, and is never released
    std::vector<std::string> sessions;

    // how long the last read of this record took, set by unspill_into() and read by the install that follows it:
    // the restore's log line prices its phases, and the record's own read is one of them
    int64_t read_ms = 0;

    // [wear] how far the disk was last found to hold this entry's own prompt, by covered_by() in spill(). An entry
    // the disk covers whole has nothing to write, and that answer holds while the entry does - without this the idle
    // clock asks again, and logs again, on every pass of the loop
    int disk_covered = 0;

    // [pool-restore-wait] a launch of this conversation already spent its wait for pool cells: the budget is
    // the conversation's, so a resend cannot arm another wait instead of prefilling
    mutable bool restore_wait_spent = false;

    static constexpr int DEGRADE_MAX = 1; // one rung: the draft state. see degrade_level above

    // `loading` is the hold a restore takes on the entry while it installs its bytes into a sequence: shedding the
    // draft half mid-install would leave the install reading a buffer that has been emptied under it
    bool can_degrade() const {
        return resident && !writing && !loading && degrade_level < DEGRADE_MAX && !main_is_partial;
    }

    bool spilled()  const { return !spill_path.empty(); }
    bool mirrored() const { return spilled() && resident; }

    // RAM footprint: a non-resident entry costs only its checkpoints + metadata
    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }

    // total bytes held, wherever they are
    size_t size_total() const {
        return resident ? size() : spill_bytes + size();
    }

    // bytes the entry's state buffers MAP (slab capacity): what RSS sees. size() is what the entry uses; the
    // gap is the slab pool's rounding and reuse slack (measured: 146 GB of RSS behind a 55.5 GB size() total)
    size_t mapped() const {
        // resident or not: a slab an entry still owns is mapped (a released entry used to keep its slab)
        size_t res = data.main.capacity() + data.drft.capacity() + data.tail.capacity();
        for (const auto & c : prompt.checkpoints) {
            res += c->data_tgt.capacity() + c->data_dft.capacity() + c->data_spec.capacity();
        }
        return res;
    }
};

// the write-through permit used when --cache-tier-wt-permit-mib is 0: RAM/128, clamped to 128 MiB..1 GiB
size_t server_prompt_cache_wt_permit_default();

// [near-superseded] what the startup scan would make of the records already on disk, per directory. Read-only: a
// header is read for the tokens it names and nothing is opened for writing - the tool behind
// --cache-tier-near-superseded-report, which is how a box measures the rule before its files can be reaped
struct l2_near_superseded_dir {
    std::string dir;
    size_t files       = 0; // records scanned, and the bytes they hold
    size_t bytes       = 0;
    size_t exact_files = 0; // the older one's tokens are a prefix of a longer record's
    size_t exact_bytes = 0;
    size_t near_files  = 0; // ... or a longer record covers enough of it that its tail alone re-prefills
    size_t near_bytes  = 0;
    size_t reap_files  = 0; // what a reap would take: near-superseded, ours, and by one of ours
    size_t reap_bytes  = 0;
    size_t media_files = 0; // the text alone agreed and an image inside the shared span did not
    size_t unreadable  = 0;
};

// per directory, in the order given: the records of one replica's two disks are classified together, so a depth on
// one can be superseded by a record on the other
std::vector<l2_near_superseded_dir> l2_report_near_superseded(const std::vector<std::string> & dirs, int pct, int min_tokens);

// whether two names are one directory: trailing separators are not part of the name, and where both paths exist
// they are compared as paths, so a symlink or a "." in one of them does not make two directories out of one.
// Where neither exists the trimmed names are compared, which is all that can be said
bool l2_same_directory(const std::string & a, const std::string & b);

// a record written to <path>.tmp, synced and renamed to `path`: after a power loss the name holds all of it or does
// not exist. Allocates nothing: the names live on the stack, the buffer comes from the direct-write pool
bool l2_write_durable(const std::string & path, bool direct, std::string & err,
                      const std::function<bool(std::ostream &)> & body);

// whether an entry is a candidate for a request that shares `lcp` tokens with it: the keep floor (an entry that
// holds less than a quarter of itself back is not a match) with the recurrent exception a launch makes - a model
// that resumes at a state, not at a prefix, takes a long entry carrying a usable one near its head. One
// predicate because the loader and POST /v1/cache/probe must not disagree about the same entry
bool l2_keep_candidate(size_t entry_tokens, int lcp, int restorable, bool state_recurrent);

// the state capture flags a --cache-tier-state-dtype value asks for. A read needs none of it - every blob names its own
// dtype - but the size a write prices has to be priced with the flags it is written with, so both sides come here
llama_state_seq_flags server_state_flags(common_cache_state_dtype dtype,
        llama_state_seq_flags base = LLAMA_STATE_SEQ_FLAGS_NONE);

// [ckpt-tier] whether the records this build writes can name a state the store holds (v8 and up). A pinned older
// layout (LLAMA_SERVER_L2_RECORD_VERSION) carries the states inline, so a tiered state would leave it without bytes
bool l2_ckpt_named_records();

// a record's row-group list is in window order, window 0 first. A window is one id, or a run of ids sharing its key
// when its positions hold more rows than the window has positions (media): each id is then at most that many rows.
// The window of an id is key.pos_lo / key.n_window

// the windows a list covers
inline int l2_list_windows(const std::vector<cache_group_id> & ids) {
    if (ids.empty() || ids.back().key.n_window <= 0) {
        return 0;
    }
    return ids.back().key.pos_lo / ids.back().key.n_window + 1;
}

// how many leading ids cover the first n windows
inline size_t l2_list_ids_for(const std::vector<cache_group_id> & ids, int n_windows) {
    size_t i = 0;
    while (i < ids.size() && ids[i].key.n_window > 0 && ids[i].key.pos_lo / ids[i].key.n_window < n_windows) {
        i++;
    }
    return i;
}

// whether a window of the list is named by more than one id
inline bool l2_list_split(const std::vector<cache_group_id> & ids) {
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i].key.pos_lo == ids[i - 1].key.pos_lo) {
            return true;
        }
    }
    return false;
}

// [ram-first] the class of the write the current thread is doing, read by wear_add()
inline thread_local bool l2_wear_batch = false;

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    server_lora_id lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

// [tip-resume] every record keeps one state below its tip, so a request ending at the tip resumes (default on)
void server_prompt_cache_set_tip_resume(bool on);

// [mem-static] a record as the pieces of its bytes: framing copied into `frame`, the sections referenced in place
struct l2_record_pieces {
    struct piece {
        const void * ext; // nullptr: frame[off, off + n)
        size_t       off;
        size_t       n;
    };
    std::string        frame;
    std::vector<piece> list;
    size_t             bytes = 0;

    void write(const char * p, std::streamsize n);
    void ref(const void * p, size_t n);
    void gather(std::vector<std::pair<const void *, size_t>> & out) const;
    void clear();
};

// test hook: a record of these sections as the forward sends it (sent) and as the disk writer writes it (file);
// before and after bracket the forward's build
void l2_forward_record_test(const std::string & header, const std::vector<char> & main, const std::vector<char> & ckpt,
                            bool zero_copy, const std::function<void()> & before, const std::function<void()> & after,
                            std::string & sent, std::string & file);

// test hook: a v7+ record of these sections written to `path_staged` from the job's buffers and to `path_streamed`
// from producers that hand the same bytes over in direct-buffer pieces; before and after bracket the streamed write
bool l2_stream_record_test(const std::string & header, const std::vector<char> & main, const std::vector<char> & tail,
                           const std::string & path_staged, const std::string & path_streamed,
                           const std::function<void()> & before, const std::function<void()> & after);

struct server_prompt_cache {
    // out of line with the destructor: `install_live` holds unique_ptrs to a job type that is only complete in
    // server-slot-sched.cpp, and an inline body here would need its deleter
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, std::string disk_dir = "", int64_t limit_disk_mib = 0);

    ~server_prompt_cache();

    std::list<server_prompt_cache_state> states;

    // the RAM tier keeps entries resident. false = --cache-ram 0 with a disk tier configured: files and the index of
    // them only, and alloc() refuses, so a restore's state lives in the seat it was installed into
    bool ram_tier = true;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // [l2-spill] directory for the level-2 (disk) tier. Empty = disabled, in
    // which case update() drops evicted entries as before
    std::string disk_dir;

    // the pool: every directory this replica writes, one per device, the first being disk_dir. Empty = the one
    // directory. A record goes to them round-robin and a new pack to the least written-to; a group lives in
    // exactly one of them, and the budget is one figure across all of them
    std::vector<std::string> disk_dirs;
    size_t                    record_cursor_ = 0;

    // [dir-caps] bytes per directory of disk_dirs, 0 = read-only: nothing new goes there, its records stay
    // readable and are evicted with the rest. limit_disk is their sum. Empty = the one budget, as before
    std::vector<uint64_t> dir_caps;
    // where the sessions log and the preamble list were before disk_dir moved off a read-only directory: read
    // from there once, when disk_dir has none yet
    std::string meta_legacy_dir;
    // the directory a forwarded record is written to: ingest() runs off the loop, so the loop picks it
    std::atomic<size_t> ingest_dir {0};
    // scratch for dir_usage(), kept so the per-device figures allocate nothing once warm
    std::vector<uint64_t> dir_used_;
    std::vector<int64_t>  dir_room_;
    std::vector<std::pair<const std::string *, size_t>> dir_seen_;
    std::vector<size_t>   foreign_dir_;

    // which of disk_dirs a file of ours is in, or disk_dirs.size()
    size_t dir_of(const std::string & path) const;
    // bytes per directory of disk_dirs: records, both stores' packs, and what scan_foreign() charged there
    void dir_usage(std::vector<uint64_t> & out);
    // hand each store the room its devices have left, so a new pack goes where there is most of it
    void publish_dir_room();
    // whether an entry has its record or any group it names on directory d
    bool entry_on_dir(const server_prompt_cache_state & state, size_t d) const;
    // a device over its own cap evicts the oldest entries that hold bytes there
    void trim_dirs();

    // the last reclaim_packs() found a pass being written and left its punch for the next pass. The budget reads
    // it where it used to read "nothing came back" and evicted another conversation for it
    bool reclaim_deferred_ = false;

    std::vector<std::string> own_dirs() const;
    // [media-embd] the chunk keys a record's header names: the rows it needs are not evicted while the record is
    // there, and they go with it when it is erased
    bool record_row_keys(const std::string & path, std::vector<std::string> & keys) const;
    // the peers that are not one of our own directories and not given twice: opened once, read once
    std::vector<std::string> peer_dirs() const;
    std::string record_dir();

    // [l2-spill] cap on total spilled bytes, 0 = no limit. Without this the tier
    // grows without bound: spilled entries do not count toward limit_size, which
    // also collapses the size_per_token estimate that drives limit_tokens
    size_t limit_disk = 0;

    // bytes in our directories that no indexed entry or open store accounts for: other keys, journals, torn
    // records. Charged to limit_disk so the cap bounds the directory, not just what this key indexed
    size_t  foreign_bytes   = 0;
    int64_t t_foreign_scan  = 0;
    // files of this model under another key whose newest file is older than this are removed; 0 = keep them
    int64_t stale_key_seconds = 3600;
    int     key_lock_fd     = -1;
    int     key_lock_fd_legacy = -1; // [dir-caps] the same lock in meta_legacy_dir, if one is there already

    // rescan the directories for foreign_bytes; with reap, remove stale keys of this model no live server holds
    void scan_foreign(bool reap);

    // an entry with t_last_used newer than this many seconds is "active" and stays resident while older
    // entries spill first; 0 = every resident entry is active (LRU decides)
    int64_t active_seconds = 0;

    // a spilled entry older than this many seconds is reaped from disk regardless of size; 0 = size-only
    int64_t reap_seconds = 0;

    // [trim] the disk budget evicts by last use, never a record used in the last trim_recent_s seconds, and at
    // most trim_bytes_per_min a minute, so a restart over its budget trims over minutes and not in one sweep.
    // Below trim_free_floor bytes free on a cache filesystem the rate bound is off: a full disk is worse
    int64_t trim_recent_s      = 1800;
    size_t  trim_bytes_per_min = 4096ull << 20;
    size_t  trim_free_floor    = 20ull << 30;
    int64_t t_trim_tick_us     = 0;
    double  trim_allow         = 0.0;
    int64_t t_trim_stuck_log   = 0;

    // a trim pass is due: over the budget and the rate bound has accrued since the last pass. Asked by the idle loop
    bool trim_due();
    bool trim_candidate(const server_prompt_cache_state & st, bool hard) const;
    bool refresh_use(server_prompt_cache_state & st);
    bool trim_accrue();

    // a recurrent or hybrid model: the sequence state lives at one position per sequence rather than in
    // per-token rows, so an entry can serve only from a depth where it holds a state - its tip, or a checkpoint
    // that really carries one. find_better() ranks on l2_restorable_depth() for that reason.
    bool state_recurrent = false;

    // [restore-min] entries that resume the request shallower than this are not candidates: the read costs more
    // than prefilling the few tokens it saves
    int restore_min_tokens = 0;

    // [restore-lcp] a local restore that resumes below the record's tip reads only the state it resumes from
    bool restore_ckpt_lcp = true;

    // [state-dtype] the dtype a stored state's recurrent half is kept in, and the flags that say so. It travels
    // in every state blob this cache takes and installs: a RAM entry, a checkpoint, a record, a yielded sequence
    common_cache_state_dtype state_dtype = COMMON_CACHE_STATE_DTYPE_F32;

    // the flags a state capture or install carries. A read needs nothing from it - every blob names its own
    // dtype - but the size a write prices must be the size it produces, so the two always travel together
    llama_state_seq_flags state_flags(llama_state_seq_flags base = LLAMA_STATE_SEQ_FLAGS_NONE) const;

    size_t disk_size() const;

    // unlink a file of this tier, and refuse one that is not in this replica's directory: a peer's records are
    // read, never removed, and every path that drops a file goes through here
    bool unlink_own(const std::string & path, const char * why);

    // group space no record names, across both stores: the only bytes a punch can give back without losing a
    // conversation. A punch is the cheap way to stay under the disk budget, an eviction is the expensive one
    size_t bytes_reclaimable() const;

    // writes to disk run on one writer thread. spill() gives a job a shared view of the entry's buffers, enqueues
    // it and returns; the server thread applies finished writes in poll_writes(): the path and size, the release of
    // the entry's view once the file is the copy, the log line
    struct l2_write_job;
    std::thread                                 l2_thread;
    mutable std::mutex                          l2_mtx;
    std::condition_variable                     l2_cv;
    std::deque<std::shared_ptr<l2_write_job>>   l2_queue;
    std::vector<std::shared_ptr<l2_write_job>>  l2_done;
    std::shared_ptr<l2_write_job>               l2_current;  // the job the writer thread holds, for the stop's log
    size_t                                      l2_in_flight = 0;
    // [index-view] the path the writer holds: a file renamed into place is not in the index until poll_writes
    // lands its entry, so a trim that runs before that must leave it alone
    std::string                                 l2_cur_path;
    // [pipeline-memory] the inline checkpoint bytes of jobs queued, in flight or waiting to be polled: a deep
    // copy of the entry's checkpoint states when the checkpoint store is absent. Counted with the RAM that
    // in-flight spills will release, so pending_release_cap() bounds them too
    std::atomic<size_t>                         l2_ckpt_inflight_bytes{0};
    std::atomic<size_t>                         l2_ckpt_inflight_peak{0};
    size_t pending_ckpt_bytes() const { return l2_ckpt_inflight_bytes.load(); }
    // [delta-peer] how many bytes of a write job's record are on disk so far: a stalled "writing" answer is told
    // apart from one making progress. path is the job's target, bytes its .tmp (or landed) file size
    bool write_progress(uint64_t uid, std::string & path, size_t & bytes) const;
    // may a job carry `bytes` of inline checkpoint state now: bounded by the pending-release cap, one job of any
    // size while nothing else holds a copy so a single big snapshot still goes
    bool   l2_ckpt_copy_ok(size_t bytes) const;
    bool                                        l2_stop      = false;
    uint64_t                                    uid_next     = 1;
    void l2_worker();
    void l2_enqueue(std::shared_ptr<l2_write_job> job);
    // [wear] on the writer thread: split an entry's blobs into row groups, stage the ones the store lacks, and build
    // the header that names them. false: the job fails and the entry stays in RAM
    bool l2_split(l2_write_job & job);
    bool l2_split_inner(l2_write_job & job);
    void l2_append_rows(l2_write_job & job);
    // the checkpoint states a job carries go to their store; a failure fails the job
    void l2_append_ckpt(l2_write_job & job);
    // [stream] a pass planned on the server thread, named, written or forwarded here on the writer thread
    void l2_stream_job(l2_write_job & job);
    bool l2_stream_forward_rows(l2_write_job & job);
    void l2_stream_forward_record(l2_write_job & job);

    // [shard] the writer thread's sends for a job whose conversation another box owns
    void l2_forward_rows(l2_write_job & job);
    void l2_forward_record(l2_write_job & job);
    // [shard] a forwarded write-through job whose owner refused it is written here: the groups and checkpoint states
    // the record names that this box's stores do not hold are read from the peers' stores first
    void l2_local_fallback_copy(l2_write_job & job);
    void fwd_failed(const l2_write_job & job);

    // [shard] the owner's side: a forwarded body (on the serving thread), and its records indexed on the loop
    int  ingest(const std::function<bool(const std::function<bool(const char *, size_t)> &)> & read, std::string & reply);
    void poll_ingest();
    void poll_release();

    struct ingested {
        std::string                 path;
        size_t                      bytes = 0;
        std::vector<cache_group_id> pin_rows;
        std::vector<cache_group_id> pin_ckpt;
    };
    std::mutex            ingest_mtx;
    std::vector<ingested> ingest_done;
    // records whose body was taken and are waiting for poll_ingest(): bounded, a full queue refuses the body
    size_t                ingest_inflight = 0;
    size_t                ingest_done_max = 256; // LLAMA_SERVER_INGEST_QUEUE_MAX

    // [ingest] one forwarded body at a time, streamed through two buffers kept for the next one: the group frames
    // (flushed to the stores when the next does not fit; at least the largest frame) and the record frame
    std::mutex              ingest_run_mtx;
    std::unique_ptr<char[]> ingest_stage;
    size_t                  ingest_stage_cap = 0;
    std::unique_ptr<char[]> ingest_rec;
    size_t                  ingest_rec_cap = 0;

    // [shard] what this box already forwarded and the owner took: a later forward names these instead of sending
    // them again (the owner's index as listed here lags until the next miss re-lists it). Bounded in bytes and
    // age: the owner treats a re-send as a no-op (groups dedup in the store, an existing record answers "ok
    // exists"), so an expired entry costs nothing and neither set can grow for the process's life
    struct fwd_sent_entry { cache_group_id id; int64_t t_us; size_t bytes; };
    struct fwd_rec_entry  { std::string key; int64_t t_us; size_t bytes; };
    mutable std::mutex                 fwd_mtx;
    mutable std::set<cache_group_id>   fwd_sent;
    mutable std::deque<fwd_sent_entry> fwd_sent_fifo;
    mutable size_t                     fwd_sent_bytes = 0;
    mutable std::set<std::string>      fwd_records;
    mutable std::deque<fwd_rec_entry>  fwd_records_fifo;
    mutable size_t                     fwd_records_bytes = 0;
    size_t  fwd_bytes_cap = 8ull << 20;       // per set, LLAMA_CACHE_FWD_BYTES
    int64_t fwd_window_us = 3600ll * 1000 * 1000; // LLAMA_CACHE_FWD_WINDOW_S
    bool fwd_has(cache_pack_store * owner_store, const cache_group_id & id) const;
    // under fwd_mtx: drop entries past the window or the byte cap, then answer/mark. Called on every forward
    void fwd_prune_locked() const;
    bool fwd_sent_has_locked(const cache_group_id & k) const;
    bool fwd_record_has_locked(const std::string & key) const;
    void fwd_sent_mark_locked(const cache_group_id & k);
    void fwd_record_mark_locked(const std::string & key);
    void fwd_clear_locked();

    // [shard] the owner directory a job for this prompt is forwarded to, "" when this box writes it
    std::string forward_of(const server_prompt & prompt) const {
        return peer_forward && cache_vfs_remote(prompt.owner) ? prompt.owner : std::string();
    }
    // [wear] the newest checkpoint depth whose state the store holds for this conversation, where
    // --cache-tier-ckpt-tokens counts from
    int stored_ckpt_depth(const server_prompt & prompt) const;

    //
    // [l2-wear] the tier's own write accounting: what the bytes are and what made them be written. Every counter
    // is cumulative from process start and every read is a snapshot under one lock, so nothing here can be lost
    // by a log line being missed - /metrics carries the same figures
    //
    std::atomic<uint64_t> wear_kind[L2_WEAR_KIND_COUNT]            = {};
    std::atomic<uint64_t> wear_trigger[L2_WEAR_TRIGGER_COUNT]      = {};
    std::atomic<uint64_t> wear_ckpt_uses[L2_WEAR_CKPT_DEPTH_COUNT] = {};
    std::atomic<uint64_t> wear_records{0};
    // [shard] bytes this box sent to a conversation's owner instead of writing them
    std::atomic<uint64_t> wear_forwarded{0};
    // [rewrite-loop] saves that found their identical record on disk and wrote nothing
    std::atomic<uint64_t> wear_rewrites_skipped{0};

    //
    // [tip] tip records under a disk-write budget (--cache-tier-tip-records). The budget counts every byte the tier
    // wrote or forwarded in the last tip_window_us, so a tip record only spends what the other triggers left
    //
    bool    tip_records       = false;
    size_t  tip_budget_bytes  = 0;     // 0 = no cap on bytes
    int64_t tip_window_us     = 600ll * 1000 * 1000;
    double  tip_mib_per_token = 0.0;   // 0 = no cap per token
    int64_t tip_idle_us       = 30ll * 1000 * 1000;
    std::atomic<uint64_t> tokens_processed{0}; // prompt and generated tokens, fed by the server
    std::deque<std::pair<int64_t, std::pair<uint64_t, uint64_t>>> tip_samples; // t, written, tokens
    uint64_t tip_granted = 0;
    uint64_t tip_refused = 0;

    uint64_t written_total() const {
        uint64_t res = wear_forwarded.load();
        for (int i = 0; i < L2_WEAR_KIND_COUNT; i++) {
            res += wear_kind[i].load();
        }
        return res;
    }

    //
    // [spill-cost] LLAMA_SERVER_SPILL_COST=1: three gates on every write to the disk tier, from Strata's SpillCost,
    // TRT-LLM's retention priority and FastAsFuck's write budget. (1) An entry whose retention priority is under the
    // offload threshold never goes down: a one-shot request's state stays RAM-only. (2) A write whose entry would
    // re-prefill cheaper than 1.25x the measured disk round trip is cheaper to lose than to write. (3) An hourly
    // budget on the bytes the tier writes (LLAMA_SERVER_SPILL_BUDGET_MIB_H, 0 = none). Every refusal is counted
    // here and in the wear snapshot. Cache contents only: what is written restores exactly as before
    //
    bool     spill_cost           = false;
    uint64_t spill_budget_bytes_h = 0;    // 0 = no budget
    int      spill_min_retention  = 30;   // 0..100: the offload threshold
    // the measured rates, blended toward each sample as SpillCost does: prompt tokens per ms of prefill (learned
    // from passes of at least SPILL_COST_MIN_PREFILL tokens), bytes per ms of record write, bytes per ms of read
    double   spill_pref_tok_per_ms    = 2.0;
    double   spill_write_bytes_per_ms = 1.0e6;
    double   spill_read_bytes_per_ms  = 1.0e6;
    // samples behind each rate: the first one replaces the default outright, later ones blend into it
    uint64_t spill_n_pref  = 0;
    uint64_t spill_n_write = 0;
    uint64_t spill_n_read  = 0;
    mutable std::mutex spill_cost_mtx;
    std::deque<std::pair<int64_t, uint64_t>> spill_budget_hist;   // (t_us, bytes granted), the last hour
    uint64_t spill_budget_used = 0;
    uint64_t spill_budget_epoch = 0;                              // bumps when a grant leaves the window
    // [spill-cost] a refusal remembered per entry, so a boundary no gate will pass is not rebuilt and priced every
    // pass. Cleared when the conversation returns, when the measured rates move by more than a margin, or when the
    // budget window turns
    struct spill_refusal_entry {
        uint64_t conv_key     = 0;
        int      gate         = -1;
        int      n_tokens     = 0;   // the extent the refusal was about: a later write of another one is not it
        int64_t  t_us         = 0;
        uint64_t budget_epoch = 0;
        double   pref         = 0.0;
        double   wr           = 0.0;
        double   rd           = 0.0;
    };
    std::unordered_map<uint64_t, spill_refusal_entry> spill_refusals;
    std::atomic<uint64_t> spill_refused[L2_GATE_COUNT]   = {};
    std::atomic<uint64_t> spill_refused_n[L2_GATE_COUNT] = {};
    int64_t  spill_refused_log_us[L2_GATE_COUNT] = {};

    // [shutdown-flush] the flush a process makes on its way out writes what it can in the time it has: set for the
    // length of flush_prompt_cache(exiting). While it runs the write gates are off (a shutdown write is the last
    // chance, not a choice between writes), and past shutdown_deadline_us no new write is started
    bool    shutdown_flush        = false;
    int64_t shutdown_deadline_us  = 0;   // 0 = no bound
    bool    shutdown_out_of_time() const { return shutdown_deadline_us != 0 && ggml_time_us() > shutdown_deadline_us; }
    // [shutdown-bound] the stop's own deadline, set when the stop begins: the write drain and the writer's join at
    // exit are bounded by it, and what they leave in flight is logged
    int64_t stop_deadline_us      = 0;   // 0 = no bound

    // [shutdown-flush] no reap, budget trim, supersession or release may unlink the entry a sequence's uid names: it is
    // a parked task's only copy, and a longer record of its prefix does not hold a hybrid model's state at that depth
    bool    shutdown_keep        = false;
    std::function<bool(uint64_t)> uid_held;
    bool entry_held_by_sequence(uint64_t uid) const {
        return uid != 0 && uid_held && uid_held(uid);
    }
    // [shutdown-flush] the entry of `uid` is still in the tier and its record is on disk (or resident and about to
    // be spilled): what a suspended sequence with no host copy needs confirmed before the process exits
    bool uid_on_disk(uint64_t uid) const;

    // [spill-cost] the measurements the gates learn from. Each is ignored until the flag is on
    void spill_cost_saw_prefill(int n_tokens, double ms);
    void spill_cost_saw_write(size_t bytes, double ms);
    void spill_cost_saw_read(size_t bytes, double ms);
    // true: the write may go down. false: one gate refused it, counted and (now and then) logged
    bool spill_write_ok(const server_tokens & tokens, int n_key, int n_tokens, size_t bytes, uint8_t retention);
    // true while a refusal of this entry is still in force, so the caller returns before rebuilding or pricing it
    bool spill_write_refused(const server_tokens & tokens, int n_key, uint8_t retention);
    // the same answer for an entry key a caller kept from an earlier refusal: no hashing of the prompt
    bool spill_key_refused(uint64_t key, uint8_t retention, int n_tokens = -1);
    // the key of the entry the gates refused on this thread since the last take, 0 if none
    static uint64_t spill_refused_key_take();
    // the conversation returned: forget what the gates refused on any entry of it
    void spill_refusal_forget(const server_tokens & tokens);
    bool spill_cost_worth(int n_tokens, size_t bytes);
    bool spill_budget_take(size_t bytes);

    // may a tip record be written now? Logs the first refusal of a run of them
    bool tip_allowed();
    std::atomic<uint64_t> wear_records_never_read{0};
    std::atomic<uint64_t> wear_bytes_never_read{0};

    void wear_add(int kind, int trigger, size_t bytes) {
        if (bytes > 0) {
            wear_kind[kind]    += bytes;
            wear_trigger[trigger] += bytes;
            wear_class[l2_wear_batch ? 1 : 0] += bytes;
        }
    }

    // [ram-first] bytes written by class (0 interactive, 1 batch), restores by where the bytes came from, and the
    // RAM-tier entries let go without a write
    std::atomic<uint64_t> wear_class[2]       = {};
    std::atomic<uint64_t> restores_ram{0};
    std::atomic<uint64_t> restores_disk{0};
    std::atomic<uint64_t> ram_dropped{0};
    std::atomic<uint64_t> ram_dropped_bytes{0};
    std::atomic<uint64_t> periodic_writes{0};
    std::atomic<uint64_t> ram_evicted_written{0};
    void wear_record_erased(bool read_by_restore, size_t bytes) {
        if (!read_by_restore) {
            wear_records_never_read++;
            wear_bytes_never_read += bytes;
        }
    }
    // a restore resumed from `depth_from_newest`: 0 is the entry's newest checkpoint. The distribution is what
    // says whether keeping more than one checkpoint pays for itself
    void wear_ckpt_used(int depth_from_newest) {
        const int slot = depth_from_newest <= 0 ? L2_WEAR_CKPT_NEWEST
                       : depth_from_newest == 1 ? L2_WEAR_CKPT_SECOND
                       : depth_from_newest == 2 ? L2_WEAR_CKPT_THIRD
                       : L2_WEAR_CKPT_DEEPER;
        wear_ckpt_uses[slot]++;
    }
    server_l2_wear wear_snapshot() const {
        server_l2_wear w;
        for (int i = 0; i < L2_WEAR_KIND_COUNT; i++) {
            w.kind[i] = wear_kind[i].load(std::memory_order_relaxed);
        }
        for (int i = 0; i < L2_WEAR_TRIGGER_COUNT; i++) {
            w.trigger[i] = wear_trigger[i].load(std::memory_order_relaxed);
        }
        for (int i = 0; i < L2_WEAR_CKPT_DEPTH_COUNT; i++) {
            w.ckpt_uses[i] = wear_ckpt_uses[i].load(std::memory_order_relaxed);
        }
        for (int i = 0; i < L2_GATE_COUNT; i++) {
            w.refused[i]   = spill_refused[i].load(std::memory_order_relaxed);
            w.refused_n[i] = spill_refused_n[i].load(std::memory_order_relaxed);
        }
        w.records            = wear_records.load(std::memory_order_relaxed);
        w.records_never_read = wear_records_never_read.load(std::memory_order_relaxed);
        w.bytes_never_read   = wear_bytes_never_read.load(std::memory_order_relaxed);
        w.class_bytes[0]     = wear_class[0].load(std::memory_order_relaxed);
        w.class_bytes[1]     = wear_class[1].load(std::memory_order_relaxed);
        w.restores_ram       = restores_ram.load(std::memory_order_relaxed);
        w.restores_disk      = restores_disk.load(std::memory_order_relaxed);
        w.ram_dropped        = ram_dropped.load(std::memory_order_relaxed);
        w.ram_dropped_bytes  = ram_dropped_bytes.load(std::memory_order_relaxed);
        w.periodic_writes    = periodic_writes.load(std::memory_order_relaxed);
        w.ram_evicted_written = ram_evicted_written.load(std::memory_order_relaxed);
        w.ram_budget         = limit_size;
        w.ram_budget_cfg     = limit_size_cfg;
        w.tokens_processed   = tokens_processed.load(std::memory_order_relaxed);
        // the entry list belongs to the loop thread, which is the only caller
        for (const auto & st : states) {
            w.ram_entries++;
            if (st.resident) {
                w.ram_resident++;
                w.ram_resident_bytes += st.size();
            }
            const uint64_t sb = server_sessions_bytes(st.sessions);
            w.sessions_bytes += sb;
            w.sessions_entries += st.sessions.size();
            w.sessions_max_entry_bytes = std::max<uint64_t>(w.sessions_max_entry_bytes, sb);
        }
        w.sessions_log_bytes = sessions_log_bytes;
        {
            std::lock_guard<std::mutex> lk(fwd_mtx);
            w.fwd_sent_bytes      = fwd_sent_bytes;
            w.fwd_sent_entries    = fwd_sent.size();
            w.fwd_records_bytes   = fwd_records_bytes;
            w.fwd_records_entries = fwd_records.size();
        }
        w.ckpt_inline_bytes      = l2_ckpt_inflight_bytes.load(std::memory_order_relaxed);
        w.ckpt_inline_peak_bytes = l2_ckpt_inflight_peak.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(owner_now_mtx);
            w.owner_now_bytes = owner_now_bytes;
        }
        return w;
    }
    // the [l2-wear] line, and the same figures for a test that would rather read them than parse a log line
    std::string wire_line() const;
    std::string wear_line() const;
    // the writer's own thread, between jobs: a punch the request thread had to leave for a pass in flight runs
    // here, where the write lock is free, instead of at whatever pass looks next
    void punch_pending_now();
    void poll_writes();                                   // apply finished writes (server thread)
    // block until this entry's write has landed. false: the entry left the list while the poll ran, so the
    // caller's reference is dead and it must stop reading it
    bool wait_write(server_prompt_cache_state & state);
    // drop the entries an erase() had to leave in the list. run where nothing holds one
    void sweep_dropped();
    bool wait_writes(int64_t deadline_us = 0);           // block until nothing is in flight; false past the bound
    // [shutdown-bound] what is still queued, in flight or waiting to be applied, for the stop's log
    std::string writes_in_flight_report() const;
    size_t pending_release_bytes()  const;                // RAM that in-flight spills will release
    size_t pending_release_tokens() const;

    //
    // [mover] the read side, off the server thread.
    //
    // A restore used to read the record on the loop: the file, its checkpoint states and the row groups,
    // with `restore_yield` draining the task queue between units - which services HTTP and never gives the
    // GPU back to another conversation. The read now runs on `mover_thread` into staging buffers, and the
    // loop installs from them when the job says it is done; the loop keeps only the llama_* install calls
    // (llama_context is not thread-safe) and the metadata commit.
    //
    // Staging is pinned where the device offers a pinned host buffer type (CUDA), so the install is a
    // device-to-device-rate copy rather than a bounce through pageable memory; on a CPU-only build there is
    // no such type and it is plain aligned memory.
    struct l2_fetch_job;
    std::vector<std::thread>                    mover_threads;   // a small pool: two restores read at once
    std::mutex                                  mover_mtx;
    std::condition_variable                     mover_cv;
    std::deque<std::shared_ptr<l2_fetch_job>>   mover_queue;
    std::vector<std::shared_ptr<l2_fetch_job>>  mover_live;     // submitted, not yet claimed by the loop
    size_t                                      mover_done   = 0; // completed jobs the loop has not polled
    size_t                                      queue_bytes  = 0; // what the queued, unstarted jobs reserved
    std::atomic<bool>                           mover_stop{false};
    // [mover] what the staging is holding: every live job's bytes, the cap it may reach, and how long a
    // finished read nobody installed is kept before it is dropped. The staging is host RAM a restore holds
    // while it waits, so it is counted - against a share of the RAM tier, and bounded
    std::atomic<size_t>                         stage_bytes{0};
    size_t                                      stage_bytes_cap = 0;
    int64_t                                     stage_ttl_ms    = 2000;
    std::atomic<size_t>                         stage_bytes_peak{0};
    int64_t                                     t_last_prune_ms = 0;
    // [restore-slice] the grouped installs running across loop passes, the next key, and how many have ended but
    // not been polled. A job holds its entry (`loading`) and its seat for as long as it is here
    struct l2_install_job;
    std::vector<std::unique_ptr<l2_install_job>> install_live;
    uint64_t                                    install_seq  = 0;
    size_t                                      install_done = 0;
    uint64_t                                    install_dropped_total = 0;   // installs dropped for a gone task
    uint64_t                                    install_cancelled_total = 0; // [queue-pos] its client cancelled it
    void stage_release(const std::shared_ptr<l2_fetch_job> & job);   // give a job's bytes back, once
    void prune_fetches();                                            // drop reads nobody can install (server thread)
    // does a deferred task still carry this read's key? The queue answers; without it a finished read is kept
    // until its record leaves the index, which a cancelled task never does
    std::function<bool(uint64_t)> task_waiting;
    // [row-prefetch] is the task this read-ahead was started for still waiting? A cancelled or answered task's
    // read-ahead gives the arena back at once instead of at the TTL
    std::function<bool(int)> task_waiting_id;
    // [queue-pos] did the task that asked for this key go because its client cancelled? Not a lost restore then
    std::function<bool(uint64_t)> task_cancelled;
    // [mover] a finished read has to bring the loop back: a deferred task waits for it, and with every seat
    // idle nothing else would run update_slots() to notice. Set by the server to post a NEXT_RESPONSE
    std::function<void()>                       fetch_wake;
    // [writer] the same for a finished write: poll_writes runs on an update only, so a write that lands while
    // every seat is idle is not applied until the next request - its buffers mapped and its entry still "writing"
    std::function<void()>                       write_wake;

    void mover_worker();
    // [queue-pos] the streaming task the server is asking for right now; a read or an install started for it reports
    // its progress there. Set and cleared by the server around one call, on the loop
    std::shared_ptr<server_task_watch> watch_next;
    // the identity of a record, for matching a finished read against the entry that asked for it
    static uint64_t fetch_key(const server_prompt_cache_state & state);
    // start and stop the mover thread. Started once the cache is set up. The staging is plain host memory: the
    // device's pinned host buffer type is resolved by the server but not used until the install-from-pinned step
    void start_mover();
    void stop_mover();
    // the fetch for this entry: the one in flight, the one that finished, or null. Asked by load() before a
    // restore, so an entry is read at most once per generation
    std::shared_ptr<l2_fetch_job> find_fetch(const server_prompt_cache_state & state) const;
    // start reading this entry's record off the loop. Returns the job, in flight or already done
    std::shared_ptr<l2_fetch_job> submit_fetch(const server_prompt_cache_state & state, int want_depth = -1);
    // the same, for a caller that only needs the key (0: no room in the staging, the read stays on the loop)
    uint64_t submit_fetch_key(const server_prompt_cache_state & state);
    // how many fetches finished since the last call (server thread): each one may have a deferred task
    // waiting for it, and the queue re-queues that task by itself when it is asked
    size_t poll_fetches();
    // is the read this task is waiting for done (and good)? Asked by the queue while a seat is handed out
    bool fetch_ready(uint64_t key) const;
    // forget a finished fetch whose entry is gone (an eviction, a rewrite, a shutdown)
    void drop_fetch(const std::shared_ptr<l2_fetch_job> & job);

    // how much resident RAM may sit in entries queued for the disk and still count as made room: a spill frees
    // nothing until its file lands, so a writer that is behind must not be handed the whole tier to queue
    // [ram-first] a budget the operator sized to the box must not grow by half again while the writer drains
    size_t pending_release_cap() const {
        return ram_first ? std::min<size_t>(limit_size / 2, 8ull << 30) : limit_size / 2;
    }

    // whether the RAM tier holds enough of its limit that an idle sleep would reclaim something worth the
    // reload it costs: >= 3/4 of the limit, and only when a limit is set. draining a few-GiB cache against
    // an 80-GiB budget evicts the only resident conversation for nothing
    bool under_ram_pressure() const {
        return limit_size > 0 && size_mapped() * 4 >= limit_size * 3;
    }

    // sanitized model tag + fingerprint, e.g. "tinyllama_2-3fa1...". part of every spill file name, so two
    // models can share a disk_dir and their entries can never be mistaken for each other
    std::string model_key = "unknown";

    // [lora-id] the adapter config the disk tier holds, fixed at startup and named by model_key: records, packs and
    // peers carry this one only. A state made under another config lives in RAM and is never written
    server_lora_id disk_lora;

    // a state under disk_lora may be written; logs the first refusal of each other config
    bool disk_lora_ok(const server_prompt & prompt) const;

    // [shard] other keys this model's records and packs were written under: read, superseded and reaped like the
    // key's own, never written. The path key, under --cache-tier-model-key content
    std::vector<std::string> model_key_aliases;

    // the record-name prefix `name` starts with: `prefix` (this key's) or an alias's, "" when neither
    const std::string & l2_record_prefix(const std::string & name, const std::string & prefix) const;
    mutable std::vector<std::string> alias_prefixes_;

    // [shard] a conversation restored from another box's records is forwarded to that box instead of written here
    bool peer_forward = false;

    // [shard] how many named checkpoint states a restore over the network fetches, deepest first. -1 = all
    int32_t peer_ckpt_max = 1;

    // [shard] --cache-tier-peer-ckpt-lcp: the states fetched are the ones at or below the request's divergence
    bool peer_ckpt_lcp = false;

    // [shard] --cache-tier-peer-whole: whole-state records (no row groups) follow the shard rules too - forward to the
    // owner, takeover release, divergence-picked states on a staged fetch
    bool peer_whole = false;

    // [shard] --cache-tier-peer-fallback: a forward the owner does not take makes this box the owner
    bool        peer_fallback = false;
    // [shard] --cache-tier-peer-forward-batch-mib: the most a forwarded body carries besides its record (0 = no cap)
    size_t      fwd_batch_bytes = 0;
    // [mem-static] a forwarded record goes out as pieces of the job's own buffers, never copied whole
    bool        fwd_zero_copy = false;
    // [stream] grouped write-throughs the strict state arena could not stage, written from the sequence to the disk
    // through the direct-write buffers instead; and the ones told not now because the writer still had work
    uint64_t    n_wt_streamed     = 0;
    uint64_t    bytes_wt_streamed = 0;
    std::atomic<uint64_t> n_wt_stream_busy{0};   // writer passes that found no direct-write buffer
    // [stream] a pass may be read on the writer thread, of a sequence nothing decodes into
    bool                                wt_stream_ok = false;
    std::function<bool(llama_seq_id)>   seq_idle;
    std::set<llama_seq_id>              wt_stream_seqs;   // a pass on its way: the next waits for its landing
    struct wt_stream_landing {
        llama_seq_id                seq = -1;
        server_tokens               tokens;      // the prefix it covers
        std::vector<cache_group_id> groups;
        std::vector<cache_group_id> draft_groups;
        bool                        record = false;
        int                         n_snap = 0;
        int                         ckpt_depth = 0;
    };
    std::vector<wt_stream_landing>      wt_stream_landed;
    // [shard] this box's first --cache-tier-serve URL: what X-Cache-Owner-Now names
    std::string serve_url;

    // [shard] seats whose forward failed for good and entries to write here instead (loop only)
    std::vector<int>      fwd_fallback_seqs;
    // [delta-durable] sequences whose forward the owner did not take (refused, down, timed out), whatever the fallback flag
    std::vector<int>      fwd_refused_seqs;

    // [release-retry] a release the old owner did not take (restarting, down) is asked again from a thread of its own,
    // with a backoff, for an hour: otherwise its record stays behind as an orphan on that box
    struct release_retry_entry {
        std::string owner;
        std::string name;
        int64_t     next_us = 0;
        int64_t     first_us = 0;
        int         tries   = 0;
    };
    std::mutex                       release_retry_mtx;
    std::condition_variable          release_retry_cv;
    std::vector<release_retry_entry> release_retry;
    std::thread                      release_retry_thr;
    bool                             release_retry_stop = false;
    void release_retry_add(const std::string & owner, const std::string & name);

    // [delta-c] the request's shared prefix with the RAM entry load() installs: below the entry's end the request is
    // another conversation, and the entry stays (-1: unknown, the entry moves into the seat as before)
    int commit_lcp = -1;
    std::vector<uint64_t> fwd_fallback_uids;
    std::map<int, int>    fwd_conflicts;   // 409s in a row per seat: one is a resend, two is a fallback

    // [shard] conversations this box took over after a failed forward, for the X-Cache-Owner-Now header. Read on
    // the HTTP threads, written on the loop
    struct owner_now_entry {
        server_tokens tokens;
        std::string   was;
        int64_t       t_us = 0;
    };
    mutable std::mutex           owner_now_mtx;
    std::list<owner_now_entry>   owner_now;
    size_t                       owner_now_bytes = 0;      // token list bytes held by the entries
    size_t                       owner_now_cap_bytes = 4ull << 20; // LLAMA_CACHE_OWNER_NOW_BYTES
    void        note_owner_now(const server_tokens & tokens, const std::string & was);
    // "" when the request is not one of them; else this box's URL, and `was` the old owner
    std::string owner_now_for(const server_tokens & tokens, std::string & was) const;

    // an mmproj is loaded: needed to deserialize prompt tokens out of a spill file header, since
    // media chunks are only valid with one
    bool has_mtmd = false;

    // write an entry to disk. with release_ram (the default) the entry's bulk leaves RAM once the file lands - the
    // eviction; without, it is a mirror that leaves the entry resident. Either way the entry keeps its copy while
    // the write runs, so a load of an entry mid-spill is served from RAM and not from the file it is waiting for.
    // Returns the bytes handed to the writer (an entry already on disk answers with its file's size), 0 = nothing
    // was staged. `trigger` is what the accounting of [l2-wear] files these bytes under
    size_t spill(server_prompt_cache_state & state, bool release_ram = true, int trigger = L2_WEAR_EVICT);

    size_t mirror(server_prompt_cache_state & state) { return spill(state, /*release_ram*/ false, L2_WEAR_MIRROR); }

    // write-through during prefill. `wt_tokens` is the minimum distance past the seat's written point that makes
    // a chunk worth a write (0 = off); `wt_permit_bytes` caps the host bytes the writer may hold at once, charged
    // at submit and released when the result is applied. 0 = unlimited
    int32_t wt_tokens       = 0;
    size_t  wt_permit_bytes = 0;
    size_t  wt_staged_bytes = 0;

    // [stage-cap] --cache-tier-wt-stage-mib: the most row bytes one pass walks. A snapshot's rows are copied on the
    // server thread, so a pass that would walk GBs of them holds the batch for that long; 0 = no cap
    size_t wt_stage_cap = 0;

    // `--cache-tier-wt-tokens -1`: the boundary comes from this model's sizes, not from a constant. A snapshot's rows
    // are written once (the group list is the cursor) but its non-row state is rewritten at every boundary, so
    // the cadence that pays is where a span's rows are WT_AUTO_RATIO times the record's own bytes. Groups only.
    bool wt_auto = false;

    // the shape of a snapshot a conversation's end, an eviction or a shutdown writes: rows in the packs (grouped)
    // or the whole state in one file. A conversation whose rows cannot be read back from a seat is written whole
    // whatever this says, which is what a tier that survived a restart holds anyway
    bool record_grouped = true;

    // whether the end of a reply writes the conversation down when write-through is off. On: the rows are on disk
    // before the seat can be taken away. Off: one write per conversation, at eviction or at shutdown
    bool write_at_reply_end = true;

    // [wear] the reply-end record covers the conversation's tip (a tail section, not just whole windows), and the
    // release that follows it adopts that file instead of writing the same state a second time. One record per turn
    bool record_at_tip = false;

    // [hold-tip] a conversation's newest prompt-end and reply-end state stays in RAM: no record is written at the end
    // of a turn, the release keeps the state as a resident entry, and the write happens when it leaves RAM - an
    // eviction, the idle clock, an unload or a shutdown. A newer turn whose prompt extends the entry (--cache-tier-respell)
    // replaces it there, so the state the turn wrote is never written at all. Needs the RAM tier: without it there is
    // nowhere to hold one and every write happens as before
    bool hold_tip = false;

    // [wear] a conversation the disk already covers is released with only the rows past its record, and not at all
    // when the record is already as long. Off: the release copies the state whole however much of it is on disk,
    // which is what a tier that evicts it later writes out whole again (--cache-tier-covered-release)
    bool covered_release = true;
    // [wear] an entry written from RAM is split into the row groups a seat would write and deduped against the packs
    // (--cache-tier-spill-grouped). The live contexts describe the blob's layout; asked on the server thread, null asleep
    bool spill_grouped = true;
    std::function<llama_context *(bool dft)> split_ctx;

    // [wear] how long a write-through record waits before its write starts (--cache-tier-wt-delay, in ms). A newer
    // record of the same conversation replaces the waiting one and restarts the clock; an eviction or a shutdown
    // writes it at once through its own path. 0 = write as soon as the boundary is crossed, as before
    int32_t wt_delay_ms = 0;

    // [wear] the shortest prompt that is worth chunking (--cache-tier-chunk-tokens). A chunk is rows a record names
    // anyway, so below this size it is a second copy of a conversation that fits in one record. -1 = no
    // threshold, 0 = never chunk, N = chunk only for a prompt of at least N tokens
    int32_t chunk_tokens = -1;

    // [wear] the safety net: a conversation idle for this long, and not on the disk, is written down
    // (--cache-tier-idle-write-seconds). 0 = off
    int32_t idle_write_ms = 0;

    // [ram-first] see --cache-tier-ram-first. The RAM tier keeps its entries and the disk is written by the
    // periodic checkpointer, before an eviction from RAM, and at shutdown; batch stays in RAM unless asked
    bool    ram_first              = false;
    int64_t disk_interval_ms       = 0;
    int64_t disk_batch_interval_ms = 0;
    int64_t batch_active_ms        = 0;
    bool    batch_drop             = false;
    bool    batch_shutdown_write   = true;

    // [ram-first] the budget follows MemAvailable: limit_size is the budget now, limit_size_cfg is --cache-ram
    size_t  limit_size_cfg = 0;
    size_t  min_free_bytes = 0;
    int     n_low_free     = 0;
    int64_t t_free_check_ms = 0;
    // shrink or grow limit_size toward what the host can give; true when it shrank
    bool    follow_free_memory(int64_t now_ms);
    // whether a check is due and would act: the host is short, or the budget is below --cache-ram
    bool    free_memory_due(int64_t now_ms) const;
    double  disk_bytes_per_ms      = 0.0;   // 0 = periodic writes are not paced
    int64_t t_periodic_next_ms     = 0;
    bool    disk_direct            = true;

    // the interval a conversation of this class waits before the checkpointer writes it, 0 = never
    int64_t disk_interval_for(bool batch) const { return batch ? disk_batch_interval_ms : disk_interval_ms; }
    // whether the pacing allows a periodic write now, and the charge for one that was staged
    bool    periodic_allowed(int64_t now_ms) const { return disk_bytes_per_ms <= 0.0 || now_ms >= t_periodic_next_ms; }
    void    periodic_charge(int64_t now_ms, size_t bytes) {
        periodic_writes++;
        if (disk_bytes_per_ms > 0.0) {
            t_periodic_next_ms = now_ms + (int64_t) ((double) bytes / disk_bytes_per_ms);
        }
    }
    // one RAM-tier entry the checkpointer would write now; false when none is due or pacing holds it
    bool    checkpoint_one(int64_t now_ms);
    // the RAM-tier entry unsaved the longest whose class interval has run out, nullptr when none is
    server_prompt_cache_state * checkpoint_pick(int64_t now_ms, int64_t * unsaved_since = nullptr);
    // the RAM-tier batch victim, idle ones first: written (or released when its record holds it), dropped only
    // with batch_drop. false when no batch entry can go
    bool    evict_batch_one();
    // the disk-only entry of exactly this prompt takes the state back into RAM, its file kept as the copy. nullptr:
    // no such entry, or the tier has no room; the caller fills the buffers
    server_prompt_cache_state * readopt(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft);

    // [wear] how often a new checkpoint STATE may be written past the deepest one the conversation already holds
    // (--cache-tier-ckpt-tokens). -1 = with every record, 0 = only at eviction, N = at most every N tokens
    int32_t ckpt_tokens = -1;

    // the cadence until the first grouped snapshot prices it, and the ratio the price is set at
    static constexpr int32_t WT_AUTO_START = 4096;
    static constexpr int32_t WT_AUTO_RATIO = 2;

    // the row-group window, in tokens. With it set, a write-through snapshot appends the groups of positions it
    // does not already have on disk to append-only packs beside the spill files, and its record names those
    // groups instead of carrying a copy of the whole state. 0 = off. Set by --cache-tier-group-tokens
    int32_t group_tokens = 0;

    // directories another replica writes for this same model: read on a local miss, never written, punched or
    // evicted. Their records are indexed beside ours and their packs are opened read-only
    std::vector<std::string> disk_peers;

    // the peers' stores: read-only, over every peer directory at once, because a peer that is itself a pool puts a record's groups on more than one device. Constructed once and never replaced, because the mover reads through them while the loop re-opens them
    std::unique_ptr<cache_pack_store> peer_rows;
    std::unique_ptr<cache_pack_store> peer_ckpt;
    std::atomic<bool> peer_tried {false};
    // whether each store is usable: the loop sets them when it opens or re-opens, the mover reads them to decide whether a peer record has a store to be read from
    std::atomic<bool> peer_rows_ok {false};
    std::atomic<bool> peer_ckpt_ok {false};
    // the peers' pack files as they looked at the last open, by path: a store sees the packs of the moment it was opened, so a change here says its index is behind the peer
    std::map<std::string, uint64_t> peer_pack_sizes;
    std::string                     peer_stranger_keys; // the foreign keys the last peer listing held, as logged
    // when the peer directories were last listed, in monotonic us (0 = never)
    int64_t peer_listed_us = 0;

    // [peer-index] what the peers' views cost, in bytes: the state objects and the vectors they own. The RAM
    // budget sees only mapped slabs, so this index has a byte cap of its own (--cache-tier-peer-index-mib) and
    // evicts its least recently used views to hold it. A view it evicted is not indexed again until the peer
    // rewrites the record: the mark carries the file's size, so churn costs nothing
    size_t                          peer_index_cap = 0;
    std::map<std::string, uint64_t> peer_evicted;
    size_t peer_index_bytes() const;
    void   trim_peer_index();
    // [index-view] our own records are views too: the same bytes, under their own cap (--cache-tier-own-index-mib),
    // and an own view evicted takes its record with it, as the disk budget's eviction does
    size_t own_index_cap = 0;
    size_t own_index_bytes() const;
    void   trim_own_index();
    // [index-view] the count cap: every view in states is one fixed-size entry, so the index cannot grow past
    // count x entry size. 0 = no count cap; sized at startup from the byte budget and the worst-case entry
    size_t index_entries_cap = 0;
    size_t index_entry_bytes = 0; // worst-case bytes of one view, what the memory plan counts
    size_t index_entries() const;
    void   trim_index_entries();
    // [index-view] the group and checkpoint references an own record's header names, for a record whose view left
    // the index and stayed on disk
    bool l2_unref_record(const std::string & path);
    // the own record files on disk that no view indexes, oldest first
    std::vector<std::pair<int64_t, std::string>> l2_unindexed_records() const;
    // [token-share] what the delta records the entries carry hold: each record's bytes, its window included
    size_t delta_records_bytes() const;
    // [index-view] read a view's record header back into it: the token list the index does not hold. False when
    // the record cannot be read or is no longer the one that was indexed
    bool materialize_view(server_prompt_cache_state & st);
    // [index-view] a lookup that materialized a view leaves it as the index keeps it: a view and lazy records
    void settle_view(server_prompt_cache_state & st);
    // [delta-lazy] read a lazy record's window back from the record file the index read it from. `rec` is one of
    // the header's delta records; false when the file cannot be read or no longer carries that record
    bool hydrate_delta(const std::string & path, const server_delta_record_ptr & rec);
    // [peer-index] the prefix an entry shares with a request: block-exact for a view, exact for our own entries
    int  entry_lcp(const server_prompt_cache_state & st, const server_tokens & tokens) const;
    // [index-view] whether an entry starts with the first n tokens of this prompt. A resident entry is compared token
    // by token; a view holds one hash per block, so a match that ends inside a block counts - the same lower bound
    // entry_lcp reports, read at its block's resolution
    bool entry_shares_prefix(const server_prompt_cache_state & st, const server_tokens & tokens, size_t n_tokens) const;

    cache_pack_store * peer_store(bool ckpt);
    // open the peers' stores now, on the loop: the mover reads through them, and peer_store() must not be the first to open them
    void open_peer_stores();
    // bring the peers' stores up to date with the packs and journal bytes the peer added since the last look
    void refresh_peer_stores(size_t & n_groups);
    // open the peers' stores if they are not open at all, for the paths that do not refresh
    void open_peers();

    // how often a prefix lookup that misses may re-list the peers' directories, in ms (--cache-tier-peer-refresh-ms). 0 = the peers are listed once, at startup
    int32_t peer_refresh_ms = 0;

    // re-list the peers' directories: index the records written since the last listing, drop the views whose file
    // the peer has reaped, and read back the groups the peer added to its packs. True when the index changed, so
    // the caller looks again instead of prefilling. `force` runs past the rate limit: a read that found its
    // peer's file gone is the one moment the next listing is guaranteed to say something new
    bool refresh_peers(bool force = false);
    // the miss test and the rate limit, then refresh_peers(). The caller runs this before it prices a restore, or the price is for an entry the peers have already replaced
    void refresh_peers_for(const server_tokens & tokens_new, const std::string & owner_hint = "");
    // adopt one peer record's header into the index, the entry index_disk() would have built for it. False when the file is not (yet) a record this process can read
    bool index_peer_record(const std::string & path, size_t bytes, int64_t t_last_used, std::string * why = nullptr);
    // [delta-peer] a peer named a record file on its disk: read and indexed here now, so a lookup finds it even when
    // this box's own listing of the peers did not. `why` says what refused it
    bool fetch_peer_record(const std::string & path, std::string & why);

    // where a conversation's newest record ends and whether a pass wrote one. In and out: the caller keeps it per
    // seat, the pass reads it to decide whether another record is due and sets it when it writes one
    struct wt_record {
        int  n_recorded = 0;
        bool written    = false;
    };

    // the distance past the newest record that makes another one worth writing, in tokens. 0 = every pass. Set
    // by --cache-tier-record-tokens: the rows are written once, the record's non-row state is not
    int32_t record_tokens = 0;

    // the group store, opened by open_packs() when the window and the disk tier are both set. Null when the
    // feature is off, which is every path that is not a group write-through
    std::unique_ptr<cache_pack_store> packs;

    // open the pack store over disk_dir for this model. Called once at startup, after model_key is known; a
    // store that cannot be opened is a logged failure and write-through falls back to whole-state snapshots
    bool open_packs(std::string & err);

    // the store for checkpoint states: a second pack store over the same directory under its own file prefix,
    // holding each state once by content. A record then names them instead of carrying them. Opened whenever
    // there is a disk tier, whatever the row-group setting; without one a record carries the states inline
    std::unique_ptr<cache_pack_store> packs_ckpt;
    bool open_ckpt_store(std::string & err);

    // [ckpt-tier] keep only the newest checkpoint state of a live conversation (and its pinned preamble rung) in the
    // arena; an older one goes to packs_ckpt and its slab comes back. A cut reads a tiered state back on demand.
    // The policy is set from --cache-tier-ckpt-tier; without the checkpoint store it does nothing
    bool ckpt_tier_enabled = false;
    // the store entries this process holds a pin on: the state of a tiered checkpoint that no record names yet must
    // not be punched. Reconciled against the live checkpoints on the loop; poll_writes adds what a tier write landed
    std::set<cache_group_id> ckpt_tier_pins;
    bool ckpt_tier_on() const { return ckpt_tier_enabled && packs_ckpt != nullptr && l2_ckpt_named_records(); }
    // move a checkpoint's target state to the store (write it if the store lacks it) and give its arena slab back
    // when the bytes are there. Server thread only. False when nothing was done (no store, no resident state).
    // `allow_write` is the --cache-tier-ckpt-tokens cadence: a state the store lacks is written only when it is due
    bool tier_ckpt(const std::shared_ptr<const common_prompt_checkpoint> & c, bool allow_write = true);
    // the deepest checkpoint state of this prompt the store holds, for the tier pass's write cadence: the tiered
    // descriptors are looked up by their hash and `hint` is the depth the record path last wrote, so no state
    // bytes are hashed here (the pass runs once a second)
    int ckpt_stored_depth(const server_prompt & p, int hint) const;
    // [ckpt-tier] whether the store still holds this tiered state's bytes (the disk budget may have dropped them)
    bool ckpt_tier_holds(const common_prompt_checkpoint & c) const;
    // [shutdown] drop the checkpoint-tier writes still queued: the arena goes with the process and the flush writes
    // the states its records need, so a queued state copy must not hold the shutdown behind it
    void drop_queued_tier_writes();
    // read a tiered checkpoint's target state back into an arena buffer, verifying the hash. Throws
    // common_state_buf_full when the arena has no room ("not now"): the caller skips or prefills, never a malloc
    bool ckpt_read_back(const common_prompt_checkpoint & c, common_state_buf & out, std::string & err);
    // make a tiered checkpoint resident again (a pin moved onto it): reads the state back and attaches it
    bool ckpt_make_resident(const std::shared_ptr<const common_prompt_checkpoint> & c, std::string & err);
    // hold the store entry of every tiered checkpoint the caller still keeps, and let go of the ones gone
    void ckpt_tier_sync(const std::vector<cache_group_id> & desired);
    // [ckpt-tier] what the tier did: states tiered (bytes), reads back (bytes, time), and the refusals by reason
    std::atomic<uint64_t> n_ckpt_tiered{0}, bytes_ckpt_tiered{0}, n_ckpt_tier_fail{0};
    // the bytes of the tier writes queued or in flight, charged against the disk budget before they land
    std::atomic<uint64_t> ckpt_tier_pending_bytes{0};
    std::atomic<uint64_t> n_ckpt_readback{0}, bytes_ckpt_readback{0}, n_ckpt_readback_refused{0}, n_ckpt_readback_fail{0};
    std::atomic<uint64_t> us_ckpt_readback{0};

    // whether a snapshot of this context should be written as groups: the window, an open store, and a model
    // whose serializer can produce a position window at all
    bool groups_enabled(llama_context * ctx_tgt) const;

    // stage a snapshot of a live sequence's state at `n_tokens` prompt tokens and queue it to the disk tier.
    // The seat keeps its KV: the entry holds only the tokens that name the file. Returns 0 when the chunk was
    // skipped (no disk tier, permit exhausted, unserializable tokens) and the caller retries at the next boundary
    // the whole-state form, one file. `from_seat` is the caller that has no RAM tier to hold the state and reads it
    // straight out of the seat: with write-through off nothing else writes this shape
    size_t write_through(const server_prompt & prompt, int n_tokens, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
                         int ckpt_tokens = -1, int recorded_ckpt = 0, int * chosen_ckpt = nullptr, bool from_seat = false,
                         int trigger = L2_WEAR_PER_TURN);

    // the group form of the above: the groups past `groups_in` go through the position-window serializer into
    // the pack store and the record names them; an empty hash in `groups_out` is a window that held no rows.
    // `tail` writes the rows up to the prompt end into the record, so a released tip stays grouped. The chunk cap
    // bounds only the backlog: windows whole at the seat's last pass (`n_whole_prev`, -1 = all of them) and still
    // unwritten, never the ones the pass itself made whole. The draft context's rows are groups too, carried in
    // `draft_in` / `draft_out` window for window with the target's; a draft that cannot be windowed leaves them
    // untouched and rides in the record whole. A tip record whose windows exceed wt_stage_cap stages the first of
    // them as a rows-only chunk (`rec` stays unwritten, `groups_out` advances); with `split_tail` off it stages nothing
    size_t write_through_groups(const server_prompt & prompt, int n_tokens,
                                const std::vector<cache_group_id> & groups_in,
                                llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id,
                                std::vector<cache_group_id> & groups_out, bool tail = false, int chunk_windows = 0,
                                int n_whole_prev = -1, const std::vector<cache_group_id> & draft_in = {},
                                std::vector<cache_group_id> * draft_out = nullptr, wt_record * rec = nullptr,
                                int trigger = L2_WEAR_PER_TURN, int ckpt_tokens = -1, int recorded_ckpt = 0,
                                int * chosen_ckpt = nullptr, bool split_tail = true);

    // how many windows one write-through call covers: the model's own window cost against a byte budget, so a seat
    // that is far behind its list walks the distance in chunks instead of one copy of the conversation.
    // LLAMA_SERVER_L2_WT_CHUNK_WINDOWS pins it, which is how a test asks for a walk without sizing a model to it
    int wt_chunk_windows(llama_context * ctx_tgt, llama_seq_id seq_id) const;

    // [keep] name in a record being staged the checkpoint states the records of its prefix name and it does not, as
    // metadata-only checkpoints of `prefix` (the record's own copy, never a seat's), within the record's state budget
    void keep_prefix_ckpts(server_prompt & prefix, std::vector<uint64_t> & sizes, l2_write_job & job) const;

    // true when the file of an entry already on disk holds exactly `prompt`'s state, so saving it is a
    // metadata update instead of another copy. `n_written` is the seat's write-through cursor: the file is
    // trusted for the length the seat itself submitted, for nothing longer or shorter
    bool adopt_disk_copy(const server_prompt & prompt, int n_written);

    // what the records already on disk hold of a conversation: how far its prefix goes, and the row groups the
    // record that holds it names. `covered` is 0 when nothing records it, so nothing here has to be written again
    struct l2_cover {
        int covered = 0;
        // empty unless the record's own lists agree window for window, which is what a caller may continue from
        std::vector<cache_group_id> groups;
        std::vector<cache_group_id> draft_groups;
    };

    // the longest prefix of `prompt` a record on disk holds, ignoring `exclude` (the entry asking about itself)
    l2_cover covered_by(const server_prompt & prompt, const server_prompt_cache_state * exclude = nullptr) const;

    // a landed record of exactly these tokens that carries every checkpoint state the prompt holds: writing the prompt
    // again would add no row and no state
    bool record_holds(const server_prompt & prompt, bool count_writing = false) const;
    // [arena] whether a landed record of this conversation (its tokens a prefix of the prompt's) carries the state of
    // the checkpoint at `n_tokens`: the RAM copy is then a second one, and a restore reads it back from the record
    bool ckpt_carried(const server_prompt & prompt, int64_t n_tokens) const;

    // what restoring this entry would read: its payload plus the row groups it names (sizes from the pack
    // index, nothing is read). spill_bytes is 0 for a RAM-tier entry and misses grouped rows
    size_t bytes_to_restore(const server_prompt_cache_state & st);

    // [probe] the depth a request whose common prefix with this entry is `lcp` would actually resume from:
    // the entry's tip when the request reaches it, else the deepest checkpoint the entry carries (a
    // recurrent state cannot be rewound to an arbitrary position). The same function the loader ranks by,
    // exposed read-only so POST /v1/cache/probe reports what a restore would do rather than the raw prefix
    int restorable_depth(const server_prompt_cache_state & state, int lcp) const;

    // the entry a launch would take for this prompt, from an empty seat. Read-only, and quiet: used to submit a
    // deferred task's read at the moment it is deferred, so reads run in parallel instead of one per seat handover
    const server_prompt_cache_state * best_for(const server_tokens & tokens, const server_lora_id & lora) const;

    // [probe] what a launch would do with a prompt, priced from an empty seat: the entry it takes, or the
    // closest one it refused, and the depth a restore resumes from. A ratio of matched tokens to prompt
    // tokens cannot tell a restore from a coincidence (a template preamble matches another template
    // preamble), so the probe answers with these numbers rather than with the raw prefix
    struct l2_choice {
        bool  taken         = false;  // an entry passed the launcher's rules
        int   entry_tokens  = 0;      // size of the entry the numbers are for
        int   lcp           = 0;      // tokens the request and that entry share from the front
        int   reuse         = 0;      // depth a restore resumes from; 0 unless taken
        float f_keep        = 0.0f;   // lcp / entry_tokens: how much of the entry survives
        float f_sim         = 0.0f;   // lcp / request tokens: how much of the request is covered
        bool  would_restore = false;  // taken, and a load would install the state at `reuse`
    };

    // price a request against the cache without running it: find_better with the same empty seat best_for
    // uses, plus the one refusal load() adds on top of the ranking (a recurrent state written at an entry's
    // tip has no position for a request that does not go past it). ctx_tgt may be null, which prices a
    // non-recurrent model
    l2_choice probe_choice(const server_tokens & tokens, const server_lora_id & lora,
                           llama_context * ctx_tgt) const;

    // a spilled state comes back in units of this many MiB, and `restore_yield` runs each unit with the task
    // queue drained around it, so a multi-gigabyte read does not hold the server thread for its whole length.
    // unit 0 = read it in one go; no callback = run the unit inline
    int32_t restore_unit_mib = 0;
    std::function<void(const std::function<void()> &)> restore_yield;

    // how many bytes of checkpoint state one spill file may carry (0 = metadata only), and how many at most.
    // The newest win: the reuse loop looks for the deepest checkpoint below where the next request diverges.
    // On a recurrent model a checkpoint is a full copy of the state, not a slice of KV, so the count is the bound.
    size_t spill_ckpt_bytes = 0;
    int    spill_ckpt_max   = 8;

    // [cache-trail] carry the checkpoint states the local store lacks too, not only name the ones it holds
    // (--cache-tier-carry-ckpt-trail). Without it a record keeps the newest state alone, and a replica's own store
    // is empty of the trail a peer brought, so the next hop has no state below the divergence to resume from
    bool carry_ckpt_trail = false;

    // [budget] whether the ceiling may take a resume point no record gives back (--cache-tier-shed-unwritten-ckpt)
    bool shed_unwritten = false;

    // [wear] how many of a superseded record's checkpoint states the successor holds for it (0 = none). See
    // server_prompt_cache_state::ckpt_trail
    int32_t ckpt_trail_keep = 0;

    // [wear] a closed --cache-tier-ckpt-tokens gate names the states the store holds instead of dropping the trail
    bool ckpt_interval_names = true;

    // [wear] how many row groups of a superseded record the successor holds for it (0 = none). See
    // server_prompt_cache_state::wt_trail
    int32_t wt_trail_keep = 0;

    // [near-superseded] how much of an older record's own tokens a longer record must cover for the older one to be
    // a stale depth of it (0 = off: exact prefixes only), and the least number of tokens that may be covered
    int32_t near_superseded_pct        = 95;
    int32_t near_superseded_min_tokens = 1024;

    // [near-superseded] whether `lcp` tokens shared with a record of `n_older` tokens is enough. The older record's
    // tail past the shared prefix is all a restore of its prompt has left to prefill, so the trade is its tail for
    // its file. `lcp` must come from get_common_prefix() and not from the text alone: an image is not a token nobody
    // compares, it is a chunk id, and two records whose screenshots differ are two conversations
    bool near_superseded(size_t lcp, size_t n_older) const;

    // the dense band at the top of a record's trail: every checkpoint state within this many tokens of the newest
    // is carried, and below it the ladder doubles. One --checkpoint-grid span, because the grid is the depth
    // promise a reader prices in advance; --checkpoint-min-step when the grid is off
    int32_t ckpt_band_tokens = 0;

    // [cache-ladder] whether the shedding rung leaves the entry its MTP draft state (--cache-tier-degrade-keep-draft).
    // With it the entry spills instead, which keeps the draft in its record and costs the RAM the spill frees
    bool degrade_keep_draft = true;

    // shed one rung of fidelity from `state`, freeing RAM without making it unusable. false once nothing
    // is left to shed, which is the caller's signal to spill it instead
    bool degrade(server_prompt_cache_state & state);

    // shed one rung from the least degraded, then least recently used, entry. false when nothing can shed
    bool degrade_one();

    // Give back the checkpoint states one spent entry keeps in RAM, least recently used first: the ones its own
    // record carries, because the file (or the checkpoint store it names) has those bytes, so the copy only buys a
    // re-read and the restore reads it back. false once no entry has one left to give. This is the rung the picker
    // above cannot reach: it returns RESIDENT entries, and the entries that hold the checkpoints (a snapshot's, an
    // adopted file's) are on disk alone
    bool shed_checkpoints();

    // [budget] the rung past it, and the only one that costs a resume point: the checkpoint states no record can
    // give back, from an entry whose record is already on disk. The conversation still restores, at its tip or at
    // the nearest depth a record names; it is gated on --cache-tier-shed-unwritten-ckpt and stays off by default
    bool shed_unwritten_ckpt();

    // [budget] the cheapest rung of all: the RAM of the entries whose record already holds them is a copy of a
    // file, so it goes before anything is degraded or written. Oldest first, up to `want` bytes and one at least;
    // returns the bytes freed, so a ceiling can spend it against its own deficit
    size_t shed_recorded(size_t want);

    // [keep] the entry a restore is about to read while the save of the outgoing seat precedes it: make_room and
    // every rung pass it by, and alloc() skips the save when it cannot fit without taking it (upstream #34873).
    // Compared by address only - the entry may be gone by the end of the save, so nothing dereferences it then.
    // keep_guard sets the fields for one save and gives the previous ones back
    const server_prompt_cache_state * keep_entry        = nullptr;
    size_t                            keep_mapped_bytes = 0;
    int                               keep_tokens       = 0;
    bool                              keep_refused_save = false;

    struct keep_guard {
        server_prompt_cache & cache;
        const server_prompt_cache_state * prev_keep;
        size_t                            prev_mapped;
        int                               prev_tokens;
        bool                              prev_refused;
        keep_guard(server_prompt_cache & c, const server_prompt_cache_state * keep)
            : cache(c), prev_keep(c.keep_entry), prev_mapped(c.keep_mapped_bytes),
              prev_tokens(c.keep_tokens), prev_refused(c.keep_refused_save) {
            cache.keep_entry        = keep;
            cache.keep_mapped_bytes = 0;
            cache.keep_tokens       = 0;
            cache.keep_refused_save = false;
            if (keep != nullptr) {
                cache.keep_tokens       = (int) keep->prompt.tokens.size();
                cache.keep_mapped_bytes = keep->data.main.capacity() + keep->data.drft.capacity() +
                                          keep->data.tail.capacity();
                for (const auto & ck : keep->prompt.checkpoints) {
                    cache.keep_mapped_bytes += ck->data_tgt.capacity() + ck->data_dft.capacity() + ck->data_spec.capacity();
                }
            }
        }
        ~keep_guard() {
            cache.keep_entry        = prev_keep;
            cache.keep_mapped_bytes = prev_mapped;
            cache.keep_tokens       = prev_tokens;
            cache.keep_refused_save = prev_refused;
        }
        keep_guard(const keep_guard &) = delete;
        keep_guard & operator=(const keep_guard &) = delete;
    };

    // the entry a save that precedes a restore must leave standing (#34873)
    bool is_keep(const server_prompt_cache_state & st) const { return keep_entry == &st; }

    // make room in the RAM tier for `need` more bytes, by the rungs in the order they cost: the RAM of an entry a
    // record already holds (a read at the next restore, no fidelity, no write), then a rung of fidelity off a
    // resident entry, then the LRU resident entry to disk, then the checkpoint copies a spent entry's record already
    // has, and last - with --cache-tier-shed-unwritten-ckpt - the resume points no record carries. false = nothing was
    // freed: the caller is over the limit with no way down
    bool make_room(size_t need);

    // true while a seat is prefilling or generating: make_room does not wait for a write then, the wait would stall it
    std::function<bool()> seats_busy;
    uint64_t              n_room_wait_skipped = 0; // make_room calls that left a write in flight for a busy seat

    // a write is queued, running, or landed and not applied yet: its landing wakes the loop
    bool writes_in_flight() const;

    // `state` is on disk now: the disk-only index entries that are earlier snapshots of the same conversation
    // (a prefix of it, no RAM) have served their purpose and their files go. called once a write has landed,
    // never before - between a longer snapshot's save into RAM and its mirror, the older file is the only
    // copy of the conversation a crash leaves
    void release_superseded(server_prompt_cache_state & state);

    // [wear] claim a superseded record's checkpoint states for the record that outranked it, newest depths first,
    // up to ckpt_trail_keep. Ids the store no longer holds are skipped, and ones the successor already names are
    // released at once - its own reference covers them
    void hold_ckpt_trail(server_prompt_cache_state & state, const std::vector<cache_group_id> & ids);

    // [wear] claim a superseded record's row groups for the record that outranked it, up to wt_trail_keep of them.
    // A whole-state successor names no window list, so these groups would otherwise lose their only namer, be
    // punched, and be re-extracted from the seat by the next record of the same conversation. Held whole or not at
    // all: a hole in the middle of a cursor's list restarts the list. Ids the store no longer holds are skipped
    void hold_row_trail(server_prompt_cache_state & state, const std::vector<cache_group_id> & ids);

    // [mover] where a record's bytes land: the entry's own buffers (a read on the server thread) or a
    // fetch job's staging (the same read on the mover thread, then installed from there). One body reads
    // a record either way, so a staged restore and a live one cannot drift apart
    struct l2_sink {
        common_state_buf * main      = nullptr;
        common_state_buf * drft      = nullptr;
        common_state_buf * tail      = nullptr;
        common_state_buf * drft_tail = nullptr;
        // where the checkpoint states go, ascending by depth. The live path points this at the entry's own
        // prompt and skips a state it already has; a staged read fills a list of its own, which
        // install_groups() merges into the entry at install
        std::list<std::shared_ptr<const common_prompt_checkpoint>> * ckpts = nullptr;
        // where the pin of the deepest restored state goes: a pin is not in the record, and without it the first
        // thinning pass after a restore is free to take the depth the trail exists for
        std::vector<int64_t> * pinned = nullptr;
        bool entry_prompt = true;
    };

    // [mover] what a read answered. `ok`: the bytes are in the entry (or were already there). `transient`: the
    // read failed for a reason that may pass - an allocation, an io error, a cancel, a stop - and the entry is
    // untouched, still a stub: the caller must not install anything. `corrupt`: the record itself is malformed,
    // which is the only case that may let its file go
    enum l2_read_result { L2_READ_OK, L2_READ_TRANSIENT, L2_READ_CORRUPT };

    // read an entry's bulk buffers back from disk
    l2_read_result unspill(server_prompt_cache_state & state, int want_depth = -1);
    // the same read, into `sink`. Whatever the sink is, the entry's identity (`state`) is what says which
    // record is being read and which groups it is expected to name
    l2_read_result unspill_into(server_prompt_cache_state & state, l2_sink & sink, int want_depth = -1);

    // [mover] what a read needs to know about the record, copied off the entry so the read can happen on
    // another thread: the loop owns the entry (the ladder may erase it while a fetch is in flight) and every
    // field here is a copy of a small vector. The bytes themselves land in a job's staging
    struct l2_record_meta {
        std::string spill_path;
        size_t      spill_bytes = 0;
        int         n_tokens = 0;
        bool        salvaged = false;
        bool        has_mtmd = false;
        bool        spilled_tail = false;
        bool        spilled_drft_tail = false;
        bool        from_peer = false;
        std::vector<cache_group_id>           groups;
        std::vector<cache_group_id>           draft_groups;
        std::vector<common_prompt_checkpoint> spilled_checkpoints;
        std::vector<uint64_t>                 spilled_ckpt_bytes;
        std::vector<cache_group_id>           spilled_ckpt_named;
        // [shard] where the request leaves this record, when it does (-1: at or past its tip, or unknown)
        int                                   want_depth = -1;
        bool                                  ladder_cut = false; // [ladder] want_depth is a rung-4 cut: read the state below it

        static l2_record_meta of(const server_prompt_cache_state & st);
        bool same_record(const server_prompt_cache_state & st) const;
        bool empty() const { return spill_path.empty(); }
    };

    // the same read from the metadata, so a fetch job can do it without the entry
    bool unspill_meta(const l2_record_meta & meta, l2_sink & sink, bool yield_units, bool * corrupt = nullptr);

    // [arena] the last load() read nothing because the state arena had no room: the launch waits for room instead
    bool load_arena_refused = false;
    bool load_peer_down     = false;   // [peer-wait] the record's peer did not answer: the caller waits for it
    bool load_peer_failed   = false;   // [delta] a peer record could not be read: a pinned delta falls back to prefill
    bool load_ladder_retry  = false;   // [ladder] a claim failed on a group answered no for: load() asks again, cut before it
    // [ladder] the retry a resumed install asked for goes back to the caller's room check: time passed since its grant
    bool load_ladder_relaunch = false;
    uint64_t n_ladder_retries = 0;   // [ladder] restores asked again below a bad group instead of prefilling
    uint64_t n_writes_landed = 0;   // write results applied: each can give state arena room back
    bool unspill_meta_inner(const l2_record_meta & meta, l2_sink & sink, bool yield_units, bool * corrupt);

    // a row-group read in flight: the groups are read and verified on other threads while this thread reads the
    // record's payload off the file, and the caller installs each one as it becomes ready. Nothing is installed by
    // the stream itself: install_groups() drains it in the record's order
    void begin_rows_read(server_prompt_cache_state & state, cache_pack_store::stream & out);

    // the same read for any list of a record's groups - the draft's rows are their own list in the same store
    void begin_group_read(const server_prompt_cache_state & state, const std::vector<cache_group_id> & ids,
            cache_pack_store::stream & out, bool reserve = false);

    // [l2-reserve] one buffer of LLAMA_SERVER_L2_RESERVE_MIB made when the store opens, outside the shared pool's
    // cap. Only install_groups() reads through it, one group at a time: it runs on the loop thread and blocks it, so
    // it may not wait on buffers other installs hold, and it never runs twice at once (asserted)
    std::unique_ptr<cache_buf_pool> reserve_pool;
    bool                            reserve_busy = false;
    std::atomic<uint64_t>           reserve_uses{0};
    std::atomic<uint64_t>           n_reserve_oversize{0}; // blocking installs with a group past the reserve (read in pieces)
    size_t                          reserve_slot = 0;

    // put a grouped entry's state into a sequence: the record's partial first, then its groups in window order.
    // The sequence is emptied first - neither a partial nor a span clears what is there, and a whole-state
    // restore gets that from state_read(). False on a missing or mis-hashing group, after a rollback to empty.
    // `pre` is a read already in flight: drained here, each group installed as its read finished
    bool install_groups(std::list<server_prompt_cache_state>::iterator it, llama_context * ctx, llama_context * ctx_dft,
            llama_seq_id seq_id, cache_pack_store::stream * pre = nullptr);

    // [l2-reserve] one group installed through the reserve buffer in pieces: its bytes are read from the pack a
    // buffer's worth at a time and pulled by the span reader as it consumes them, so a group larger than the
    // reserve installs instead of rolling the blocking install back. One buffer, whatever the group's size.
    // Adds to `install_us` and `bytes`; `dir` gets the device it was read from
    bool install_group_pieces(cache_pack_store * rows, const cache_group_id & id, llama_context * ctx,
            llama_seq_id seq_id, std::string & why, int64_t & install_us, size_t & bytes, int & dir);

    //
    // [restore-slice] a grouped install that runs across loop passes.
    //
    // install_groups() is one call, and at production depth it is the whole stall: the phase line's `installed` is
    // p50 ~500 ms, `total` p99 ~6.5 s, and no other seat decodes while it runs. With a slice budget the same
    // install machine runs one slice per pass of update_slots(): the seat being filled keeps its sequence (a
    // half-installed sequence is in no batch, is never saved to the cache and is never evicted), the task that
    // asked for the restore is deferred with the job's key exactly as a record still being read is, and every
    // other seat decodes between the slices. A budget of 0 keeps today's single call, from this same machine.
    //
    // the top bit of a task's key marks it as a sliced install rather than a staged read; fetch_key() masks it
    // off its hashes so the two key spaces cannot overlap
    static constexpr uint64_t install_key_bit = 1ull << 63;

    // start a sliced install of the entry `it` into `seq_id`, taking over the row read already in flight. The
    // entry is held (`loading`) for as long as the job lives. The sequence is the whole identity of the job: the
    // seat it belongs to is whatever sequence holds it, which the server answers (see install_slices)
    uint64_t install_begin(std::list<server_prompt_cache_state>::iterator it, llama_context * ctx,
            llama_context * ctx_dft, llama_seq_id seq_id, int lcp_best,
            std::unique_ptr<cache_pack_store::stream> rows);

    // one pass over the installs in flight: install up to `budget_us` of work in total, and end any job whose seat
    // is gone or whose task no longer exists (a cancel). `seat_ok` answers whether that sequence is still the seat's,
    // and `forget` rolls it back for the server, which owns the seats and can tell whether the id still names the
    // sequence the job started
    void install_slices(int64_t budget_us, const std::function<bool(llama_seq_id)> & seat_ok,
            const std::function<void(llama_seq_id)> & forget);

    // take and give back a hold on an entry (`loading`); every hold is given back exactly once
    static void entry_hold(server_prompt_cache_state & st) { st.loading++; }
    static void entry_release(server_prompt_cache_state & st) {
        GGML_ASSERT(st.loading > 0 && "an entry hold given back twice");
        st.loading--;
    }
    struct entry_hold_guard {
        server_prompt_cache_state & st;
        explicit entry_hold_guard(server_prompt_cache_state & s) : st(s) { entry_hold(st); }
        ~entry_hold_guard() { entry_release(st); }
        entry_hold_guard(const entry_hold_guard &) = delete;
        entry_hold_guard & operator=(const entry_hold_guard &) = delete;
    };

    bool install_in_flight() const {
        return !install_live.empty();
    }

    // [wait-event] an install still filling its sequence; one at an end waits for its task's claim
    bool install_working() const;

    // [restore-slice] the cells the installs in flight still mean to fill: each job's claim minus what its
    // sequence already holds (the spans fill it pass by pass, so this shrinks by itself and needs no per-span
    // counting). The server subtracts it from its one answer to "how many cells are free", so between two
    // slices the other seats see the pool as if the install's cells were already taken and go through the
    // pressure ladder - suspend, evict, wait - instead of filling them. Jobs at an end (done, failed) hold
    // nothing: their span is committed or rolled back, and the job leaves the list at its claim. `tgt` and `dft`
    // get each side's own remainder, for a caller that prices the two memories apart
    size_t install_reserved_cells(size_t * tgt = nullptr, size_t * dft = nullptr) const;

    // an install whose seat went away: undo what was written into it and forget the job, so the task that was
    // waiting for it prefills from the top instead of going on filling a sequence that is no longer its own
    void install_give_up(uint64_t key);

    // whether this key is a sliced install, and which sequence it is filling
    bool install_job(uint64_t key, llama_seq_id * seq_id = nullptr) const;

    // whether an install this key names has reached its end (a task may be handed a seat and claim it)
    bool install_ready(uint64_t key) const;

    // finish the install this key names, for the task that asked for it: install whatever the slices left, and hand
    // the seat the record. 1 = installed (prompt and the loaded_* cursors are set), 0 = still installing, -1 = the
    // sequence was rolled back or the install is gone, and the caller prefills
    int install_claim(uint64_t key, server_prompt & prompt, llama_context * ctx_dft);

    // how many installs reached an end since the last call: each may have a deferred task waiting on it
    size_t poll_installs();

    // end every install (a model teardown, a shutdown): nothing may be installed after this, and nothing
    // half-installed is left in a sequence
    void install_abort_all();

    // the slice budget in microseconds (0 = install in one call)
    int64_t install_slice_us = 0;
    // [install-share] --restore-install-share: a slice may take this percentage of the pass before it. 0 = the flat
    // slice only
    int64_t install_share_pct = 0;
    int64_t install_last_us   = 0;
    // [peer-wait] how long a sliced restore from a peer waits for the peer to answer again before it rolls back to a
    // prefill (capped by the priced exit's bound when there is one). 0 = it rolls back at the first failed read
    int64_t restore_peer_wait_ms = 0;

    // [row-prefetch] --restore-prefetch-mib: a restore deferred for cells reads its rows into a fixed arena of this
    // many bytes while it waits, so the install starts on bytes in memory once the cells are granted. 0 = off
    size_t restore_prefetch_bytes = 0;
    struct row_prefetch {
        uint64_t                                  uid = 0;
        std::vector<cache_group_id>               groups;
        int                                       task_id = 0; // the deferred task it was started for (0: taken at once)
        size_t                                    budget = 0;  // the arena bytes this read-ahead may hold
        int64_t                                   t_ms = 0;
        std::unique_ptr<cache_pack_store::stream> s;
    };
    // the pool is declared first so it outlives the streams that give their buffers back to it
    std::unique_ptr<cache_buf_pool> prefetch_pool;
    std::vector<row_prefetch>       row_prefetches;
    // [pool-gauges] restore read-ahead and staged read concurrency, published where the lists change
    std::atomic<size_t> row_prefetch_in_flight{0};
    std::atomic<size_t> row_prefetch_peak{0};
    std::atomic<size_t> mover_live_now{0};
    std::atomic<size_t> mover_live_peak{0};
    void note_row_prefetches() {
        const size_t n = row_prefetches.size();
        row_prefetch_in_flight.store(n, std::memory_order_relaxed);
        if (n > row_prefetch_peak.load(std::memory_order_relaxed)) {
            row_prefetch_peak.store(n, std::memory_order_relaxed);
        }
    }
    void note_mover_live() {
        const size_t n = mover_live.size();
        mover_live_now.store(n, std::memory_order_relaxed);
        if (n > mover_live_peak.load(std::memory_order_relaxed)) {
            mover_live_peak.store(n, std::memory_order_relaxed);
        }
    }
    std::atomic<uint64_t>           n_row_prefetch_started{0};
    std::atomic<uint64_t>           n_row_prefetch_used{0};
    bool prefetch_rows(const server_prompt_cache_state & st, int task_id = 0);
    std::unique_ptr<cache_pack_store::stream> take_row_prefetch(const server_prompt_cache_state & st);
    void prune_row_prefetches();
    std::atomic<uint64_t> n_peer_waits{0};
    std::atomic<uint64_t> n_ladder_salvaged{0};
    std::atomic<uint64_t> n_install_cell_waits{0};   // [install-cells] installs that waited in place for cells
    std::atomic<uint64_t> n_groups_installed{0};
    // [stall] row groups installed, progress for /health

    //
    // [restore-priced-exit] the wait a restore is given is priced: the prefill it replaces, not a flat cap.
    //
    // `restore_price_us_per_token` is the measured cost of one prompt token, read from the server's prompt metrics
    // once per install, when it begins (0 = nothing measured yet, and then no install is priced). A sliced install is cut at its
    // price with the row groups that already landed kept - the seat prefills only the rest of the prompt instead
    // of all of it - and a job that stops landing groups for `install_stall_passes` passes ends the same way. Both
    // are the backstop of the same rule, so neither needs the flat cap to be right
    bool   restore_priced_exit      = false;
    std::function<double()> restore_price_us_per_token;
    int64_t restore_price_cap_ms    = 0;      // the hard cap the priced bound may not pass (0 = the price alone)
    size_t install_stall_passes     = 4000;   // passes of the loop a job may go without landing a group
    uint64_t restores_partial       = 0;
    // [priced-pause] cells per second a grouped record is restored at, end to end: what a paused victim's resume is
    // priced at before a resume of its own was measured
    double restore_cps     = 0.0;
    bool   restore_cps_set = false;
    // [eta] the same by source: a restore read on this box, and one read from a peer
    double restore_cps_src[2] = { 0.0, 0.0 };
    void   note_restore_rate(int64_t n_tokens, double t_ms, bool peer = false) {
        if (n_tokens <= 0 || t_ms <= 0.0) {
            return;
        }
        const double x = n_tokens / (t_ms / 1000.0);
        restore_cps     = restore_cps_set ? restore_cps + 0.2 * (x - restore_cps) : x;
        restore_cps_set = true;
        double & r = restore_cps_src[peer ? 1 : 0];
        r = r > 0.0 ? r + 0.2 * (x - r) : x;
    }

    // [restore-price] what each device directory measured when a restore's rows came off it: bytes per ms,
    // blended toward each restore's own read. A record whose read would outlast the prefill it replaces is not
    // chosen, and the price of waiting for cells is the prefill's price less the read it would still take
    mutable std::mutex read_rate_mtx;
    std::map<std::string, std::pair<double, uint64_t>> device_read_rate; // dir -> {bytes per ms, samples}
    void   note_device_read(const std::string & dir, size_t bytes, double ms);
    void   note_stream_read_rate(cache_pack_store::stream & rows, double wall_ms);
    double restore_read_eta_ms(const server_prompt_cache_state & st);

    // [restore-priced-exit] end an install at its price with what landed kept: the sequence holds the record's
    // positions [0, covered) and the seat is handed a prompt that says so, so it prefills the rest. False when
    // nothing landed, or the shape cannot be cut there (a recurrent state, a media prompt), and the caller rolls
    // the sequence back as a failed install always has
    bool install_partial_commit(l2_install_job & job);

    // [restore-priced-exit] the draft's half of that prefix: the record's own draft rows for the windows the
    // target kept, put into the draft context so the draft is exactly as deep as its seat. A seat whose draft is
    // shorter than its target drafts nothing the target accepts (acceptance 0.000 for the life of the seat,
    // c15f27e6c), and no decode of the target over the prefix happens after a cut to repair it. False when the
    // record carries no draft rows for those windows, or one does not read: the seat then drafts nothing until
    // it is prefilled again, which is the rule for a restored state without a draft
    bool install_draft_prefix(l2_install_job & job, int covered);
    // [ladder] rung 4: the leading ids a read finds, and the commit of the prefix before a missing one
    size_t rows_held_prefix(server_prompt_cache_state & st, cache_pack_store * store);
    bool   install_salvage_commit(l2_install_job & job);
    int    ladder_depth(server_prompt_cache_state & st, int want_depth);
    int    ladder_cut_next = -1;   // [ladder] the depth ladder_depth() cut to, for the read that follows

    // the tokens a job's installed groups cover, from its own group list: 0 when they do not cover the record's
    // first positions or the state is one that cannot be split (a recurrent state at a depth below its tip)
    int install_covered_tokens(const l2_install_job & job) const;

    // one step of a grouped install: run to the end with no deadline (what install_groups() always did), or install
    // until the deadline and return with the job open. True once the job has reached an end
    bool install_step(l2_install_job & job, const int64_t * deadline_us);

    // what a finished install logs, once, whoever finished it
    void install_report(l2_install_job & job);

    // [restore-slice] end a job that will never be claimed: its sequence goes back to empty and the entry it was
    // holding is released
    void install_end(l2_install_job & job, bool rollback);

    // [restore-priced-exit] what a job that was cut at its price has to say: how far it got, and that the rest of
    // the prompt is prefilled. One line, once, whoever claimed it
    void install_report_partial(l2_install_job & job);

    // a restore went into a sequence: the seat takes the record's group list as its write cursor, and the entry
    // keeps standing for the file its bytes came from, or leaves with them. Both the one-call install and a
    // claimed slice end this way, so neither can drift from the other
    void commit_installed_entry(std::list<server_prompt_cache_state>::iterator it, server_prompt & prompt);

    // the two halves of that, because the whole-state path has the draft's install between them
    void install_seat_cursor(std::list<server_prompt_cache_state>::iterator it);
    void install_commit_entry(std::list<server_prompt_cache_state>::iterator it, server_prompt & prompt);

    // punch the row groups no record names any more. Driven by the disk budget (trim_disk), not by every drop:
    // a punch costs a syscall per group and the moment it matters is when the tier is full. Nothing before
    // mark_seeded() punches anything, because at startup every group looks unnamed
    size_t reclaim_packs();

    // point an entry at the groups its record names, taking the store's references on the new ones and dropping
    // the ones it named before. A group is alive for as long as a record names it. Answers how many the store does
    // not hold: a record with any of those cannot install, which is what the caller's broken flag is for
    size_t set_entry_groups(server_prompt_cache_state & state, std::vector<cache_group_id> groups,
            std::vector<cache_group_id> draft_groups);
    void set_entry_ckpt_groups(server_prompt_cache_state & state, std::vector<cache_group_id> ids);

    // the groups of the entry load() put into a seat, for the seat to take as its write cursor: the record says
    // which windows are on disk and the seat continues from there. Set by a successful load and cleared by
    // whoever reads it, so it cannot outlive the load it describes. The draft's list travels with it
    std::vector<cache_group_id> loaded_groups;

    // the entry that was installed came from a peer's directory: the rows are a peer's, so nothing here names
    // them and the seat's write-through copies its windows into this replica's own store
    bool loaded_from_peer = false;
    // [shard] the record the last install came from
    std::string loaded_spill_path;

    // [shard] a takeover's record: once it lands here, the old owner is told to drop the record it was taken from
    struct release_req {
        std::string owner;  // http://HOST:PORT/dN
        std::string record; // its path there
    };
    release_req next_release;
    // [shard] the next record write_through_groups() stages is a fallback's tip: its seat's release adopts it
    bool next_tip_adoptable = false;

    // [shard] the owner's side of a release: record names to drop, and the token prefixes this box no longer writes
    std::mutex               release_mtx;
    std::vector<std::string> release_pending;
    std::vector<std::pair<int64_t, server_tokens>> released;
    int  release(const std::string & name, std::string & reply);
    bool is_released(const server_prompt & prompt) const;
    std::vector<cache_group_id> loaded_draft_groups;

    // whether that load installed a state at all: loaded_groups is empty both for a record that names no windows
    // and for a load that installed nothing, and the seat's cursor means different things in the two cases
    bool loaded_state = false;

    // the record installed its target but could not bring its draft (it carries none, or its draft did not fit the
    // context). The seat restores the conversation all the same - it is the cache's whole point - and stops drafting
    // for that sequence: every proposal over a hole is rejected, so the calls are pure waste until a prefill
    bool loaded_no_draft = false;

    // sequences whose last chunked snapshot did not land: their seats roll the list back, because the ids it
    // hashed name rows the store never got
    std::vector<int> wt_chunk_failed_seqs;

    bool wt_chunk_failure_pending(int seq) const {
        return std::find(wt_chunk_failed_seqs.begin(), wt_chunk_failed_seqs.end(), seq) != wt_chunk_failed_seqs.end();
    }

    // one entry per failed sequence: a failure repeated while the mark is pending adds nothing, so a later
    // seq-id reuse cannot clear a list twice and the vector stays bounded by the sequence count
    void mark_wt_chunk_failure(int seq) {
        if (std::find(wt_chunk_failed_seqs.begin(), wt_chunk_failed_seqs.end(), seq) == wt_chunk_failed_seqs.end()) {
            wt_chunk_failed_seqs.push_back(seq);
        }
    }

    bool take_wt_chunk_failure(int seq) {
        auto it = std::find(wt_chunk_failed_seqs.begin(), wt_chunk_failed_seqs.end(), seq);

        if (it == wt_chunk_failed_seqs.end()) {
            return false;
        }

        wt_chunk_failed_seqs.erase(it);
        return true;
    }

    // delete spill files owned by processes that no longer exist
    void sweep_orphans();

    // drop least-recently-used spilled entries until limit_disk holds
    void trim_disk();

    // move every still-resident entry to disk. called on shutdown and on the sleep path, where the
    // alternative is throwing the whole cache away
    void spill_all();

    // write every resident entry through to disk, unconditionally: the periodic --cache-tier-spill-seconds safety
    // net against power loss. activity orders eviction, not the mirror
    void mirror_resident();

    // adopt this model's spill files left by a previous run. only the headers are read, so the entries
    // come back marked spilled(): tokens resident for prefix matching, bulk on disk until a hit pays
    void index_disk();

    // erase an entry and its spill file, if any. defer_unlink: the writer thread removes the file (side_drain).
    // keep_file: the record stays on disk and only the index entry goes; its group references stay held
    std::list<server_prompt_cache_state>::iterator erase(std::list<server_prompt_cache_state>::iterator it,
                                                         bool defer_unlink = false, bool keep_file = false);

    // [session-release] what DELETE /v1/sessions/<id> took from this tier. busy: an entry of the session is being
    // written or read, and is left for a later pass
    struct session_release_result {
        int    ram_entries  = 0;
        int    disk_records = 0;
        size_t bytes        = 0;
        bool   busy         = false;
    };

    // drop the session from every entry that names it; an entry no other session names goes, and so does its record.
    // Row groups and checkpoint states are unreferenced, never removed here: the writer's punch takes the ones no
    // record names any more. keep_preamble: preamble entries are left alone
    session_release_result release_session(const std::string & id, bool keep_preamble);

    // an entry of the session is being written or read
    bool session_busy(const std::string & id) const;

    // union `add` into the entry's sessions and log what is new for an entry that has a record
    void entry_add_sessions(server_prompt_cache_state & state, const std::vector<std::string> & add);
    // the same for one session: nothing is allocated when the entry already names it
    void entry_add_session(server_prompt_cache_state & state, const std::string & id);

    // [pipeline-memory] the ids per entry and across entries are bounded in bytes, and the log on disk is
    // rewritten from the live entries past its cap: a shared preamble entry cannot collect one id per reader for
    // the process's life. Limits: LLAMA_CACHE_SESSIONS_ENTRY_BYTES (default 8 KiB), LLAMA_CACHE_SESSIONS_BYTES
    // (default 4 MiB), LLAMA_CACHE_SESSIONS_LOG_BYTES (default 8 MiB)
    size_t sessions_entry_cap_bytes = 8192;
    size_t sessions_cap_bytes       = 4ull << 20;
    size_t sessions_log_cap_bytes   = 8ull << 20;
    size_t sessions_log_bytes       = 0;     // the log on disk, last measured on the server thread
    size_t sessions_log_queued      = 0;     // queued lines since then (server thread)
    bool   sessions_log_rewrite_due = false;
    void   entry_sessions_trim(server_prompt_cache_state & state, bool log = true);
    void   sessions_trim_global(bool log = true);
    void   compact_sessions_log_if_due();

    // sessions released while a write of theirs was in flight: what lands for them is dropped in poll_writes(),
    // before a restore can pick it. Kept by the server until the release is done
    std::vector<std::pair<std::string, bool>> releasing;

    // the session of the request being launched, for a preamble restore to record its reader. "" = unknown
    std::string session_next;
    bool        session_next_set = false;

    // the sessions log beside the records: "+ name id", "- name id", "0 name" lines, appended by the writer thread
    // and compacted by index_disk(). A record format change for this would orphan every record already on disk
    std::string sessions_log_path() const;
    void        load_sessions_log();
    void        log_sessions(const server_prompt_cache_state & state, char op, const std::vector<std::string> & ids);

    // file work the server thread hands the writer: unlinks, log lines, a punch. Drained between jobs; both
    // pending vectors are capped in bytes/count so a stuck writer cannot grow them without bound. A log past the
    // cap sets sessions_log_rewrite_due instead: the rewrite is the whole live state, bounded by sessions_cap_bytes
    std::vector<std::string> side_unlink;
    std::vector<std::string> side_log;
    size_t                   side_log_pending_bytes = 0;
    size_t                   side_unlink_max        = 4096;
    size_t                   side_log_max_bytes     = 4ull << 20;
    size_t                   side_unlink_dropped    = 0;
    size_t                   side_log_dropped       = 0;
    bool                     side_log_rewrite_set  = false;
    std::string              side_log_rewrite;
    bool                     side_punch = false;
    bool side_pending() const {
        return !side_unlink.empty() || !side_log.empty() || side_punch || side_log_rewrite_set;
    } // under l2_mtx
    void side_drain();
    void side_kick();

    size_t size() const;

    size_t n_tokens() const;

    // slab capacity behind size(): the RSS the resident entries cost
    size_t mapped() const;

    // the tier as RSS sees it: the slabs its entries map, resident or spilled, a checkpoint counted once however
    // many entries share it. This is what limit_size bounds
    size_t size_mapped() const;

    // what size_mapped() is made of: the entries' own states against the checkpoint states they keep alive,
    // and how many entries hold any RAM at all against how many of those are resident and evictable
    void mapped_breakdown(size_t & data, size_t & ckpt, size_t & n_entries, size_t & n_resident) const;

    // [hold-tip] the state this tier is holding in RAM that no record covers yet: what a conversation's tip is kept
    // as until it leaves RAM (an eviction, the idle clock, an unload, a shutdown). It is inside size_mapped(), so it
    // is charged to --cache-ram like any other resident entry, and a tier that is full writes the oldest one out
    // (make_room) rather than refuse the newest
    void held_breakdown(size_t & bytes, size_t & n_held) const;

    // tokens held by the entries that still count toward limit_size, which is what the token limit is about.
    // n_tokens() also counts the spilled ones, and those are the disk budget's business
    size_t n_tokens_resident() const;

    // tokens of the largest entry in the RAM tier: what a shrink of the KV pool must leave room for, a
    // restore being all-or-nothing. the disk tier is not counted - see pool_restore_floor()
    size_t n_tokens_largest_resident() const;

    // true when some entry already holds `prompt` in full - the test alloc() uses to skip a save, exposed
    // so a caller can tell "already cached" (fine) from "refused for size" (a conversation about to be lost)
    bool contains(const server_prompt & prompt) const;
    // [session-release] the save contains() turned away: the entries holding the prompt take its sessions
    void absorb_sessions(const server_prompt & prompt);

    // refuse_when_full: false when the caller cannot keep the conversation otherwise (a flush, a forced
    // eviction), where an entry over the pending bound is better than one the tier never saw
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft,
                                      bool refuse_when_full = true, bool preamble = false);

    // [preamble] an entry flagged preamble already holds exactly these tokens. Touches it, so the newest stays
    // `sessions`: the conversation that reached the same head, recorded as a reader of it
    bool has_preamble(const server_tokens & tokens, const std::vector<std::string> * sessions = nullptr);

    // [preamble] the flag lives in a list beside the records, read by index_disk(): a record format change for one
    // bit would orphan every record already on disk
    // [session-release] every reader of this entry is a session the release poll is about to drop
    bool entry_releasing(const server_prompt_cache_state & st) const;
    std::string preamble_list_path() const;
    void        save_preamble_list() const;
    void        load_preamble_list();

    // [preamble] how many flagged entries are kept: one per prefix a client version sends. Past it the least
    // recently used one is unflagged and ages like any conversation
    int n_preamble_max = 4;

    // [suspended-flush] the same entry alloc() builds, from buffers the caller already holds: the payload is shared,
    // not copied (common_state_buf counts references), and the tier's limits are not consulted, because those bytes
    // are mapped already. Null when some entry holds the prompt in full
    server_prompt_cache_state * adopt(const server_prompt & prompt, common_state_buf main, common_state_buf drft);

    // retire the entries `prompt` covers in full: erased, or kept as disk-only index entries while their file is the
    // only copy. The loop alloc() runs before it takes a new state, and adopt() with it
    void supersede_contained(const server_prompt & prompt, std::vector<std::string> * sessions_out = nullptr);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    // `out`, when given, is filled with the choice this ranking made (or the closest entry it refused) - see l2_choice
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, int & lcp, l2_choice * out = nullptr) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, int32_t n_ctx_slot) const;

    // the entry load() would restore for `tokens_new` into a slot holding `prompt`, or nullptr: the same
    // choice load() makes, exposed so the caller can make room for it BEFORE load() asks the KV cache for
    // the cells (state_read_meta finds them all or fails, and then the conversation is prefilled)
    const server_prompt_cache_state * find(const server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new) const;

    // [anti-churn] make the entry a launch would restore for `tokens_new` the most recently used one, so it is the
    // last LRU victim while the request waits for its seat. Same ranking as find_better with an empty seat, quiet:
    // this runs for every queued request of every refresh pass. false: no entry of this cache matches it
    bool touch_for(const server_tokens & tokens_new, const server_lora_id & lora_new);

    // restore the result of find_better into the slot `id_slot`. A from_peer entry whose file the peer reaped
    // under a deeper record is dropped and the match retried after a forced listing, a few times at most.
    // `cells_avail`/`n_seqs`: the cells free now and the sequence count - what a retry may install into
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool * not_ready = nullptr, uint64_t * fetch_key = nullptr, size_t cells_avail = 0, size_t n_seqs = 0);

    // one pick-and-read attempt. `peer_dead`: the winning entry was a peer's view and its file is gone, so the
    // caller may re-list and try the match again
    bool load_once(server_prompt & prompt, const server_tokens & tokens_new, const server_lora_id & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool * not_ready, uint64_t * fetch_key, bool * peer_dead, size_t cells_avail, size_t n_seqs);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const server_lora_id & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
