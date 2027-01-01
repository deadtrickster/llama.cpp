#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# type: ignore[reportUnusedImport]

import signal
import subprocess
import glob
import os
import http.client
import socket
import io
import math
import struct
import wave

TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
import re
import json
from json import JSONDecodeError
import sys
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import (
    Any,
    Callable,
    ContextManager,
    Iterable,
    Iterator,
    List,
    Literal,
    Tuple,
    Set,
)
from re import RegexFlag
import wget


DEFAULT_HTTP_TIMEOUT = 600

# per-request timeout, a hung server fails the test instead of stalling the CI for hours
DEFAULT_REQUEST_TIMEOUT = 600

# timeout of the reachability probe of the LAN address
LAN_PROBE_TIMEOUT = 5


class ServerResponse:
    headers: dict
    status_code: int
    body: dict | Any


class ServerError(Exception):
    def __init__(self, code, body):
        self.code = code
        self.body = body


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, sock_path: str, timeout: float | None = None):
        super().__init__("localhost", timeout=timeout)
        self.sock_path = sock_path

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.sock_path)
        self.sock = sock


# Every server of a run takes a port of its own from the session's block (LLAMA_SERVER_TEST_PORT_BASE..+9). The
# harness used to give a whole run one port, so two servers overlapped within a test, a leftover from an earlier
# test answered a later one, and a test could "pass" against a process it never started.
_PORTS_TAKEN: set[int] = set()


def payload_files(path: str, prefix: str = "") -> dict:
    """the payload files under `path`, as name -> bytes, as the filesystem reports them now.

    A file under a temporary name is not a payload yet - the spill writer creates <name>.tmp and renames it into
    place - and one renamed away between the listing and the stat is skipped: polling a live cache directory is a
    race about the writer's progress, not a failure."""
    out = {}
    for p in sorted(glob.glob(os.path.join(path, prefix + "*"))):
        if p.endswith(".tmp"):
            continue
        try:
            out[os.path.basename(p)] = os.path.getsize(p)
        except FileNotFoundError:
            continue
    return out


def payload_bytes(path: str, prefix: str = "") -> int:
    """what those files hold in total"""
    return sum(payload_files(path, prefix).values())


def _port_block() -> range:
    # fifty ports, not ten: a session that shares this host with another one's servers cannot fit a suite into
    # ten, and a block that collides with somebody else's listener makes every server start wait and retry
    base = int(os.environ.get("LLAMA_SERVER_TEST_PORT_BASE", "8400"))
    return range(base, base + 50)


def _port_is_free(port: int) -> bool:
    # a bind, not a connect: what matters is that this process can bind the port, and a connect probe can answer
    # "free" for a socket that is listening but not accepting (or that the sandbox maps differently)
    import socket as _socket
    sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    sock.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def claim_port() -> int:
    for port in _port_block():
        if port in _PORTS_TAKEN or not _port_is_free(port):
            continue
        _PORTS_TAKEN.add(port)
        return port
    raise RuntimeError(f"no free port in {_port_block().start}..{_port_block().stop - 1} for a server")


def release_port(port: int) -> None:
    _PORTS_TAKEN.discard(port)


def listening_pid(port: int) -> int | None:
    """the pid that owns the listening socket on this port, from /proc: the harness must know that the server it
    started is the one answering, not a leftover from an earlier test"""
    inode = None
    try:
        with open("/proc/net/tcp") as f:
            next(f)
            for line in f:
                fields = line.split()
                if len(fields) < 10:
                    continue
                local, state, sock_inode = fields[1], fields[3], fields[9]
                if state != "0A":                      # 0A = LISTEN
                    continue
                if int(local.split(":")[1], 16) == port:
                    inode = sock_inode
                    break
    except OSError:
        return None

    if inode is None:
        return None

    want = f"socket:[{inode}]"
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            for fd in os.listdir(fd_dir):
                try:
                    if os.readlink(f"{fd_dir}/{fd}") == want:
                        return int(entry)
                except OSError:
                    continue
        except OSError:
            continue

    return None


class _PortTaken(Exception):
    """the port this server was given is held by something else: take another one"""


class ServerProcess:
    # default options
    debug: bool = False
    server_port: int = 8080
    _port_claimed: bool = False
    server_host: str = "127.0.0.1"
    model_hf_repo: str | None = "ggml-org-dev/stories260K"
    model_hf_file: str | None = "stories260K.gguf"
    model_alias: str = "tinyllama-2"
    temperature: float = 0.8
    seed: int = 42
    offline: bool = False

    # custom options
    model_alias: str | None = None
    model_tags: str | None = None
    model_url: str | None = None
    model_file: str | None = None
    model_draft: str | None = None
    model_draft_hf_repo: str | None = None
    n_threads: int | None = None
    n_gpu_layer: int | None = None
    no_op_offload: bool = False
    n_batch: int | None = None
    n_ubatch: int | None = None
    n_ctx: int | None = None
    n_ga: int | None = None
    n_ga_w: int | None = None
    n_predict: int | None = None
    reverse_prompt: str | None = None
    n_prompts: int | None = 0
    slot_save_path: str | None = None
    id_slot: int | None = None
    cache_prompt: bool | None = None
    n_slots: int | None = None
    ctk: str | None = None
    ctv: str | None = None
    ctkd: str | None = None
    fa: str | None = None
    server_continuous_batching: bool | None = False
    server_embeddings: bool | None = False
    server_reranking: bool | None = False
    server_metrics: bool | None = False
    kv_unified: bool | None = False
    kv_vmm: bool | None = None        # [grow] --kv-vmm / --no-kv-vmm; None leaves the flag off entirely
    kv_unified_per_slot: int | None = None
    seq_max: int | None = None
    parallel_max: int | None = None
    swa_full: bool | None = False
    server_slots: bool | None = False
    pooling: str | None = None
    api_key: str | None = None
    models_dir: str | None = None
    models_max: int | None = None
    models_memory_margin: int | None = None
    models_preset: str | None = None
    no_models_autoload: bool | None = None
    lora_files: List[str] | None = None
    enable_ctx_shift: int | None = False
    spec_type: str | None = None
    slot_quantum: int | None = None
    slot_resume_after: int | None = None
    slot_deadline_preempt: bool = False
    pool_resume_draft_drop: bool | None = None  # [resume] --pool-resume-draft-drop: price both state halves, come back without the draft past the bound
    slot_defer_aging: int | None = None
    decode_per_prefill: int | None = None
    prefill_chunk: int | None = None
    prefill_fair: bool | None = None  # [chunk] --prefill-fair: the capped pass rotates to the prompt that waited longest
    prefill_order: str | None = None  # [srf] --prefill-order rotate|srf: who spends a capped prefill pass
    prefill_max_wait_ms: int | None = None  # [srf] --prefill-max-wait-ms: a prompt that has gone this long without a chunk goes next
    prefill_max_wait_passes: int | None = None  # [srf] --prefill-max-wait-passes: the same bound in capped passes; rules when set
    prefill_priority: bool | None = None  # [priority] --prefill-priority: a capped prefill pass goes to the interactive class before the batch one
    prefill_priority_max_passes: int | None = None  # [priority] --prefill-priority-max-passes: a batch prompt ranks as interactive again after this many passed-over passes
    decode_per_prefill_interactive: int | None = None  # [priority] --decode-per-prefill-interactive: decode batches owed while a batch prompt holds the pass
    decode_per_prefill_batch: int | None = None  # [priority] --decode-per-prefill-batch: decode batches while an interactive prompt holds and only batch slots generate
    decode_share_ms: int | None = None  # [ratio] --decode-share-ms: pay the generating slots in forward time, not batch counts
    spec_draft_n_min: int | None = None
    spec_draft_n_max: int | None = None
    spec_adaptive_n_max: bool = False
    spec_device_round: bool = False  # --spec-device-round: the round's verdict from the device's own picks
    spec_device_round_lazy: bool = False  # --spec-device-round-lazy: lazy masks decide rounds until they mask
    tool_grammar_lazy: bool = False  # --tool-grammar-lazy: the tool grammar masks only once a tool call starts
    spec_cost_depth: int | None = None  # --spec-cost-depth N: pick the draft depth by measured tokens per ms
    spec_draft_n_ubatch: int | None = None
    spec_draft_n_gpu_layer: int | None = None
    spec_synth_len: float | None = None
    spec_synth_rates: List[float] | None = None
    no_ui: bool | None = None
    jinja: bool | None = None
    reasoning_format: Literal['deepseek', 'none', 'nothink'] | None = None
    reasoning: Literal['on', 'off', 'auto'] | None = None
    chat_template: str | None = None
    chat_template_file: str | None = None
    prompt_hints: Literal['on', 'off'] | None = None
    chat_input_special: bool | None = None
    json_schema: str | None = None
    server_path: str | None = None
    mmproj_url: str | None = None
    no_mmproj: bool | None = None
    media_path: str | None = None
    sleep_idle_seconds: int | None = None
    cache_ram: int | None = None
    cache_disk: str | None = None  # upstream disk cache, --cache-disk (refused by this fork's server)
    cache_disk_max_size: int | None = None
    cache_disk_min_tokens: int | None = None
    override_kv: str | None = None
    n_cache_reuse: int | None = None
    n_ctx_checkpoints: int | None = None
    checkpoint_min_step: int | None = None
    checkpoint_grid: int | None = None
    checkpoint_no_sliver: bool | None = None
    checkpoint_tip_ubatch: bool | None = None
    cache_tier_disk_mib: int | None = None
    cache_spill_seconds: int | None = None
    cache_wt_tokens: int | None = None
    cache_wt_delay: int | None = None
    cache_ckpt_tokens: int | None = None
    idle_write_seconds: int | None = None
    cache_chunk_tokens: int | None = None
    cache_wt_permit_mib: int | None = None
    cache_wt_stage_mib: int | None = None
    cache_group_tokens: int | None = None
    cache_degrade_keep_draft: bool | None = None  # [cache-ladder] keep an entry's draft through the shedding rung
    cache_record_tokens: int | None = None
    cache_respell: bool | None = None    # take the cached spelling of a reply the client re-sent, see --cache-tier-respell
    cache_respell_control: bool | None = None  # a take may cross a control token the prompt spells the same, see --cache-tier-respell-control
    cache_hold_tip: bool | None = None   # keep a conversation's tip state in RAM until it leaves RAM
    cache_record_shape: str | None = None  # grouped (its rows, in the packs) or whole (one file)
    cache_state_dtype: str | None = None  # [state-dtype] f32 (default) or bf16 for a stored state's recurrent half
    cache_write_at_reply_end: str | None = None  # on (default) writes when a reply ends, off only at evict/stop
    cache_reap_seconds: int | None = None
    cache_disk_peer: list[str] | None = None  # other replicas' cache dirs, read-only on a local miss
    extra_args: list[str] | None = None  # appended verbatim to the command line
    cache_peer_refresh_ms: int | None = None  # how often a miss re-lists the peers' dirs (0 = once, at startup)
    cache_dirs: list[str] | None = None      # [cache-pool] this replica's own dirs, one per device
    cache_restore_unit_mib: int | None = None
    restore_install_slice_ms: int | None = None  # [restore-slice] a grouped restore installed in slices between decodes
    cache_stage_mib: int | None = None
    cache_spill_checkpoint_mib: int | None = None
    cache_carry_ckpt_trail: bool | None = None  # [cache-trail] carry the checkpoint states the local store lacks
    cache_shed_unwritten_ckpt: bool | None = None  # [budget] --cache-ram may take a resume point no record carries
    host_ram_budget_mib: int | None = None      # [host-ram] a ceiling on live + pooled + staging
    cache_ckpt_trail_keep: int | None = None    # [cache-wear] hold a superseded record's ckpt states for its successor
    cache_ckpt_interval_names: bool | None = None  # [cache-wear] a closed ckpt interval still names stored states
    cache_ckpt_tier: bool | None = None    # [ckpt-tier] only the newest checkpoint state of a live conversation stays in the arena
    cache_wt_trail_keep: int | None = None      # [cache-wear] hold a superseded record's row groups for its successor
    cache_record_at_tip: bool | None = None     # [cache-wear] reply-end record covers the tip; release adopts it
    cache_spill_grouped: bool | None = None     # [wear] an off-seat state is written as row groups
    cache_covered_release: bool | None = None   # [wear] a release writes only rows past the disk's record
    cache_pin_preamble: bool | None = None      # [preamble] checkpoint at the first user turn, pinned
    cache_near_superseded: int | None = None    # [near-superseded] % of an older record a longer one must cover
    cache_near_superseded_min_tokens: int | None = None  # [near-superseded] least tokens that may be covered
    no_cache_idle_slots: bool = False
    pool_min_ctx: int | None = None   # [pool] --pool-min-ctx
    pool_static: bool = False         # [pool] --pool-static
    pool_free_idle_first: bool | None = None  # [pool] free a finished conversation's cells before a crumb grow
    pool_min_grow: int | None = None  # [pool] --pool-min-grow
    pool_admit: str | None = None     # [pool-admit] --pool-admit wait|quantum
    pool_turn_tokens: int | None = None  # [pool-admit] --pool-turn-tokens
    pool_grow_refuse_ms: int | None = None  # [pool] --pool-grow-refuse-ms
    pool_restore_evict: bool = False  # [pool-restore-evict] --pool-restore-evict
    pool_restore_wait_ms: int | None = None  # [pool-restore-wait] --pool-restore-wait-ms
    pool_suspend_host_max_mib: int | None = None  # [pool-suspend] a ceiling on the host copies of suspended generations
    pool_suspend_abandon_s: int | None = None  # [pool-suspend] seconds a suspended copy may wait for its resume
    state_buf_pool_max_mib: int | None = None      # [state-buf-pool] pooled bytes above N go back to the OS
    state_buf_pool_idle_seconds: int | None = None  # [state-buf-pool] a slab no save reused for N s goes back
    env: dict[str, str] | None = None # extra environment for the server process (a self-test hook, say)
    no_kv_unified_preempt: bool = False
    log_path: str | None = None
    ui_mcp_proxy: bool = False
    ui_mcp_proxy_allow_private_urls: bool = False
    media_allow_private_urls: bool = False
    allow_unauthenticated_tools: bool = False
    backend_sampling: bool = False
    gcp_compat: bool = False
    server_tools: str | None = None
    server_tools_runtime: str | None = None
    mcp_servers_config: str | None = None
    mcp_servers_json: str | None = None
    cors_origins: str | None = None
    cors_credentials: bool | None = None
    llama_cache: str | None = None
    llama_home: str | None = None  # where the service keeps its files
    service_sock: str | None = None
    load_mode: str | None = None     # --load-mode auto|none|mmap|mlock|mmap+mlock|dio
    lazy_mode: str | None = None     # --lazy-mode on|auto|off (on-demand tensor reads)
    share_console: bool = False  # Windows: console control events only reach a server on the console of the tests
    # keep the process running after the test, a later start() with the same config uses it again
    # set per test by conftest.py from the reuse_server / fresh_server markers
    reuse: bool = False

    # session variables
    process: subprocess.Popen | None = None

    def __init__(self):
        if "N_GPU_LAYERS" in os.environ:
            self.n_gpu_layer = int(os.environ["N_GPU_LAYERS"])
        if "DEBUG" in os.environ:
            self.debug = True
        if "PORT" in os.environ:
            self.server_port = int(os.environ["PORT"])
        self.external_server = "DEBUG_EXTERNAL" in os.environ

    def start(self, timeout_seconds: int = DEFAULT_HTTP_TIMEOUT, port_attempts: int = 5) -> None:
        if not self.external_server:
            # a port that turns out to be taken is not this server's problem: take another one. A test never gets a
            # server it did not start, and it never silently runs against somebody else's
            for attempt in range(port_attempts):
                if not self._port_claimed:
                    self.server_port = claim_port()
                    self._port_claimed = True
                try:
                    self._start_on_claimed_port(timeout_seconds)
                    return
                except _PortTaken:
                    self._kill_child()
                    release_port(self.server_port)
                    self._port_claimed = False
                    if attempt + 1 == port_attempts:
                        raise
            return
        self._start_on_claimed_port(timeout_seconds)

    def _owns_pid(self, pid: int, depth: int = 4) -> bool:
        """whether `pid` is the child this call started, or descends from it: the listening socket belongs to the
        server process, which is one level below a wrapper (strace, a shell) and must still count as ours"""
        if self.process is None:
            return False

        try:
            current = pid
            for _ in range(depth):
                if current == self.process.pid:
                    return True
                with open(f"/proc/{current}/stat") as f:
                    current = int(f.read().rsplit(")", 1)[1].split()[1])
                if current <= 1:
                    break
        except OSError:
            pass

        return False

    def _kill_child(self) -> None:
        if self.process is not None:
            self.process.kill()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self.process = None

    def _start_on_claimed_port(self, timeout_seconds: int) -> None:
        global shared_server
        if self.external_server:
            print(f"[external_server]: Assuming external server running on {self.server_host}:{self.server_port}")
            return

        env = {
            **os.environ,
            "LLAMA_SERVER_DEBUG_FAKE_TIMING": "1",
            # [trim] a test's records are minutes old at most: the budget binds at once unless the test says otherwise
            "LLAMA_ARG_CACHE_TIER_TRIM_RECENT_MIN": "0",
            "LLAMA_ARG_CACHE_TIER_TRIM_MIB_PER_MIN": "0",
        }
        if self.llama_cache is not None:
            env["LLAMA_CACHE"] = self.llama_cache
        elif "LLAMA_CACHE" not in os.environ:
            env["LLAMA_CACHE"] = "tmp"
        if self.llama_home is not None:
            os.makedirs(self.llama_home, exist_ok=True)
            env["LLAMA_HOME"] = os.path.abspath(self.llama_home)
        if self.env:
            env.update(self.env)
        if self.external_server:
            print(f"[external_server]: Assuming external server running on {self.server_host}:{self.server_port}")
            return
        if self.server_path is not None:
            server_path = self.server_path
        elif "LLAMA_SERVER_BIN_PATH" in os.environ:
            server_path = os.environ["LLAMA_SERVER_BIN_PATH"]
        elif os.name == "nt":
            server_path = "../../../build/bin/Release/llama-server.exe"
        else:
            server_path = "../../../build/bin/llama-server"
        server_args = [
            "--port",
            self.server_port,
            "--temp",
            self.temperature,
            "--seed",
            self.seed,
        ]
        server_args.extend(["--host", self.server_host])
        if self.offline:
            server_args.append("--offline")
        if self.model_file:
            server_args.extend(["--model", self.model_file])
        if self.model_url:
            server_args.extend(["--model-url", self.model_url])
        if self.model_draft:
            server_args.extend(["--model-draft", self.model_draft])
        if self.model_draft_hf_repo:
            server_args.extend(["--hf-repo-draft", self.model_draft_hf_repo])
        if self.model_hf_repo:
            server_args.extend(["--hf-repo", self.model_hf_repo])
        if self.model_hf_file:
            server_args.extend(["--hf-file", self.model_hf_file])
        if self.models_dir:
            server_args.extend(["--models-dir", self.models_dir])
        if self.models_max is not None:
            server_args.extend(["--models-max", self.models_max])
        if self.models_memory_margin is not None:
            server_args.extend(["--models-memory-margin", self.models_memory_margin])
        if self.models_preset:
            server_args.extend(["--models-preset", self.models_preset])
        if self.service_sock:
            server_args.extend(["--service-sock", self.service_sock])
        if self.cors_origins:
            server_args.extend(["--cors-origins", self.cors_origins])
        if self.cors_credentials is not None:
            server_args.append("--cors-credentials" if self.cors_credentials else "--no-cors-credentials")
        if self.n_batch:
            server_args.extend(["--batch-size", self.n_batch])
        if self.n_ubatch:
            server_args.extend(["--ubatch-size", self.n_ubatch])
        if self.n_threads:
            server_args.extend(["--threads", self.n_threads])
        if self.n_gpu_layer is not None:
            server_args.extend(["--n-gpu-layers", self.n_gpu_layer])
        if self.no_op_offload:
            server_args.append("--no-op-offload")
        if self.server_continuous_batching:
            server_args.append("--cont-batching")
        if self.server_embeddings:
            server_args.append("--embedding")
        if self.server_reranking:
            server_args.append("--reranking")
        if self.server_metrics:
            server_args.append("--metrics")
        if self.kv_unified:
            server_args.append("--kv-unified")
        if self.kv_vmm is not None:
            server_args.append("--kv-vmm" if self.kv_vmm else "--no-kv-vmm")
        if self.kv_unified_per_slot is not None:
            server_args.extend(["--kv-unified-per-slot", self.kv_unified_per_slot])
        if self.seq_max is not None:
            server_args.extend(["--seq-max", self.seq_max])
        if self.parallel_max is not None:
            server_args.extend(["--parallel-max", self.parallel_max])
        if self.swa_full:
            server_args.append("--swa-full")
        if self.server_slots:
            server_args.append("--slots")
        else:
            server_args.append("--no-slots")
        if self.pooling:
            server_args.extend(["--pooling", self.pooling])
        if self.model_alias:
            server_args.extend(["--alias", self.model_alias])
        if self.model_tags:
            server_args.extend(["--tags", self.model_tags])
        if self.n_ctx:
            server_args.extend(["--ctx-size", self.n_ctx])
        if self.n_slots:
            server_args.extend(["--parallel", self.n_slots])
        if self.ctk:
            server_args.extend(["-ctk", self.ctk])
        if self.ctv:
            server_args.extend(["-ctv", self.ctv])
        if self.ctkd:
            server_args.extend(["-ctkd", self.ctkd])
        if self.fa is not None:
            server_args.extend(["-fa", self.fa])
        if self.n_predict:
            server_args.extend(["--n-predict", self.n_predict])
        if self.reverse_prompt is not None:
            server_args.extend(["--reverse-prompt", self.reverse_prompt])
        if self.slot_save_path:
            server_args.extend(["--slot-save-path", self.slot_save_path])
        if self.n_ga:
            server_args.extend(["--grp-attn-n", self.n_ga])
        if self.n_ga_w:
            server_args.extend(["--grp-attn-w", self.n_ga_w])
        if self.debug:
            server_args.append("--verbose")
        if self.lora_files:
            for lora_file in self.lora_files:
                server_args.extend(["--lora", lora_file])
        if self.enable_ctx_shift:
            server_args.append("--context-shift")
        if self.spec_type:
            server_args.extend(["--spec-type", self.spec_type])
        if self.slot_quantum is not None:
            server_args.extend(["--slot-quantum", self.slot_quantum])
        if self.slot_resume_after is not None:
            server_args.extend(["--slot-resume-after", self.slot_resume_after])
        if self.pool_resume_draft_drop is not None:
            server_args.append("--pool-resume-draft-drop" if self.pool_resume_draft_drop else "--no-pool-resume-draft-drop")
        if self.slot_deadline_preempt:
            server_args.append("--slot-deadline-preempt")
        if self.slot_defer_aging is not None:
            server_args.extend(["--slot-defer-aging", self.slot_defer_aging])
        if self.decode_per_prefill is not None:
            server_args.extend(["--decode-per-prefill", self.decode_per_prefill])
        if self.prefill_chunk is not None:
            server_args.extend(["--prefill-chunk", self.prefill_chunk])
        if self.prefill_fair is not None:
            server_args.append("--prefill-fair" if self.prefill_fair else "--no-prefill-fair")
        if self.prefill_order is not None:
            server_args.extend(["--prefill-order", self.prefill_order])
        if self.prefill_max_wait_ms is not None:
            server_args.extend(["--prefill-max-wait-ms", self.prefill_max_wait_ms])
        if self.prefill_max_wait_passes is not None:
            server_args.extend(["--prefill-max-wait-passes", self.prefill_max_wait_passes])
        if self.prefill_priority is not None:
            server_args.append("--prefill-priority" if self.prefill_priority else "--no-prefill-priority")
        if self.prefill_priority_max_passes is not None:
            server_args.extend(["--prefill-priority-max-passes", self.prefill_priority_max_passes])
        if self.decode_per_prefill_interactive is not None:
            server_args.extend(["--decode-per-prefill-interactive", self.decode_per_prefill_interactive])
        if self.decode_per_prefill_batch is not None:
            server_args.extend(["--decode-per-prefill-batch", self.decode_per_prefill_batch])
        if self.decode_share_ms is not None:
            server_args.extend(["--decode-share-ms", self.decode_share_ms])
        if self.api_key:
            server_args.extend(["--api-key", self.api_key])
        if self.spec_draft_n_max:
            server_args.extend(["--spec-draft-n-max", self.spec_draft_n_max])
        if self.spec_draft_n_min is not None:
            server_args.extend(["--spec-draft-n-min", self.spec_draft_n_min])
        if self.spec_adaptive_n_max:
            server_args.append("--spec-adaptive-n-max")
        if self.spec_device_round:
            server_args.append("--spec-device-round")
        if self.spec_device_round_lazy:
            server_args.append("--spec-device-round-lazy")
        if self.tool_grammar_lazy:
            server_args.append("--tool-grammar-lazy")
        if self.spec_cost_depth:
            server_args.extend(["--spec-cost-depth", self.spec_cost_depth])
        if self.spec_draft_n_ubatch:
            server_args.extend(["--spec-draft-n-ubatch", self.spec_draft_n_ubatch])
        if self.spec_draft_n_gpu_layer:
            server_args.extend(["--spec-draft-ngl", self.spec_draft_n_gpu_layer])
        if self.spec_synth_len is not None:
            server_args.extend(["--spec-synth-len", self.spec_synth_len])
        if self.spec_synth_rates is not None:
            rates = ",".join(str(rate) for rate in self.spec_synth_rates)
            server_args.extend(["--spec-synth-rates", rates])
        if self.no_ui:
            server_args.append("--no-ui")
        if self.no_models_autoload:
            server_args.append("--no-models-autoload")
        if self.jinja:
            server_args.append("--jinja")
        else:
            server_args.append("--no-jinja")
        if self.reasoning_format is not None:
            server_args.extend(("--reasoning-format", self.reasoning_format))
        if self.reasoning is not None:
            server_args.extend(("--reasoning", self.reasoning))
        if self.chat_template:
            server_args.extend(["--chat-template", self.chat_template])
        if self.chat_template_file:
            server_args.extend(["--chat-template-file", self.chat_template_file])
        if self.prompt_hints:
            server_args.extend(["--prompt-hints", self.prompt_hints])
        if self.chat_input_special is not None:
            server_args.append("--chat-input-special" if self.chat_input_special else "--no-chat-input-special")
        if self.json_schema:
            server_args.extend(["--json-schema", self.json_schema])
        if self.mmproj_url:
            server_args.extend(["--mmproj-url", self.mmproj_url])
        if self.no_mmproj:
            server_args.append("--no-mmproj")
        if self.media_path:
            server_args.extend(["--media-path", self.media_path])
        if self.sleep_idle_seconds is not None:
            server_args.extend(["--sleep-idle-seconds", self.sleep_idle_seconds])
        if self.cache_ram is not None:
            server_args.extend(["--cache-ram", self.cache_ram])
        if self.cache_disk is not None:
            server_args.extend(["--cache-disk", self.cache_disk])
        if self.cache_disk_max_size is not None:
            server_args.extend(["--cache-disk-max-size", self.cache_disk_max_size])
        if self.cache_disk_min_tokens is not None:
            server_args.extend(["--cache-disk-min-tokens", self.cache_disk_min_tokens])
        if self.override_kv:
            server_args.extend(["--override-kv", self.override_kv])
        if self.load_mode is not None:
            server_args.extend(["--load-mode", self.load_mode])
        if self.lazy_mode is not None:
            server_args.extend(["--lazy-mode", self.lazy_mode])
        if self.n_cache_reuse is not None:
            server_args.extend(["--cache-reuse", self.n_cache_reuse])
        if self.n_ctx_checkpoints is not None:
            server_args.extend(["--ctx-checkpoints", self.n_ctx_checkpoints])
        if self.checkpoint_min_step is not None:
            server_args.extend(["--checkpoint-min-step", self.checkpoint_min_step])
        if self.checkpoint_grid is not None:
            server_args.extend(["--checkpoint-grid", self.checkpoint_grid])
        if self.checkpoint_no_sliver:
            server_args.append("--checkpoint-no-sliver")
        if self.checkpoint_tip_ubatch:
            server_args.append("--checkpoint-tip-ubatch")
        if self.cache_spill_seconds is not None:
            server_args.extend(["--cache-tier-spill-seconds", self.cache_spill_seconds])
        if self.cache_tier_disk_mib is not None:
            server_args.extend(["--cache-tier-disk-mib", self.cache_tier_disk_mib])
        if self.cache_reap_seconds is not None:
            server_args.extend(["--cache-tier-reap-seconds", self.cache_reap_seconds])
        if self.cache_wt_tokens is not None:
            server_args.extend(["--cache-tier-wt-tokens", self.cache_wt_tokens])
        if self.cache_wt_delay is not None:
            server_args.extend(["--cache-tier-wt-delay", self.cache_wt_delay])
        if self.cache_ckpt_tokens is not None:
            server_args.extend(["--cache-tier-ckpt-tokens", self.cache_ckpt_tokens])
        if self.idle_write_seconds is not None:
            server_args.extend(["--cache-tier-idle-write-seconds", self.idle_write_seconds])
        if self.cache_chunk_tokens is not None:
            server_args.extend(["--cache-tier-chunk-tokens", self.cache_chunk_tokens])
        if self.cache_wt_permit_mib is not None:
            server_args.extend(["--cache-tier-wt-permit-mib", self.cache_wt_permit_mib])
        if self.cache_wt_stage_mib is not None:
            server_args.extend(["--cache-tier-wt-stage-mib", self.cache_wt_stage_mib])
        if self.cache_group_tokens is not None:
            server_args.extend(["--cache-tier-group-tokens", self.cache_group_tokens])
        if self.cache_degrade_keep_draft is not None:
            server_args.extend(["--cache-tier-degrade-keep-draft" if self.cache_degrade_keep_draft
                                else "--no-cache-tier-degrade-keep-draft"])
        if self.cache_record_tokens is not None:
            server_args.extend(["--cache-tier-record-tokens", self.cache_record_tokens])
        if self.cache_respell is not None:
            server_args.extend(["--cache-tier-respell" if self.cache_respell else "--no-cache-tier-respell"])
        if self.cache_respell_control is not None:
            server_args.extend(["--cache-tier-respell-control" if self.cache_respell_control else "--no-cache-tier-respell-control"])
        if self.cache_hold_tip is not None:
            server_args.extend(["--cache-tier-hold-tip" if self.cache_hold_tip else "--no-cache-tier-hold-tip"])
        if self.cache_record_shape is not None:
            server_args.extend(["--cache-tier-record-shape", self.cache_record_shape])
        if self.cache_state_dtype is not None:
            server_args.extend(["--cache-tier-state-dtype", self.cache_state_dtype])
        if self.cache_write_at_reply_end is not None:
            server_args.extend(["--cache-tier-write-at-reply-end", self.cache_write_at_reply_end])
        if self.cache_disk_peer is not None:
            for peer in self.cache_disk_peer:
                server_args.extend(["--cache-tier-disk-peer", peer])
        if self.extra_args is not None:
            server_args.extend(self.extra_args)
        if self.cache_peer_refresh_ms is not None:
            server_args.extend(["--cache-tier-peer-refresh-ms", self.cache_peer_refresh_ms])
        if self.cache_dirs is not None:
            for d in self.cache_dirs:
                server_args.extend(["--cache-tier-dir", d])
        if self.cache_stage_mib is not None:
            server_args.extend(["--cache-tier-stage-mib", self.cache_stage_mib])
        if self.cache_restore_unit_mib is not None:
            server_args.extend(["--cache-tier-restore-unit-mib", self.cache_restore_unit_mib])
        if self.restore_install_slice_ms is not None:
            server_args.extend(["--restore-install-slice-ms", self.restore_install_slice_ms])
        if self.cache_spill_checkpoint_mib is not None:
            server_args.extend(["--cache-tier-spill-checkpoint-mib", self.cache_spill_checkpoint_mib])
        if self.cache_carry_ckpt_trail is not None:
            server_args.extend(["--cache-tier-carry-ckpt-trail" if self.cache_carry_ckpt_trail
                                else "--no-cache-tier-carry-ckpt-trail"])
        if self.cache_shed_unwritten_ckpt is not None:
            server_args.extend(["--cache-tier-shed-unwritten-ckpt" if self.cache_shed_unwritten_ckpt
                                else "--no-cache-tier-shed-unwritten-ckpt"])
        if self.host_ram_budget_mib is not None:
            server_args.extend(["--host-ram-budget-mib", self.host_ram_budget_mib])
        if self.cache_ckpt_trail_keep is not None:
            server_args.extend(["--cache-tier-ckpt-trail-keep", self.cache_ckpt_trail_keep])
        if self.cache_wt_trail_keep is not None:
            server_args.extend(["--cache-tier-wt-trail-keep", self.cache_wt_trail_keep])
        if self.cache_ckpt_interval_names is not None:
            server_args.extend(["--cache-tier-ckpt-interval-names" if self.cache_ckpt_interval_names
                                else "--no-cache-tier-ckpt-interval-names"])
        if self.cache_ckpt_tier is not None:
            server_args.extend(["--cache-tier-ckpt-tier" if self.cache_ckpt_tier
                                else "--no-cache-tier-ckpt-tier"])
        if self.cache_record_at_tip is not None:
            server_args.extend(["--cache-tier-record-at-tip" if self.cache_record_at_tip
                                else "--no-cache-tier-record-at-tip"])
        if self.cache_spill_grouped is not None:
            server_args.extend(["--cache-tier-spill-grouped" if self.cache_spill_grouped
                                else "--no-cache-tier-spill-grouped"])
        if self.cache_covered_release is not None:
            server_args.extend(["--cache-tier-covered-release" if self.cache_covered_release
                                else "--no-cache-tier-covered-release"])
        if self.cache_near_superseded is not None:
            server_args.extend(["--cache-tier-near-superseded", self.cache_near_superseded])
        if self.cache_near_superseded_min_tokens is not None:
            server_args.extend(["--cache-tier-near-superseded-min-tokens", self.cache_near_superseded_min_tokens])
        if self.no_cache_idle_slots:
            server_args.append("--no-cache-idle-slots")
        if self.pool_min_ctx is not None:
            server_args.extend(["--pool-min-ctx", self.pool_min_ctx])
        if self.pool_static:
            server_args.append("--pool-static")
        if self.pool_min_grow is not None:
            server_args.extend(["--pool-min-grow", self.pool_min_grow])
        if self.pool_free_idle_first is not None:
            server_args.extend(["--pool-free-idle-first" if self.pool_free_idle_first
                                else "--no-pool-free-idle-first"])
        if self.pool_admit is not None:
            server_args.extend(["--pool-admit", self.pool_admit])
        if self.pool_turn_tokens is not None:
            server_args.extend(["--pool-turn-tokens", self.pool_turn_tokens])
        if self.pool_grow_refuse_ms is not None:
            server_args.extend(["--pool-grow-refuse-ms", self.pool_grow_refuse_ms])
        if self.pool_restore_evict:
            server_args.extend(["--pool-restore-evict"])
        if self.pool_restore_wait_ms is not None:
            server_args.extend(["--pool-restore-wait-ms", self.pool_restore_wait_ms])
        if self.pool_suspend_host_max_mib is not None:
            server_args.extend(["--pool-suspend-host-max-mib", self.pool_suspend_host_max_mib])
        if self.pool_suspend_abandon_s is not None:
            server_args.extend(["--pool-suspend-abandon-s", self.pool_suspend_abandon_s])
        if self.state_buf_pool_max_mib is not None:
            server_args.extend(["--state-buf-pool-max-mib", self.state_buf_pool_max_mib])
        if self.state_buf_pool_idle_seconds is not None:
            server_args.extend(["--state-buf-pool-idle-seconds", self.state_buf_pool_idle_seconds])
        if self.no_kv_unified_preempt:
            server_args.append("--no-kv-unified-preempt")
        if self.ui_mcp_proxy:
            server_args.append("--ui-mcp-proxy")
        if self.ui_mcp_proxy_allow_private_urls:
            server_args.append("--ui-mcp-proxy-allow-private-urls")
        if self.media_allow_private_urls:
            server_args.append("--media-allow-private-urls")
        if self.allow_unauthenticated_tools:
            server_args.append("--allow-unauthenticated-tools")
        if self.server_tools:
            server_args.extend(["--tools", self.server_tools])
        if self.server_tools_runtime:
            server_args.extend(["--tools-runtime", self.server_tools_runtime])
        if self.mcp_servers_config:
            server_args.extend(["--mcp-servers-config", self.mcp_servers_config])
        if self.mcp_servers_json:
            server_args.extend(["--mcp-servers-json", self.mcp_servers_json])
        if self.backend_sampling:
            server_args.append("--backend_sampling")
        if self.gcp_compat:
            env["AIP_MODE"] = "PREDICTION"
            env["AIP_HTTP_PORT"] = str(self.server_port)

        args = [str(arg) for arg in [server_path, *server_args]]

        # the log file belongs to one test, do not share it
        reuse = self.reuse and not self.log_path
        reuse_key = (tuple(args), tuple(sorted((k, v) for k, v in env.items() if k != "PYTEST_CURRENT_TEST")))
        if reuse and self._adopt_shared_server(reuse_key):
            print(f"tests: reusing server pid={self.process.pid}")
            return
        # all servers of a worker use the same port
        stop_shared_server()

        print(f"tests: starting server with: {' '.join(args)}")

        # the port has to be ours before the server asks for it. Two ways it was not: the previous server on this
        # port (load_all() starts them back-to-back) had not let go yet, and a port inside the kernel's ephemeral
        # range was taken by somebody's outbound connection. Either way the server died with "couldn't bind" and
        # the test read as "Server process died with return code 1" - 298 verdicts in one run. Wait for it.
        try:
            self._wait_port_free()
        except RuntimeError as err:
            raise _PortTaken(str(err)) from err

        flags = 0
        if "nt" == os.name:
            flags |= subprocess.CREATE_NEW_PROCESS_GROUP
            if not self.share_console:
                flags |= subprocess.DETACHED_PROCESS
                flags |= subprocess.CREATE_NO_WINDOW

        if self.log_path:
            self._log = open(self.log_path, "w")
        else:
            self._log = sys.stdout

        self.process = subprocess.Popen(
            [str(arg) for arg in [server_path, *server_args]],
            creationflags=flags,
            stdout=self._log,
            stderr=self._log if self._log != sys.stdout else sys.stdout,
            env=env,
        )
        server_instances.add(self)

        print(f"server pid={self.process.pid}, pytest pid={os.getpid()}")

        # wait for server to start. Readiness alone is not enough: a 200 from whatever answers is exactly how a
        # leftover server from an earlier test made a later test pass against a process it never started
        start_time = time.time()
        last_print_time = start_time
        while time.time() - start_time < timeout_seconds:
            try:
                response = self.make_request("GET", "/health", headers={
                    "Authorization": f"Bearer {self.api_key}" if self.api_key else None
                })
                if response.status_code == 200:
                    # and it is ours: the socket on this port must belong to the child this call started, or to a
                    # grandchild of it - a server wrapped in a tracer or a shell is still the one we started
                    owner = listening_pid(self.server_port)
                    if owner is not None and not self._owns_pid(owner):
                        raise RuntimeError(f"port {self.server_port} is answered by pid {owner}, "
                                           f"not by this server (pid {self.process.pid})")
                    self.ready = True
                    self.ready = True
                    if reuse:
                        shared_server = SharedServer(reuse_key, self.process)
                        server_instances.discard(self)
                    return  # server is ready, and it is the one we started
            except Exception as e:
                pass
            # Check if process died
            if self.process.poll() is not None:
                # a port another process took between the free check and the server's bind is not this test's
                # failure: take another port, as for a port held when the server was launched
                if self._log_says_bind_failed():
                    raise _PortTaken(f"port {self.server_port} was taken before the server bound it")
                raise RuntimeError(f"Server process died with return code {self.process.returncode}")

            if time.time() - last_print_time >= 1.0:
                print(f"Waiting for server to start...")
                last_print_time = time.time()
            time.sleep(0.01)
        raise TimeoutError(f"Server did not start within {timeout_seconds} seconds")

    def _log_says_bind_failed(self) -> bool:
        # the server's own words when it could not take its port: its log is the file it was started with
        path = getattr(self, "log_path", None)
        if not path:
            return False
        try:
            with open(path, errors="replace") as f:
                return "couldn't bind HTTP server socket" in f.read()
        except OSError:
            return False

    def _wait_port_free(self, timeout_s: float = 2.0) -> None:
        import socket
        try:
            with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
                lo, hi = (int(x) for x in f.read().split())
            if lo <= self.server_port <= hi:
                print(f"tests: WARNING port {self.server_port} is inside the ephemeral range {lo}-{hi}; "
                      f"an outbound connection can take it from under the server - set PORT below {lo}")
        except Exception:
            pass
        deadline = time.time() + timeout_s
        waited = False
        while True:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.server_host, self.server_port))
                break
            except OSError:
                if time.time() >= deadline:
                    # starting anyway means the requests go to whatever holds the port - a previous test's server,
                    # or another run's - and every assertion after that is about the wrong process
                    raise RuntimeError(f"tests: port {self.server_port} is held by another process after "
                                       f"{timeout_s:.0f} s; a server cannot be started on it")
                waited = True
                time.sleep(0.2)
            finally:
                sock.close()
        if waited:
            print(f"tests: waited for port {self.server_port} to be free")

    def stop(self) -> None:
        if self._port_claimed:
            release_port(self.server_port)
            self._port_claimed = False

        if self.external_server:
            print("[external_server]: Not stopping external server")
            return
        if self in server_instances:
            server_instances.remove(self)
        if shared_server is not None and self.process is shared_server.process:
            # keep it running for the next test
            self.process = None
            return
        if self.process:
            terminate_process(self.process, ctrl_break=self.share_console)
            self.process = None
        if hasattr(self, '_log') and self._log != sys.stdout:
            self._log.close()

    def _adopt_shared_server(self, reuse_key: tuple) -> bool:
        if shared_server is None or shared_server.key != reuse_key or shared_server.process.poll() is not None:
            return False
        self.process = shared_server.process
        try:
            response = self.make_request("GET", "/health", headers={
                "Authorization": f"Bearer {self.api_key}" if self.api_key else None
            }, timeout=5)
            if response.status_code == 200:
                self.ready = True
                return True
        except Exception:
            pass
        self.process = None
        return False

    def make_url(self, path: str, host: str | None = None) -> str:
        if host is None:
            host = self.server_host.split(",")[0].strip()
            # a wildcard bind cannot be connected to on Windows
            host = {"0.0.0.0": "127.0.0.1", "::": "[::1]"}.get(host, host)
        return f"http://{host}:{self.server_port}{path}"

    def make_request(
        self,
        method: str,
        path: str,
        data: dict | Any | None = None,
        headers: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
        host: str | None = None,
    ) -> ServerResponse:
        url = self.make_url(path, host)
        parse_body = False
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=timeout)
            parse_body = True
        elif method == "POST":
            response = requests.post(url, headers=headers, json=data, timeout=timeout)
            parse_body = True
        elif method == "DELETE":
            response = requests.delete(url, headers=headers, timeout=timeout)
            parse_body = True
        elif method == "OPTIONS":
            response = requests.options(url, headers=headers, timeout=timeout)
        else:
            raise ValueError(f"Unimplemented method: {method}")
        result = ServerResponse()
        result.headers = dict(response.headers)
        result.status_code = response.status_code
        if parse_body:
            try:
                result.body = response.json()
            except (JSONDecodeError, requests.exceptions.JSONDecodeError):
                result.body = response.text
        else:
            result.body = None
        print("Response from server", json.dumps(result.body, indent=2))
        return result

    def make_sock_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    ) -> ServerResponse:
        """ a request over the service UNIX socket (--service-sock) """
        assert self.service_sock is not None
        conn = _UnixHTTPConnection(self.service_sock, timeout=timeout)
        body = json.dumps(data).encode() if data is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        result = ServerResponse()
        result.headers = dict(response.getheaders())
        result.status_code = response.status
        text = response.read().decode("utf-8")
        conn.close()
        try:
            result.body = json.loads(text)
        except JSONDecodeError:
            result.body = text
        print("Response from service socket", json.dumps(result.body, indent=2))
        return result

    def make_stream_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        headers: dict | None = None,
        host: str | None = None,
    ) -> Iterator[dict]:
        url = self.make_url(path, host)
        if method == "POST":
            response = requests.post(url, headers=headers, json=data, stream=True)
        else:
            raise ValueError(f"Unimplemented method: {method}")
        if response.status_code != 200:
            raise ServerError(response.status_code, response.json())
        for line_bytes in response.iter_lines():
            line = line_bytes.decode("utf-8")
            if '[DONE]' in line:
                break
            elif line.startswith('data: '):
                data = json.loads(line[6:])
                print("Partial response from server", json.dumps(data, indent=2))
                yield data

    def make_any_request(
        self,
        method: str,
        path: str,
        data: dict | None = None,
        headers: dict | None = None,
        timeout: float | None = DEFAULT_REQUEST_TIMEOUT,
    ) -> dict:
        stream = data.get('stream', False)
        if stream:
            content: list[str] = []
            reasoning_content: list[str] = []
            tool_calls: list[dict] = []
            finish_reason: Optional[str] = None

            content_parts = 0
            reasoning_content_parts = 0
            tool_call_parts = 0
            arguments_parts = 0

            for chunk in self.make_stream_request(method, path, data, headers):
                if chunk['choices']:
                    assert len(chunk['choices']) == 1, f'Expected 1 choice, got {len(chunk["choices"])}'
                    choice = chunk['choices'][0]
                    if choice['delta'].get('content') is not None:
                        assert len(choice['delta']['content']) > 0, f'Expected non empty content delta!'
                        content.append(choice['delta']['content'])
                        content_parts += 1
                    if choice['delta'].get('reasoning_content') is not None:
                        assert len(choice['delta']['reasoning_content']) > 0, f'Expected non empty reasoning_content delta!'
                        reasoning_content.append(choice['delta']['reasoning_content'])
                        reasoning_content_parts += 1
                    if choice['delta'].get('finish_reason') is not None:
                        finish_reason = choice['delta']['finish_reason']
                    for tc in choice['delta'].get('tool_calls', []):
                        if 'function' not in tc:
                            raise ValueError(f"Expected function type, got {tc['type']}")
                        if tc['index'] >= len(tool_calls):
                            assert 'id' in tc
                            assert tc.get('type') == 'function'
                            assert 'function' in tc and 'name' in tc['function'] and len(tc['function']['name']) > 0, \
                                f"Expected function call with name, got {tc.get('function')}"
                            tool_calls.append(dict(
                                id="",
                                type="function",
                                function=dict(
                                    name="",
                                    arguments="",
                                )
                            ))
                        tool_call = tool_calls[tc['index']]
                        if tc.get('id') is not None:
                            tool_call['id'] = tc['id']
                        fct = tc['function']
                        assert 'id' not in fct, f"Function call should not have id: {fct}"
                        if fct.get('name') is not None:
                            tool_call['function']['name'] = tool_call['function'].get('name', '') + fct['name']
                        if fct.get('arguments') is not None:
                            tool_call['function']['arguments'] += fct['arguments']
                            arguments_parts += 1
                        tool_call_parts += 1
                else:
                    # When `include_usage` is True (the default), we expect the last chunk of the stream
                    # immediately preceding the `data: [DONE]` message to contain a `choices` field with an empty array
                    # and a `usage` field containing the usage statistics (n.b., llama-server also returns `timings` in
                    # the last chunk)
                    assert 'usage' in chunk, f"Expected finish_reason in chunk: {chunk}"
                    assert 'timings' in chunk, f"Expected finish_reason in chunk: {chunk}"
            print(f'Streamed response had {content_parts} content parts, {reasoning_content_parts} reasoning_content parts, {tool_call_parts} tool call parts incl. {arguments_parts} arguments parts')
            result = dict(
                choices=[
                    dict(
                        index=0,
                        finish_reason=finish_reason,
                        message=dict(
                            role='assistant',
                            content=''.join(content) if content else None,
                            reasoning_content=''.join(reasoning_content) if reasoning_content else None,
                            tool_calls=tool_calls if tool_calls else None,
                        ),
                    )
                ],
            )
            print("Final response from server", json.dumps(result, indent=2))
            return result
        else:
            response = self.make_request(method, path, data, headers, timeout=timeout)
            assert response.status_code == 200, f"Server returned error: {response.status_code}"
            return response.body



server_instances: Set[ServerProcess] = set()


class SharedServer:
    def __init__(self, key: tuple, process: subprocess.Popen):
        self.key = key
        self.process = process


shared_server: SharedServer | None = None


def terminate_process(process: subprocess.Popen, ctrl_break: bool = False) -> None:
    print(f"Stopping server with pid={process.pid}")
    # terminate() kills the process on Windows, the console event lets the server shut down cleanly
    if sys.platform == "win32" and ctrl_break:
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print(f"Server pid={process.pid} did not terminate in time, killing")
        process.kill()
        process.wait(timeout=5)
    except Exception as e:
        print(f"Error waiting for server: {e}")


def stop_shared_server() -> None:
    global shared_server
    if shared_server is None:
        return
    server, shared_server = shared_server, None
    terminate_process(server.process)

# tiny decision models for the /v1/systemone tests, by decision type, see ServerPreset.tinydecision()
TINY_DECISION_MODELS = {
    "lfm3-d1":                 "ggml-org-dev/tiny-d1-2B-for-testing-GGUF:Q4_0",
    "lfm3-d1-omni":            "ggml-org-dev/tiny-d1-Omni-2B-for-testing-GGUF:Q4_0",
    "lfm2-d1":                 "ggml-org-dev/tiny-d1-3B-for-testing-GGUF:Q4_0",
    "lfm2-d1-omni":            "ggml-org-dev/tiny-d1-omni-600M-for-testing-GGUF:Q4_0",
    "lev":                     "ggml-org-dev/tiny-lev-for-testing-GGUF:Q4_0",
    "kev":                     "ggml-org-dev/tiny-kev-4b-for-testing-GGUF:Q4_0",
    "nimble":                  "ggml-org-dev/tiny-Bespoke-Nimble-9B-v3-for-testing-GGUF:Q4_0",
    "pplx-decider":            "ggml-org-dev/tiny-pplx-decider-v1-27b-for-testing-GGUF:Q4_0",
    "vllm-d3":                 "ggml-org-dev/tiny-d3-nano-for-testing-GGUF:Q4_0",
    "h2o-lightning":           "ggml-org-dev/tiny-h2o-lightning-4b-for-testing-GGUF:Q4_0",
    "vllm-decision2":          "ggml-org-dev/tiny-Decision-2.0-Kai-0.6B-for-testing-GGUF:Q4_0",
    "granite-switch":          "ggml-org-dev/tiny-granite-switch-4.1-8b-for-testing-GGUF:Q4_0",
    "clef":                    "ggml-org-dev/tiny-clef-for-testing-GGUF:Q4_0",
    "clef-omni":               "ggml-org-dev/tiny-clef-omni-for-testing-GGUF:Q4_0",
    "nemotron-decision":       "ggml-org-dev/tiny-nemotron-decision-for-testing-GGUF:Q4_0",
    "openbmb-minicpm-ocr-jev": "ggml-org-dev/tiny-MiniCPM-OCR-Jev-for-testing-GGUF:Q4_0",
}


class ServerPreset:
    @staticmethod
    def load_all() -> None:
        """ Load all server presets to ensure model files are cached. """
        servers: List[ServerProcess] = [
            method()
            for name, method in ServerPreset.__dict__.items()
            if callable(method) and name not in ("load_all", "tinydecision")
        ]
        servers += [ServerPreset.tinydecision(decision_type) for decision_type in TINY_DECISION_MODELS]
        for server in servers:
            server.offline = False
            server.start()
            server.stop()

    @staticmethod
    def tinyllama2() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/test-model-stories260K"
        server.model_hf_file = None
        server.model_alias = "tinyllama-2"
        server.n_ctx = 512
        server.n_batch = 32
        server.n_slots = 2
        server.n_predict = 64
        server.seed = 42
        return server

    @staticmethod
    def bert_bge_small() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/bert-bge-small-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "bert-bge-small"
        server.n_ctx = 512
        server.n_batch = 128
        server.n_ubatch = 128
        server.n_slots = 2
        server.seed = 42
        server.server_embeddings = True
        return server

    @staticmethod
    def bert_bge_small_with_fa() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/bert-bge-small-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "bert-bge-small"
        server.n_ctx = 1024
        server.n_batch = 300
        server.n_ubatch = 300
        server.n_slots = 2
        server.fa = "on"
        server.seed = 42
        server.server_embeddings = True
        return server

    @staticmethod
    def tinyllama_infill() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/test-model-stories260K-infill"
        server.model_hf_file = None
        server.model_alias = "tinyllama-infill"
        server.n_ctx = 2048
        server.n_batch = 1024
        server.n_slots = 1
        server.n_predict = 64
        server.temperature = 0.0
        server.seed = 42
        return server

    @staticmethod
    def stories15m_moe() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/stories15M_MOE"
        server.model_hf_file = "stories15M_MOE-F16.gguf"
        server.model_alias = "stories15m-moe"
        server.n_ctx = 2048
        server.n_batch = 1024
        server.n_slots = 1
        server.n_predict = 64
        server.temperature = 0.0
        server.seed = 42
        return server

    @staticmethod
    def jina_reranker_tiny() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        server.model_hf_repo = "ggml-org-dev/jina-reranker-v1-tiny-en-GGUF"
        server.model_hf_file = "ggml-model-f16.gguf"
        server.model_alias = "jina-reranker"
        server.n_ctx = 512
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        server.server_reranking = True
        return server

    @staticmethod
    def tinylaya() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        local_model = os.environ.get("TINYLAYA_LOCAL_MODEL")
        server.model_hf_file = None
        if local_model:
            server.model_file = local_model
            server.model_hf_repo = None
        else:
            server.model_hf_repo = "ggml-org-dev/tinylaya-for-testing-gguf"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_ubatch = 512
        server.n_slots = 2
        server.seed = 42
        return server

    @staticmethod
    def tinyopenjev() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyopenjev-for-testing-gguf:Q8_0"
        server.n_ctx = 4096
        server.n_batch = 512
        server.n_slots = 4
        server.seed = 42
        return server

    @staticmethod
    def tinydecision(decision_type: str) -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = TINY_DECISION_MODELS[decision_type]
        server.n_ctx = 4096
        # non-causal models: the whole prompt must fit in one ubatch
        server.n_batch = 1024
        server.n_ubatch = 1024
        server.n_slots = 2
        server.seed = 42
        return server

    @staticmethod
    def tinygemma3() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
        server.model_alias = "tinygemma3"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 2
        server.n_predict = 4
        server.seed = 42
        return server

    @staticmethod
    def tinylfm3omni() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyLFM3-Omni-for-testing-gguf:Q2_K"
        server.model_alias = "tinylfm3omni"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def tinypockettts() -> ServerProcess:
        # tts only, with voice cloning
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyPocketTTS-for-testing-gguf:Q8_0"
        server.model_alias = "tinypockettts"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def tinyvoxtralrt() -> ServerProcess:
        # live transcription only, no chat
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/tinyVoxtral-Realtime-for-testing-gguf:Q8_0"
        server.model_alias = "tinyvoxtralrt"
        server.n_ctx = 1024
        server.n_batch = 512
        server.n_slots = 1
        server.seed = 42
        return server

    @staticmethod
    def small_test() -> ServerProcess:
        # ~95M Qwen3.5 based VLM with MTP head: chat, tool calling, OCR and draft-mtp in one fixture
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # mmproj is already provided by HF registry API
        server.model_hf_file = None
        server.model_hf_repo = "ggml-org-dev/small-test:F16"
        server.model_alias = "small-test"
        server.jinja = True
        server.n_ctx = 8192
        server.n_batch = 2048
        server.n_slots = 2
        server.n_predict = 512
        server.seed = 42
        return server

    @staticmethod
    def router() -> ServerProcess:
        server = ServerProcess()
        server.offline = True # will be downloaded by load_all()
        # router server has no models
        server.model_file = None
        server.model_alias = None
        server.model_hf_repo = None
        server.model_hf_file = None
        server.n_ctx = 1024
        server.n_batch = 16
        server.n_slots = 1
        server.n_predict = 16
        server.seed = 42
        return server


def parallel_function_calls(function_list: List[Tuple[Callable[..., Any], Tuple[Any, ...]]]) -> List[Any]:
    """
    Run multiple functions in parallel and return results in the same order as calls. Equivalent to Promise.all in JS.

    Example usage:

    results = parallel_function_calls([
        (func1, (arg1, arg2)),
        (func2, (arg3, arg4)),
    ])
    """
    results = [None] * len(function_list)
    exceptions = []

    def worker(index, func, args):
        try:
            result = func(*args)
            results[index] = result
        except Exception as e:
            exceptions.append((index, str(e)))

    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (func, args) in enumerate(function_list):
            future = executor.submit(worker, i, func, args)
            futures.append(future)

        # Wait for all futures to complete
        for future in as_completed(futures):
            pass

    # Check if there were any exceptions
    if exceptions:
        print("Exceptions occurred:")
        for index, error in exceptions:
            print(f"Function at index {index}: {error}")

    return results


def match_regex(regex: str, text: str) -> bool:
    return (
        re.compile(
            regex, flags=RegexFlag.IGNORECASE | RegexFlag.MULTILINE | RegexFlag.DOTALL
        ).search(text)
        is not None
    )


def download_file(url: str, output_file_path: str | None = None) -> str:
    """
    Download a file from a URL to a local path. If the file already exists, it will not be downloaded again.

    output_file_path is the local path to save the downloaded file. If not provided, the file will be saved in the root directory.

    Returns the local path of the downloaded file.
    """
    file_name = url.split('/').pop()
    output_file = f'./tmp/{file_name}' if output_file_path is None else output_file_path
    if not os.path.exists(output_file):
        # the default ./tmp is not in git: wget's temp file is made beside the target and needs the directory
        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
        print(f"Downloading {url} to {output_file}")
        wget.download(url, out=output_file)
        print(f"Done downloading to {output_file}")
    else:
        print(f"File already exists at {output_file}")
    return output_file


def get_lan_ip(server: ServerProcess) -> str | None:
    # address of the interface that routes outside, no packet is sent
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
    except OSError:
        return None
    if ip.startswith("127."):
        return None
    # a host can fail to reach its own LAN address (firewall, VPN, system proxy)
    try:
        requests.get(server.make_url("/health", host=ip), timeout=LAN_PROBE_TIMEOUT)
    except requests.exceptions.RequestException:
        return None
    return ip


def is_slow_test_allowed():
    return os.environ.get("SLOW_TESTS") == "1" or os.environ.get("SLOW_TESTS") == "ON"


# --- per-test server logs -------------------------------------------------------------------------------
# A test that reads the server log gets a fresh temp dir from server_log_path(); conftest removes every
# dir after the test (LLAMA_TESTS_KEEP_LOGS=1 keeps them) and fails the test if a log passed SERVER_LOG_CAP.
# Why: /tmp on the lab box is a 93 GB tmpfs, one spinning server wrote 49 GB into it in one test and 83
# leftover dirs held 4 GB of RAM (2026-09-18).
SERVER_LOG_CAP = 512 << 20
_TEST_TMP_DIRS: list = []


def take_tmpdir(prefix: str = "llama-test-") -> str:
    import tempfile
    d = tempfile.mkdtemp(prefix=prefix)
    _TEST_TMP_DIRS.append(d)
    return d


def server_log_path() -> str:
    return os.path.join(take_tmpdir("llama-srvlog-"), "srv.log")


def cleanup_test_tmpdirs() -> list:
    """remove the registered dirs; returns the logs that passed SERVER_LOG_CAP (checked before removal)"""
    import shutil
    oversized = []
    while _TEST_TMP_DIRS:
        d = _TEST_TMP_DIRS.pop()
        log = os.path.join(d, "srv.log")
        try:
            if os.path.getsize(log) > SERVER_LOG_CAP:
                oversized.append((log, os.path.getsize(log)))
        except OSError:
            pass
        # LLAMA_TESTS_KEEP_LOGS keeps the LOGS - a dir with a srv.log - not spill dirs: those hold the L2 files
        # a test wrote (~1 GB each) and 198 of them held 11 GB of the lab box's tmpfs (2026-09-19)
        if not (os.environ.get("LLAMA_TESTS_KEEP_LOGS") and os.path.exists(log)):
            shutil.rmtree(d, ignore_errors=True)
    return oversized



def make_pcm16(seconds: float = 1.0, rate: int = 16000, freq: float = 440.0) -> bytes:
    """ sine tone as raw PCM16 mono samples """
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *(int(0.3 * 32767 * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def make_wav(seconds: float = 1.0, rate: int = 16000, freq: float = 440.0) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(make_pcm16(seconds, rate, freq))
    return buf.getvalue()
