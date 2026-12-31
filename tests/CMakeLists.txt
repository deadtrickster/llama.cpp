find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/cases-yield.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})
llama_build(test-seq-max-resize.cpp)
llama_build(test-memory-cells-free.cpp)
llama_build(test-kv-resize-tensor.cpp)
# the MoE FFN in the SHEXP_FIRST order gives the same bits every run, also next to a second context (needs a GPU)
llama_build(test-moe-h16-det.cpp)
llama_build(test-n-ctx-resize.cpp)
llama_build(test-kpool-resize.cpp)
llama_build(test-skinny-bits.cpp)
llama_build_and_test(test-state-buf-pool.cpp LABEL behavior)
llama_build_and_test(test-state-buf-arena-peaks.cpp LABEL behavior)
llama_build_and_test(test-state-buf-arena-resident.cpp LABEL behavior)
llama_build_and_test(test-state-buf-arena-grow.cpp LABEL behavior)
llama_build_and_test(test-mem-plan-measured.cpp LABEL behavior)
llama_build_and_test(test-granule-arena.cpp LABEL behavior)
llama_build_and_test(test-spec-policy.cpp LABEL behavior)
llama_build_and_test(test-loop-guard.cpp LABEL behavior)
llama_build_and_test(test-cuda-p2p-probe.cpp LABEL behavior)
llama_build_and_test(test-longterm-pin.cpp LABEL behavior)
llama_build_and_test(test-cuda-graph-cache.cpp LABEL behavior)
llama_build_and_test(test-cuda-graph-bytes.cpp LABEL behavior)
# [indexer-rows] needs a CUDA device, so it is built and not registered: run it by hand in a GPU window
llama_build(test-cuda-indexer-rows.cpp)
# [pf-group] the first rows of a prefill matmul on R*G rows against R rows alone; run on the GPU by hand
llama_build(test-row-invariance.cpp)
llama_build_and_test(test-cuda-graph-spares.cpp LABEL behavior)
llama_build_and_test(test-cuda-graph-exec.cpp LABEL behavior)
llama_build_and_test(test-cuda-scratch-free.cpp LABEL behavior)
llama_build_and_test(test-cuda-moe-h16-stash.cpp LABEL behavior)
llama_build_and_test(test-cuda-pool.cpp LABEL behavior)
# compiles llama-pread.cpp in: the prefetch is internal to libllama
if (NOT WIN32)
    llama_build_and_test(test-pread-prefetch.cpp ${PROJECT_SOURCE_DIR}/src/llama-pread.cpp LINK ggml LABEL behavior)
    target_include_directories(test-pread-prefetch PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
endif()

# the row-group store: dedup, journal, hole punching. No model and no server - one copy per group, a torn
# journal tail costing only the records after it, a punch leaving its neighbour alone are all temp-directory questions
llama_build_and_test(test-cache-pack.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-pack.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-vfs.cpp LABEL behavior)
target_include_directories(test-cache-pack PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(test-cache-pack PRIVATE vendor::hash cpp-httplib)
llama_build(bench-cache-stream.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-pack.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-vfs.cpp)
target_include_directories(bench-cache-stream PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
target_link_libraries(bench-cache-stream PRIVATE vendor::hash cpp-httplib)

# [serve-uring] the sidecar's io_uring serve against the httplib one, byte for byte, with the data thread's
# allocations counted: none once warm. bench-cache-serve drives concurrent ranges at a running sidecar
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    llama_build_and_test(test-cache-serve-uring.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-serve-uring.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-vfs.cpp LABEL behavior)
    target_include_directories(test-cache-serve-uring PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
    target_link_libraries(test-cache-serve-uring PRIVATE cpp-httplib)
    llama_build(bench-cache-serve.cpp ${PROJECT_SOURCE_DIR}/tools/server/cache-vfs.cpp)
    target_include_directories(bench-cache-serve PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/vendor)
    target_link_libraries(bench-cache-serve PRIVATE cpp-httplib)
    if (LLAMA_ZSTD_INCLUDE AND LLAMA_ZSTD_LIB)
        foreach(t test-cache-serve-uring bench-cache-serve)
            target_include_directories(${t} PRIVATE ${LLAMA_ZSTD_INCLUDE})
            target_compile_definitions(${t} PRIVATE LLAMA_CACHE_ZSTD)
            target_link_libraries(${t} PRIVATE ${LLAMA_ZSTD_LIB})
        endforeach()
    endif()
endif()

# [sched] EXPLAIN ring, statistics and the shadow cost model, no model: bounded, allocation-free, trust transitions
llama_build_and_test(test-server-sched-observe.cpp ${PROJECT_SOURCE_DIR}/tools/server/server-sched-observe.cpp LABEL behavior)
target_include_directories(test-server-sched-observe PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

# [rt-sched] the decode scheduler's policy against a simulated device, no model
llama_build_and_test(test-rt-sched.cpp ${PROJECT_SOURCE_DIR}/tools/server/server-rt-sched.cpp LABEL behavior)
target_include_directories(test-rt-sched PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

# [backfill] the head-of-line reservation and its measured rates, no model
llama_build_and_test(test-server-backfill.cpp ${PROJECT_SOURCE_DIR}/tools/server/server-backfill.cpp LABEL behavior)
target_include_directories(test-server-backfill PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
llama_build_and_test(test-server-sched-eta.cpp ${PROJECT_SOURCE_DIR}/tools/server/server-sched-eta.cpp LABEL behavior)
target_include_directories(test-server-sched-eta PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/tests/pre-tokenizer)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-sampler-snapshot.cpp  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    llama_build_and_test(test-grammar-trigger-bound.cpp  LABEL behavior  LINK llama  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
    llama_build_and_test(test-speculative-ngram-bound.cpp  LABEL behavior)
    llama_build_and_test(test-spec-verify-rows.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-zeroalloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-kv-cells.cpp LABEL behavior)
    target_include_directories(test-kv-cells PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build(test-par-load.cpp)
    target_include_directories(test-par-load PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-chat-vm-pool.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    llama_build_and_test(test-sse-oaicompat-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-sse-oaicompat-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-sse-oaicompat-chat PRIVATE server-context)
    llama_build(test-chat-parser-stream.cpp)
    target_include_directories(test-chat-parser-stream PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat-parser-stream PRIVATE server-context)
    llama_build(test-delta-turns.cpp)
    target_include_directories(test-delta-turns PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-delta-turns PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-server-allocs.cpp  LABEL behavior)
    target_include_directories(test-server-allocs PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-allocs PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

# the layer-yield cases with a sparse indexer: the test models select every entry (top_k 131072)
foreach(arch deepseek41 hy_v4_flash)
    llama_test(
        test-llama-context
        NAME test-llama-context-yield-topk-${arch}
        LABEL "main behavior backend"
        ARGS -m "${MODEL_DIR}/${arch}-moe.gguf" --override-kv ${arch}.attention.indexer.top_k=int:8
             --test "^(yield|yield-u|yield-bs)$"
    )
    set_tests_properties(test-llama-context-yield-topk-${arch} PROPERTIES FIXTURES_REQUIRED generate-models)
endforeach()

# candidate-only indexer scores below and above the depth where the candidates leave blocks out
llama_test(
    test-llama-context
    NAME test-llama-context-idx-cand-only-deepseek41
    LABEL "main behavior backend"
    ARGS -m "${MODEL_DIR}/deepseek41-moe.gguf"
         --override-kv deepseek41.attention.indexer.top_k=int:64,deepseek41.attention.indexer.candidate_top_k_blocks=int:64
         --test "^idx_cand_only$"
)
set_tests_properties(test-llama-context-idx-cand-only-deepseek41 PROPERTIES FIXTURES_REQUIRED generate-models)

# candidate-only indexer scores per ubatch width: decode and verify steps only when the full scan shares key tiles
llama_test(
    test-llama-context
    NAME test-llama-context-idx-cand-shapes-deepseek41
    LABEL "main behavior backend"
    ARGS -m "${MODEL_DIR}/deepseek41-moe.gguf"
         --override-kv deepseek41.attention.indexer.top_k=int:64,deepseek41.attention.indexer.candidate_top_k_blocks=int:64
         --test "^idx_cand_shapes$"
)
set_tests_properties(test-llama-context-idx-cand-shapes-deepseek41 PROPERTIES FIXTURES_REQUIRED generate-models)

llama_build(test-memory-can-shift.cpp)
# every cache shifts positions (attention-only, recurrent, hybrid) except one that cannot apply a K-shift (M-RoPE)
foreach(can_shift_model mamba-dense qwen35-dense nemotron_h-dense llama-dense)
    llama_test(
        test-memory-can-shift
        NAME test-memory-can-shift-${can_shift_model}
        LABEL main
        ARGS -m "${MODEL_DIR}/${can_shift_model}.gguf"
    )
    set_tests_properties(test-memory-can-shift-${can_shift_model} PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endforeach()

# llama_memory_n_cells_free: the KV cache's own free-cell count (hybrid: the composite; mamba: -1)
foreach(cells_model mamba-dense qwen35-dense)
    llama_test(
        test-memory-cells-free
        NAME test-memory-cells-free-${cells_model}
        LABEL main
        ARGS "${MODEL_DIR}/${cells_model}.gguf"
    )
endforeach()

foreach(resize_model qwen35-dense)
    llama_test(
        test-kv-resize-tensor
        NAME test-kv-resize-tensor-${resize_model}
        LABEL main
        ARGS "${MODEL_DIR}/${resize_model}.gguf"
    )
    set_tests_properties(test-kv-resize-tensor-${resize_model} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# a device buffer freed under captured graphs drops them, on every context of the device: each graph captures again
# instead of updating an executable that may keep the freed address (the KV pool of a resize). Needs a CUDA or HIP device
llama_build(test-cuda-graph-free.cpp)
llama_test(
    test-cuda-graph-free
    LABEL behavior
)
set_tests_properties(test-cuda-graph-free PROPERTIES SKIP_RETURN_CODE 77)

# the sequence ceiling of a live context: raised, lowered, refused without a throw (recurrent and hybrid)
foreach(seq_max_model mamba-dense qwen35-dense)
    llama_test(
        test-seq-max-resize
        NAME test-seq-max-resize-${seq_max_model}
        LABEL main
        ARGS "${MODEL_DIR}/${seq_max_model}.gguf"
    )
    set_tests_properties(test-seq-max-resize-${seq_max_model} PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endforeach()

# a pool resize packs live cells, so the k-pool layout the pooled indexer is built from must be regrouped
llama_test(
    test-kpool-resize
    NAME test-kpool-resize-qwen4exp
    LABEL main
    ARGS "${MODEL_DIR}/qwen4exp-moe.gguf"
)
set_tests_properties(test-kpool-resize-qwen4exp PROPERTIES
    FIXTURES_REQUIRED generate-models
)

# the k-pool graph tensors are sized by the ubatch layout, not by the pools it holds, so a deeper
# conversation keeps one graph shape and its tensor bytes stay flat
llama_build(test-kpool-shape.cpp)
llama_test(
    test-kpool-shape
    NAME test-kpool-shape-qwen4exp
    LABEL main
    ARGS "${MODEL_DIR}/qwen4exp-moe.gguf"
)
set_tests_properties(test-kpool-shape-qwen4exp PROPERTIES
    FIXTURES_REQUIRED generate-models
)

# the thread-local PLE scratch and k-pool spare/cell scratch are capped in bytes, not kept as high-water marks
llama_build(test-kpool-caps.cpp)
llama_test(
    test-kpool-caps
    NAME test-kpool-caps-qwen4exp
    LABEL main
    ARGS "${MODEL_DIR}/qwen4exp-moe.gguf"
)
set_tests_properties(test-kpool-caps-qwen4exp PROPERTIES
    FIXTURES_REQUIRED generate-models
)

# the PLE row prefetch keeps a byte cap of queued jobs and spares, not a high-water mark of the largest job
llama_build_and_test(test-ple-prefetch-cap.cpp LABEL main)

# warm decode steps reuse their graph with every node in place, so a captured device graph replays
llama_build(test-graph-replay.cpp)
llama_test(
    test-graph-replay
    NAME test-graph-replay-qwen4exp
    LABEL main
    ARGS "${MODEL_DIR}/qwen4exp-moe.gguf"
)
set_tests_properties(test-graph-replay-qwen4exp PROPERTIES
    FIXTURES_REQUIRED generate-models
)
# the same with decode padded to a series of sizes: reserved for the pools it can reach, replays inside a size
llama_test(
    test-graph-replay
    NAME test-graph-replay-geom-qwen4exp
    LABEL main
    ARGS "${MODEL_DIR}/qwen4exp-moe.gguf"
)
set_tests_properties(test-graph-replay-geom-qwen4exp PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "LLAMA_DECODE_PAD=2048;LLAMA_DECODE_PAD_GEOM=12"
)

# kept graphs, the ubatch data pool, the scheduler's tensor table and the device copies of sequence states stay flat
# across conversations on distinct sequence ids and widths, and the logits match a run without kept graphs
llama_build(test-graph-memory.cpp)
llama_test(
    test-graph-memory
    NAME test-graph-memory-llama-dense
    LABEL main
    ARGS "${MODEL_DIR}/llama-dense.gguf"
)
set_tests_properties(test-graph-memory-llama-dense PROPERTIES
    FIXTURES_REQUIRED generate-models
)

# the KV cell count of a live context: grown, shrunk with live cells packed, refused without a throw
foreach(n_ctx_model llama-dense qwen35-dense glm5next-moe)
    llama_test(
        test-n-ctx-resize
        NAME test-n-ctx-resize-${n_ctx_model}
        LABEL main
        ARGS "${MODEL_DIR}/${n_ctx_model}.gguf"
    )
    set_tests_properties(test-n-ctx-resize-${n_ctx_model} PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endforeach()

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL quantize  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
llama_build_and_test(test-state-buf.cpp)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

set(LLAMA_TEST_NAME test-backend-ops)
llama_build(test-backend-ops/main.cpp
            test-backend-ops/common.cpp
            test-backend-ops/gemm.cpp
            test-backend-ops/conv.cpp
            test-backend-ops/attention.cpp
            test-backend-ops/recurrent.cpp
            test-backend-ops/fusion.cpp
            test-backend-ops/other.cpp
            test-backend-ops/example.cpp
            LINK ggml Threads::Threads)
# every test case must be registered from the file of its group
llama_test(test-backend-ops NAME test-backend-ops-groups ARGS --check-groups)
# batched-verify MUL_MATs over rows rewritten in place between two reads, on the skinny split
llama_test(test-backend-ops NAME test-backend-ops-skinny-rewrite LABEL "main backend" ARGS -o MUL_MAT_REWRITE)
set_tests_properties(test-backend-ops-skinny-rewrite PROPERTIES ENVIRONMENT "GGML_HIP_SKINNY_SPLIT=8")
unset(LLAMA_TEST_NAME)
llama_build(test-dec-perf.cpp LINK ggml)
llama_build(test-backend-allreduce.cpp LINK ggml)

# MoE cache internal ops and compute buffer borrowing
llama_build_and_test(test-moe-cache-ops.cpp)
# MoE cache eviction policy on a synthetic routing trace
llama_build_and_test(test-moe-cache-policy.cpp)

llama_build_and_test(test-meta-async-segments.cpp LINK ggml)
llama_build_and_test(test-meta-graph-cache.cpp LINK ggml)
target_include_directories(test-meta-graph-cache PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-meta-tp-shard.cpp LINK ggml)
llama_build_and_test(test-dsv4-cand-only.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)
llama_build_and_test(test-sched-resident.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

if (NOT WIN32)
    if (BUILD_SHARED_LIBS)
        set(ENGRAM_SRC ${PROJECT_SOURCE_DIR}/src/llama-engram-cache.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp)
    endif()
    llama_build_and_test(test-llama-engram-cache.cpp ${ENGRAM_SRC} LABEL behavior LINK llama-common ggml)
    llama_build(bench-engram-cache.cpp ${ENGRAM_SRC} LINK llama-common ggml)
    foreach(t test-llama-engram-cache bench-engram-cache)
        target_include_directories(${t} PRIVATE ${PROJECT_SOURCE_DIR}/src)
        if (BUILD_SHARED_LIBS)
            target_compile_definitions(${t} PRIVATE LLAMA_BUILD)
        endif()
    endforeach()
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

llama_build_and_test(test-mtmd-model.cpp  LABEL "behavior backend"  LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Need non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)

    # Needs the host-only ggml-cuda/qsa-pad-skip.h
    llama_build_and_test(test-qsa-pad-skip.cpp  LABEL "behavior backend"  LINK ggml)
    llama_build_and_test(test-qsa-top-k-lead.cpp LABEL "behavior backend" LINK ggml)
    llama_build_and_test(test-backend-tensor.cpp LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()
