include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-req-metrics.cpp
    server-req-metrics.h
    server-latency.cpp
    server-latency.h
    server-alloc.cpp
    server-common.cpp
    server-media.cpp
    server-media.h
    server-embd.cpp
    server-embd.h
    server-delta.cpp
    server-delta.h
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-storage.cpp
    server-storage.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
    server-rt-sched.cpp
    server-rt-sched.h
    server-backfill.cpp
    server-sched-eta.cpp
    server-sched-eta.h
    server-backfill.h
    server-rt-trace.cpp
    server-rt-trace.h
    server-loop-guard.h
    server-sched-observe.cpp
    server-sched-observe.h
    server-ingest.cpp
    server-ingest.h
    server-ingest-chat.cpp
    server-ingest-chat.h
    cache-pack.cpp
    cache-pack.h
    cache-vfs.cpp
    cache-vfs.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Haiku")
    target_link_libraries(${TARGET} PUBLIC network)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash cpp-httplib)

# [wire] byte-shuffle + zstd on the cache tier's fetches between boxes (--cache-tier-wire-zstd); optional
find_path(LLAMA_ZSTD_INCLUDE zstd.h)
find_library(LLAMA_ZSTD_LIB zstd)
if (LLAMA_ZSTD_INCLUDE AND LLAMA_ZSTD_LIB)
    target_include_directories(${TARGET} PRIVATE ${LLAMA_ZSTD_INCLUDE})
    target_compile_definitions(${TARGET} PRIVATE LLAMA_CACHE_ZSTD)
    target_link_libraries(${TARGET} PRIVATE ${LLAMA_ZSTD_LIB})
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# [ingest] body-to-tokens bench and identity check: old path against the ingest path, vocab only

set(TARGET llama-ingest-bench)

add_executable(${TARGET} ingest-bench.cpp)
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PRIVATE server-context ${CMAKE_DL_LIBS})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# [serve] this box's disk cache tier served read-only by a process with no model loaded, so a peer can read it
# while the model server restarts

set(TARGET llama-cache-serve)

add_executable(${TARGET} cache-serve-main.cpp cache-serve-uring.cpp cache-vfs.cpp)
target_compile_definitions(${TARGET} PRIVATE LLAMA_CACHE_SERVE_STANDALONE)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_link_libraries(${TARGET} PRIVATE cpp-httplib ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
if (LLAMA_ZSTD_INCLUDE AND LLAMA_ZSTD_LIB)
    target_include_directories(${TARGET} PRIVATE ${LLAMA_ZSTD_INCLUDE})
    target_compile_definitions(${TARGET} PRIVATE LLAMA_CACHE_ZSTD)
    target_link_libraries(${TARGET} PRIVATE ${LLAMA_ZSTD_LIB})
endif()
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
