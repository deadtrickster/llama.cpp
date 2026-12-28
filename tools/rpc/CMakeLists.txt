set(TARGET ggml-rpc-server)
add_executable(${TARGET} rpc-server.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS AND UNIX AND NOT GGML_BACKEND_DL)
    add_executable(test-rpc-multi-server ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.cpp)
    target_link_libraries(test-rpc-multi-server PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-multi-server PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(
        NAME test-rpc-multi-server
        COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test-rpc-multi-server.sh
            $<TARGET_FILE:ggml-rpc-server>
            $<TARGET_FILE:test-rpc-multi-server>)
    set_property(TEST test-rpc-multi-server PROPERTY LABELS main)
    add_executable(test-rpc-allreduce ${PROJECT_SOURCE_DIR}/tests/test-rpc-allreduce.cpp)
    target_link_libraries(test-rpc-allreduce PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-allreduce PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(
        NAME test-rpc-allreduce
        COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test-rpc-allreduce.sh
            $<TARGET_FILE:ggml-rpc-server>
            $<TARGET_FILE:test-rpc-allreduce>)
    set_property(TEST test-rpc-allreduce PROPERTY LABELS main)
    add_executable(test-rpc-unreachable ${PROJECT_SOURCE_DIR}/tests/test-rpc-unreachable.cpp)
    target_link_libraries(test-rpc-unreachable PRIVATE ggml ggml-rpc)
    target_include_directories(test-rpc-unreachable PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    add_test(NAME test-rpc-unreachable COMMAND test-rpc-unreachable)
    set_property(TEST test-rpc-unreachable PROPERTY LABELS main)
    # the context cases with the layers split over two RPC servers (tests/ is configured before tools/)
    if (TARGET test-llama-context)
        add_test(
            NAME test-llama-context-rpc
            COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test-llama-context-rpc.sh
                $<TARGET_FILE:ggml-rpc-server>
                $<TARGET_FILE:test-llama-context>
                ${CMAKE_BINARY_DIR}/tests/test-models/)
        set_tests_properties(test-llama-context-rpc PROPERTIES
            LABELS main
            FIXTURES_REQUIRED generate-models)
    endif()
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
