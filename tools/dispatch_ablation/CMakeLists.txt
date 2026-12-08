# Copyright (c) 2026 DeepGEMM-Ascend contributors.
# Dispatch URMA + MTE 最小消融实验独立构建（仅编译 1 个 AIV ELF + 1 个 Host Runner）。
cmake_minimum_required(VERSION 3.18)
project(DispatchAblation LANGUAGES CXX)
include(GNUInstallDirs)

option(BUILD_CPU_TESTS "构建纯 CPU 路由/切分单元测试" ON)

if(BUILD_CPU_TESTS)
    add_executable(test_dispatch_ablation_plan_cpu
        host/plan.cpp
        tests/test_dispatch_ablation_plan_cpu.cpp)
    target_compile_features(test_dispatch_ablation_plan_cpu PRIVATE cxx_std_17)
    target_include_directories(test_dispatch_ablation_plan_cpu PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/host")
endif()

set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN 安装根目录")
set(TILEXR_SOURCE "" CACHE PATH "TileXR 源码根目录（提供头文件、CMake 宏和 socket exchange）")
set(TILEXR_INSTALL "" CACHE PATH "TileXR 安装根目录（提供 libtile-comm / libtilexr-diagnostics）")

if(TILEXR_SOURCE AND ASCEND_HOME_PATH)
    find_program(BISHENG_EXECUTABLE bisheng HINTS
        "${ASCEND_HOME_PATH}/bin" "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" REQUIRED)
    include("${TILEXR_SOURCE}/src/cmake/TileXRAicoreKernel.cmake")
    set(platform "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(cann_includes
        "${ASCEND_HOME_PATH}/compiler/tikcpp"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
        "${platform}/ascendc/include" "${platform}/asc/include"
        "${platform}/include" "${platform}/pkg_inc" "${platform}/pkg_inc/runtime")
    set(kernel_cann_includes "")
    foreach(directory IN LISTS cann_includes)
        list(APPEND kernel_cann_includes "-I${directory}")
    endforeach()

    file(GLOB_RECURSE comm_headers CONFIGURE_DEPENDS "${TILEXR_SOURCE}/include/tilexr/comm/*.h")
    set(kernel "${CMAKE_CURRENT_BINARY_DIR}/dispatch_ablation_kernel.o")
    tilexr_add_aicore_kernel(dispatch_ablation_device
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/device/ablation_kernel.cpp"
        BINARY "${kernel}"
        OPTIONS -xcce -O2 --cce-auto-sync --cce-aicore-arch=dav-c310-vec
            -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000
            -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false
        INCLUDES "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${TILEXR_SOURCE}/include" ${kernel_cann_includes}
        DEPENDS abi.h ${comm_headers})

    if(TILEXR_INSTALL)
        find_package(Threads REQUIRED)
        find_library(TILE_COMM tile-comm HINTS "${TILEXR_INSTALL}/lib" "${TILEXR_INSTALL}/lib64" REQUIRED)
        find_library(TILE_DIAGNOSTICS tilexr-diagnostics HINTS "${TILEXR_INSTALL}/lib" "${TILEXR_INSTALL}/lib64" REQUIRED)
        find_library(ACL ascendcl HINTS "${ASCEND_HOME_PATH}/lib64" "${platform}/lib64" REQUIRED)
        find_library(RUNTIME runtime HINTS "${ASCEND_HOME_PATH}/lib64" "${platform}/lib64" REQUIRED)

        add_executable(dispatch_ablation_bench
            host/plan.cpp
            host/runtime.cpp
            host/round.cpp
            host/main.cpp
            "${TILEXR_SOURCE}/src/comm/tools/socket/tilexr_sock_exchange.cpp")
        target_compile_features(dispatch_ablation_bench PRIVATE cxx_std_17)
        target_compile_options(dispatch_ablation_bench PRIVATE -Wno-deprecated-declarations)
        target_include_directories(dispatch_ablation_bench PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/host"
            "${TILEXR_SOURCE}/include"
            "${TILEXR_SOURCE}/src/comm"
            "${TILEXR_SOURCE}/3rdparty"
            ${cann_includes})
        target_link_libraries(dispatch_ablation_bench PRIVATE
            "${TILE_COMM}" "${TILE_DIAGNOSTICS}" "${ACL}" "${RUNTIME}" Threads::Threads)
        add_dependencies(dispatch_ablation_bench dispatch_ablation_device)
    endif()
endif()
