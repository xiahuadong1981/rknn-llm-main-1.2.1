cmake_minimum_required(VERSION 3.15.1)

project(demo)

# -------- 编译与链接选项 --------
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wl,--allow-shlib-undefined")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -Wl,--allow-shlib-undefined")

if (${CMAKE_VERSION} VERSION_GREATER "3.15.0" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_link_options("-Wl,-Bsymbolic")
endif ()

# 体系结构判定
if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    set(TARGET_LIB_ARCH ${CMAKE_ANDROID_ARCH_ABI})
else ()
    if (CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(TARGET_LIB_ARCH aarch64)
    else ()
        set(TARGET_LIB_ARCH armhf)
    endif ()
    if (CMAKE_C_COMPILER MATCHES "uclibc")
        set(TARGET_LIB_ARCH ${TARGET_LIB_ARCH}_uclibc)
    endif ()
endif ()

# -------- OpenCV --------
if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    set(OpenCV_DIR ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-linux-aarch64/share/OpenCV)
elseif (CMAKE_SYSTEM_NAME MATCHES "Android")
    set(OpenCV_DIR ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-3.4.20-android/sdk/native/jni/abi-${CMAKE_ANDROID_ARCH_ABI})
endif ()
find_package(OpenCV REQUIRED)

# -------- rknn runtime --------
set(RKNN_PATH ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/librknnrt)
set(LIBRKNNRT ${RKNN_PATH}/${CMAKE_SYSTEM_NAME}/librknn_api/${TARGET_LIB_ARCH}/librknnrt.so)
set(LIBRKNNRT_INCLUDES ${RKNN_PATH}/${CMAKE_SYSTEM_NAME}/librknn_api/include)

# -------- rkllm runtime --------
set(RKLLM_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../../../rkllm-runtime)
set(LIBRKLLMRT ${RKLLM_PATH}/${CMAKE_SYSTEM_NAME}/librkllm_api/${TARGET_LIB_ARCH}/librkllmrt.so)
set(LIBRKLLMRT_INCLUDES ${RKLLM_PATH}/${CMAKE_SYSTEM_NAME}/librkllm_api/include)

# -------- 头文件搜索路径（注意：传目录而非单个文件）--------
include_directories(
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${LIBRKNNRT_INCLUDES}
        ${LIBRKLLMRT_INCLUDES}
)

# ================= 目标：imgenc =================
add_executable(imgenc
        src/image_enc.cc
        src/img_encoder.cpp
)
target_link_libraries(imgenc PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT})

# ================= 目标：llm =================
add_executable(llm src/llm.cpp)
target_link_libraries(llm PRIVATE ${LIBRKLLMRT})

# ================= 目标：demo =================
add_executable(${PROJECT_NAME}
        src/image_enc.cc
        src/main.cpp
)
if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    find_package(OpenMP REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} log OpenMP::OpenMP_CXX)
else ()
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT})
endif ()
# 避免与 RKLLM 的符号冲突
set_target_properties(${PROJECT_NAME} PROPERTIES
        LINK_FLAGS "-Wl,--no-undefined,--version-script,${CMAKE_SOURCE_DIR}/c_export.map"
        BUILD_RPATH "\$ORIGIN/lib"
        INSTALL_RPATH "\$ORIGIN/lib"
)

# ================= 目标：rk_llm_server（HTTP JSON 服务）=================
# 源码：rk_llm_server.cpp + image_enc.cc + img_encoder.cpp
add_executable(rk_llm_server
        src/rk_llm_server.cpp
        src/image_enc.cc
)

if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    find_package(OpenMP REQUIRED)
    target_link_libraries(rk_llm_server PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} log OpenMP::OpenMP_CXX pthread)
else ()
    target_link_libraries(rk_llm_server PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} pthread)
endif ()
set_target_properties(rk_llm_server PROPERTIES
        LINK_FLAGS "-Wl,--no-undefined,--version-script,${CMAKE_SOURCE_DIR}/c_export.map"
        BUILD_RPATH "\$ORIGIN/lib"
        INSTALL_RPATH "\$ORIGIN/lib"
)

# ================= 安装规则 =================
# 可执行文件安装到 ${CMAKE_INSTALL_PREFIX}/
# 动态库复制到 ${CMAKE_INSTALL_PREFIX}/lib/
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install/demo_${CMAKE_SYSTEM_NAME}_${TARGET_LIB_ARCH})

install(TARGETS imgenc llm ${PROJECT_NAME} rk_llm_server DESTINATION ./)
install(PROGRAMS ${LIBRKNNRT} ${LIBRKLLMRT} DESTINATION lib)

# 示例资源（如需）
install(PROGRAMS ../data/demo.jpg DESTINATION ./)
# ================= 目标：rkvlm (Python ctypes/PyBind可调用的 .so) =================
add_library(rkvlm SHARED
        src/rkvlm_api.cpp
        src/image_enc.cc          # 复用你的图像编码实现
        src/img_encoder.cpp       # 如 imgenc 目标里需要它，就一起编进库
)

# 头文件路径（你前面 include_directories 已经全局添加过，这里只是显式说明）
target_include_directories(rkvlm PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${LIBRKNNRT_INCLUDES}
        ${LIBRKLLMRT_INCLUDES}
        ${OpenCV_INCLUDE_DIRS}
)

# 链接库（与 demo / server 一致）
if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    find_package(OpenMP REQUIRED)
    target_link_libraries(rkvlm PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} log OpenMP::OpenMP_CXX pthread)
else ()
    target_link_libraries(rkvlm PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} pthread)
endif ()

# 打开 -fPIC（很多工具链默认针对 SHARED 已打开，这里显式保证）
set_property(TARGET rkvlm PROPERTY POSITION_INDEPENDENT_CODE ON)

# 避免与 RKLLM 符号冲突，沿用你对可执行文件的设置
# 并仅导出 rkvlm_* C API 符号（见下方 rkvlm_export.map 示例）
set_target_properties(rkvlm PROPERTIES
        OUTPUT_NAME "rkvlm"
        LINK_FLAGS "-Wl,--no-undefined,--version-script,${CMAKE_SOURCE_DIR}/rkvlm_export.map"
        BUILD_RPATH "\$ORIGIN/lib"
        INSTALL_RPATH "\$ORIGIN/lib"
        SOVERSION 1
)


# 安装共享库到 install 路径
install(TARGETS rkvlm DESTINATION ./)

# 方便 Python 侧调用时同步安装头文件（可选）
install(FILES src/rkvlm_api.h DESTINATION include)
