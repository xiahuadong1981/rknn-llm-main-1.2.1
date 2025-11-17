# Qwen2-VL 演示

1. 本示例展示了如何部署 Qwen2-VL-2B/7B 模型。Vision + Projector 部分使用 `rknn-toolkit2` 导出为 RKNN 模型，而 LLM 部分使用 `rkllm-toolkit` 导出为 RKLLM 模型。
2. 本示例所用的开源模型可在以下地址获取：[Qwen2-VL-2B](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)、[Qwen2-VL-7B](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

------

## 1. 环境要求

```
rkllm-toolkit==1.2.x
rknn-toolkit2>=2.3.2
python==3.8
```

rknn-toolkit2 安装方式：

```
pip install rknn-toolkit2 -i https://mirrors.aliyun.com/pypi/simple
```

------

## 2. HuggingFace 示例

```bash
# 修改 infer.py 中的模型路径
cd examples/Qwen2-VL_Demo
python infer.py
# 预期输出结果：
["图片描绘了一位身穿白色宇航服的宇航员，斜靠在一张绿色椅子上，双脚抬起。他右手拿着一瓶绿色的啤酒。宇航员位于月球表面，背景中可以看到地球。整个场景在星空和月面背景下，营造出一种超现实且富有趣味的氛围。"]
```

------

## 3. 模型转换

### （1）转换为 ONNX 模型

1. 使用 `export/export_vision.py` 脚本将 Qwen2-VL 模型的 Vision + Projector 部分导出为 ONNX 模型。
2. 由于 RKNN 目前仅支持 `float32`，如果加载权重时出现数据类型限制问题，需要将 `config.json` 中的 `"use_flash_attn"` 参数设置为 `false`。

```bash
# 第一次生成 cu_seqlens 和 rotary_pos_emb，需要将 step 设置为 1
python export/export_vision.py --step 1 --path /path/to/Qwen2-VL-model --batch 1 --height 392 --width 392
# 第二次导出 onnx 模型，step 设置为非 1 的任意数字
python export/export_vision.py --step 0 --path /path/to/Qwen2-VL-model --savepath /path/to/save/qwen2-vl-vision.onnx --batch 1 --height 392 --width 392
```

注意：若修改 batch、height 或 width，则必须重新生成 cu_seqlens 和 rotary_pos_emb。

------

### （2）转换为 RKNN 模型

1. 导出 ONNX 模型后，可使用 `export/export_vision_rknn.py` 脚本配合 `rknn-toolkit2` 工具，将 ONNX 模型转换为 RKNN 模型。

```bash
python export/export_vision_rknn.py --path /path/to/save/qwen2-vl-vision.onnx --target-platform rk3588
```

------

### （3）转换为 RKLLM 模型

1. 从 MMBench_DEV_EN 数据集中收集了 20 个图文示例，保存在 `data/datasets.json` 和 `data/datasets` 中。
    要使用这些数据，需先为量化 RKLLM 模型创建 `input_embeds`，运行以下命令生成 `data/inputs.json`：

```bash
python data/make_input_embeds_for_quantize.py --path /path/to/Qwen2-VL-model
```

1. 使用以下命令导出 RKLLM 模型：

```bash
python export/export_rkllm.py --path /path/to/Qwen2-VL-model --target-platform rk3588 --num_npu_core 3 --quantized_dtype w8a8 --device cpu --savepath /path/to/save/qwen2-vl-llm_rk3588.rkllm
```

------

## 4. C++ 示例

`deploy` 目录下提供了用于板端推理的示例代码。
 该示例展示了“图像输入 → 图像特征”的处理流程：输入图像经过处理后输出对应的图像特征，再由 RKLLM 模型用于多模态内容推理。

------

### 1. 编译与构建

用户可直接运行 `deploy/build-linux.sh` 或 `deploy/build-android.sh` 脚本（需替换为实际的交叉编译器路径），脚本执行后将在 `deploy` 目录下生成 `install/demo_Linux_aarch64` 文件夹，内含 `imgenc`、`llm`、`demo` 可执行文件及 `lib` 文件夹。

`src/main.cpp` 与 `src/img_encoder.cpp` 文件中的 `'IMAGE_HEIGHT'`、`'IMAGE_WIDTH'`、`'EMBED_SIZE'` 参数需根据模型设置。
 对于 Qwen2-VL-2B，`EMBED_SIZE=1536`；对于 Qwen2-VL-7B，`EMBED_SIZE=3584`。

```bash
# 查找编译器的位置：
sudo find / -name "aarch64-none-linux-gnu-gcc" 2>/dev/null
cd /home/radxa/Desktop/Shaun_Howard/rknn-llm-main-1.2.1/examples/Qwen2-VL_Demo/deploy
# 编译 Linux 平台
chmod +x build-linux.sh
./build-linux.sh
# 编译 Android 平台
./build-android.sh
# 推送可执行文件到设备
adb push ./install/demo_Linux_aarch64 /data
# 推送模型文件到设备
adb push qwen2-vl-vision_rk3588.rknn /data/models
adb push qwen2-vl-llm_rk3588.rkllm /data/models
```

------

### 2. 运行示例

在板端进入 `/data/demo_Linux_aarch64` 目录后，执行以下命令运行示例：

```bash
sudo find / -name "demo.jpg" 2>/dev/null
adb shell
cd /data/demo_Linux_aarch64
# 设置库路径
export LD_LIBRARY_PATH=./lib
# 创建模型目录软链接
ln -s /data/models .
# 运行图像编码器
chmod +x imgenc
./imgenc models/qwen2-vl-vision_rk3588.rknn demo.jpg 3
./imgenc /data/models/qwen2_vl_2b_vision_rk3588.rknn demo.jpg 3
# 运行纯文本示例
./llm models/qwen2-vl-llm_rk3588.rkllm 128 512
# 运行多模态示例
chmod +x demo
./demo demo.jpg models/qwen2-vl-vision_rk3588.rknn models/qwen2-vl-llm_rk3588.rkllm 128 512 3
./demo demo.jpg /data/models/qwen2_vl_2b_vision_rk3588.rknn /data/models/qwen2-vl-llm_rk3588.rkllm 128 512 3
./demo /home/models/Qwen2-VL-2B-RKLLM/demo_Linux_aarch64/demo.jpg /home/models/Qwen2-VL-2B-RKLLM/qwen2_vl_2b_vision_rk3588.rknn /home/models/Qwen2-VL-2B-RKLLM/qwen2-vl-llm_rk3588.rkllm 128 512 3
```

注意：`max_context_len` 必须大于 “text-token-num + image-token-num + max_new_tokens”。

用户可在终端查看运行日志，并在当前目录下获得 `img_vec.bin` 文件，其中包含输入图像对应的图像特征。

------

### 多模态示例

```
user: <image>这张图片里是什么？
robot: 图片展示了一位宇航员在月球上喝啤酒。背景中有地球与星空，营造出超现实与未来感的场景。
```

------

### 纯文本示例

```
user: 把这句话翻译成英文: RK3588是新一代高端处理器，具有高算力、低功耗、超强多媒体、丰富数据接口等特点
robot: The RK3588 is a new generation of high-end processors with high computational power, low power consumption, strong multimedia capabilities, and rich data interfaces.
```

## 5. 写服务器

### 下载依赖项

```bash
sudo apt-get update
# JSON 的头文件包
sudo apt-get install -y nlohmann-json3-dev
# httplib 的头文件包（包名是 libhttplib-dev）
sudo apt-get install -y libhttplib-dev
```

### 服务器代码：

rk_llm_server.cpp

```cpp
// Copyright ...
// Apache-2.0 ...

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <mutex>
#include <iostream>
#include <fstream>
#include <chrono>
#include <opencv2/opencv.hpp>

#include "image_enc.h"
#include "rkllm.h"

// ===== 第三方单头文件 =====
// 放到同一目录或合适的包含路径
#include "httplib.h"       // https://github.com/yhirose/cpp-httplib (server only)
#include <nlohmann/json.hpp>
using json = nlohmann::json;

using json = nlohmann::json;

#define IMAGE_HEIGHT 392
#define IMAGE_WIDTH 392
#define IMAGE_TOKEN_NUM 196
#define EMBED_SIZE 1536

using namespace std;

static LLMHandle g_llm = nullptr;
static rknn_app_context_t g_imgenc_ctx;
static bool g_imgenc_inited = false;

// 由于底层推理通常不是线程安全，这里串行化访问
static std::mutex g_infer_mtx;

static void safe_exit(int code);

// ------ 回调：把流式输出写入字符串 ------
int cb_collect(RKLLMResult *result, void *userdata, LLMCallState state)
{
    std::string *acc = reinterpret_cast<std::string *>(userdata);
    if (!acc) return 0;

    if (state == RKLLM_RUN_NORMAL && result && result->text) {
        (*acc) += result->text;  // 追加token
    }
    // FINISH/ERROR 不额外处理，由调用方判断
    return 0;
}

// ------ 工具：等比补边到正方形 ------
static cv::Mat expand2square(const cv::Mat& img, const cv::Scalar& bg) {
    int w = img.cols, h = img.rows;
    if (w == h) return img.clone();
    int sz = std::max(w, h);
    cv::Mat out(sz, sz, img.type(), bg);
    int x = (sz - w) / 2, y = (sz - h) / 2;
    img.copyTo(out(cv::Rect(x, y, w, h)));
    return out;
}

// ------ 从图片路径生成图像特征 ------
static bool encode_image_to_vec(const std::string& image_path,
                                std::vector<float>& img_vec,
                                size_t& n_image_tokens_out)
{
    if (!g_imgenc_inited) return false;

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) return false;

    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    cv::Scalar background_color(127.5, 127.5, 127.5);
    cv::Mat square_img = expand2square(img, background_color);

    cv::Mat resized_img;
    cv::resize(square_img, resized_img, cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT),
               0, 0, cv::INTER_LINEAR);

    size_t n_image_tokens = IMAGE_TOKEN_NUM;
    size_t image_embed_len = EMBED_SIZE;
    int embed_total = (int)(n_image_tokens * image_embed_len);

    img_vec.resize(embed_total);
    int ret = run_imgenc(&g_imgenc_ctx, resized_img.data, img_vec.data());
    if (ret != 0) {
        return false;
    }
    n_image_tokens_out = n_image_tokens;
    return true;
}

// ------ 单次推理（文本或多模态），返回answer ------
static bool run_once(const std::string* image_path,
                     const std::string* question,
                     std::string& answer_out,
                     std::string& error_out)
{
    if (!g_llm) { error_out = "LLM not initialized"; return false; }

    RKLLMInput in;
    memset(&in, 0, sizeof(in));

    RKLLMInferParam infer_param;
    memset(&infer_param, 0, sizeof(infer_param));
    infer_param.mode = RKLLM_INFER_GENERATE;
    infer_param.keep_history = 0;  // 每次独立对话

    // 每次请求设置 chat template
    rkllm_set_chat_template(g_llm,
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        "<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n");

    std::string prompt;
    std::vector<float> img_vec;
    size_t n_img_tokens = 0;

    bool has_img = (image_path && !image_path->empty());
    bool has_q   = (question  && !question->empty());

    if (has_img) {
        // 默认描述提示语
        std::string default_cn = "请用中文详细描述图片的内容与重要细节。";
        std::string default_en = "Please describe the image in detail.";
        std::string ask = has_q ? *question : (default_cn + " " + default_en);

        // 编码图像
        if (!encode_image_to_vec(*image_path, img_vec, n_img_tokens)) {
            error_out = "Failed to read/encode image: " + *image_path;
            return false;
        }

        prompt = std::string("<image>") + ask;
        in.input_type = RKLLM_INPUT_MULTIMODAL;
        in.role = "user";
        in.multimodal_input.prompt = (char*)prompt.c_str();
        in.multimodal_input.image_embed = img_vec.data();
        in.multimodal_input.n_image_tokens = n_img_tokens;
        in.multimodal_input.n_image = 1;
        in.multimodal_input.image_height = IMAGE_HEIGHT;
        in.multimodal_input.image_width  = IMAGE_WIDTH;
    } else {
        // 仅文本
        std::string ask = has_q ? *question : "请用一句话介绍你自己。";
        prompt = ask;
        in.input_type = RKLLM_INPUT_PROMPT;
        in.role = "user";
        in.prompt_input = (char*)prompt.c_str();
    }

    std::string acc; // 累计回答
    int ret = rkllm_run(g_llm, &in, &infer_param, (void*)&acc);
    // 注意：我们在 init 时注册的回调会把 token 追加到 acc

    if (ret != 0) {
        error_out = "rkllm_run failed: " + std::to_string(ret);
        return false;
    }

    answer_out = std::move(acc);
    return true;
}

// ------ 进程退出清理 ------
static void safe_exit(int code)
{
    {
        std::lock_guard<std::mutex> lk(g_infer_mtx);
        if (g_imgenc_inited) {
            release_imgenc(&g_imgenc_ctx);
            g_imgenc_inited = false;
        }
        if (g_llm) {
            rkllm_destroy(g_llm);
            g_llm = nullptr;
        }
    }
    exit(code);
}

static void sig_handler(int signo)
{
    std::cerr << "\n收到信号，正在清理并退出...\n";
    safe_exit(0);
}

int main(int argc, char** argv)
{
    // 参数：encoder_model_path llm_model_path max_new_tokens max_context_len rknn_core_num [port]
    if (argc < 6) {
        std::cerr << "Usage:\n  "
                  << argv[0]
                  << " <encoder_model_path> <llm_model_path> <max_new_tokens> <max_context_len> <rknn_core_num> [port]\n";
        return -1;
    }

    const char* encoder_model_path = argv[1];
    const char* llm_model_path     = argv[2];
    int max_new_tokens             = atoi(argv[3]);
    int max_context_len            = atoi(argv[4]);
    int rknn_core_num              = atoi(argv[5]);
    int port                       = (argc >= 7 ? atoi(argv[6]) : 8000);

    // 注册回调（把 token 收集到字符串里）
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_model_path;
    param.top_k = 1;
    param.max_new_tokens = max_new_tokens;
    param.max_context_len = max_context_len;
    param.skip_special_token = true;
    param.img_start = "<|vision_start|>";
    param.img_end = "<|vision_end|>";
    param.img_content = "<|image_pad|>";
    param.extend_param.base_domain_id = 1;

    auto t0 = std::chrono::high_resolution_clock::now();
    int ret = rkllm_init(&g_llm, &param, cb_collect); // 使用我们自定义回调
    if (ret != 0) {
        std::cerr << "rkllm_init failed\n";
        return -1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "LLM Model loaded in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()
              << " ms\n";

    // 初始化图像编码器
    memset(&g_imgenc_ctx, 0, sizeof(g_imgenc_ctx));
    t0 = std::chrono::high_resolution_clock::now();
    ret = init_imgenc(encoder_model_path, &g_imgenc_ctx, rknn_core_num);
    if (ret != 0) {
        std::cerr << "init_imgenc failed! path=" << encoder_model_path << " ret=" << ret << "\n";
        rkllm_destroy(g_llm);
        g_llm = nullptr;
        return -1;
    }
    g_imgenc_inited = true;
    t1 = std::chrono::high_resolution_clock::now();
    std::cout << "ImgEnc loaded in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count()
              << " ms\n";

    // 信号处理
    signal(SIGINT,  sig_handler);
    signal(SIGTERM, sig_handler);

    // ===== HTTP Server =====
    httplib::Server svr;

    // 健康检查
    svr.Get("/health", [](const httplib::Request&, httplib::Response& res){
        json j = { {"status","ok"} };
        res.set_content(j.dump(), "application/json");
    });

    // 推理接口
    // POST /infer
    // body: {"image_path": "...", "question": "..."}
    svr.Post("/infer", [](const httplib::Request& req, httplib::Response& res){
        auto start = std::chrono::high_resolution_clock::now();

        // 解析 JSON
        json in;
        try {
            in = json::parse(req.body.empty() ? "{}" : req.body);
        } catch (...) {
            res.status = 400;
            res.set_content(json({{"error","invalid json"}}).dump(), "application/json");
            return;
        }

        std::string image_path = in.value("image_path", "");
        std::string question   = in.value("question", "");

        // 串行推理
        std::string answer, err;
        {
            std::lock_guard<std::mutex> lk(g_infer_mtx);
            bool ok = run_once(image_path.empty()? nullptr : &image_path,
                               question.empty()? nullptr   : &question,
                               answer, err);
            if (!ok) {
                res.status = 500;
                res.set_content(json({{"error", err}}).dump(), "application/json");
                return;
            }
        }

        auto end = std::chrono::high_resolution_clock::now();
        long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        json out = {
            {"answer", answer},
            {"latency_ms", ms},
            {"mode",
                image_path.empty() ? (question.empty() ? "empty" : "text")
                                   : (question.empty() ? "image_only" : "multimodal")}
        };
        res.set_content(out.dump(), "application/json");
    });

    std::cout << "Server listening on 0.0.0.0:" << port << "  (POST /infer)\n";
    svr.listen("0.0.0.0", port);

    // 退出清理
    safe_exit(0);
    return 0;
}
```

### CMakeLists.txt

```
cmake_minimum_required(VERSION 3.15.1)

project(demo)

# -------- 编译与链接选项 --------
set(CMAKE_C_FLAGS   "${CMAKE_C_FLAGS} -Wl,--allow-shlib-undefined")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -Wl,--allow-shlib-undefined")

if(${CMAKE_VERSION} VERSION_GREATER "3.15.0" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_link_options("-Wl,-Bsymbolic")
endif()

# 体系结构判定
if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    set (TARGET_LIB_ARCH ${CMAKE_ANDROID_ARCH_ABI})
else()
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set (TARGET_LIB_ARCH aarch64)
    else()
        set (TARGET_LIB_ARCH armhf)
    endif()
    if (CMAKE_C_COMPILER MATCHES "uclibc")
        set (TARGET_LIB_ARCH ${TARGET_LIB_ARCH}_uclibc)
    endif()
endif()

# -------- OpenCV --------
if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    set(OpenCV_DIR ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-linux-aarch64/share/OpenCV)
elseif(CMAKE_SYSTEM_NAME MATCHES "Android")
    set(OpenCV_DIR ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv-mobile-3.4.20-android/sdk/native/jni/abi-${CMAKE_ANDROID_ARCH_ABI})
endif()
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
if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    find_package(OpenMP REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} log OpenMP::OpenMP_CXX)
else()
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT})
endif()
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

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    find_package(OpenMP REQUIRED)
    target_link_libraries(rk_llm_server PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} log OpenMP::OpenMP_CXX pthread)
else()
    target_link_libraries(rk_llm_server PRIVATE ${OpenCV_LIBS} ${LIBRKNNRT} ${LIBRKLLMRT} pthread)
endif()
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
```

### 运行和调用服务器

```bash
# 进入服务器路径
cd /home/radxa/Desktop/Shaun_Howard/rknn-llm-main-1.2.1/examples/Qwen2-VL_Demo/deploy/install/demo_Linux_aarch64
# 启动服务器 + rknn模型路径 + rkllm模型路径 + 参数 + 端口
./rk_llm_server /home/models/Qwen2-VL-2B-RKLLM/qwen2_vl_2b_vision_rk3588.rknn /home/models/Qwen2-VL-2B-RKLLM/qwen2-vl-llm_rk3588.rkllm 128 512 3 8000
# 调用服务器
curl -s -X POST http://192.168.16.185:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"question":"你好，介绍一下你自己"}'
  
curl -s -X POST http://127.0.0.1:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"image_path":"/home/radxa/Desktop/Shaun_Howard/rknn-llm-main-1.2.1/examples/Qwen2-VL_Demo/deploy/install/demo_Linux_aarch64/demo.jpg"}'
  
curl -s -X POST http://127.0.0.1:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"image_path":"/home/radxa/Desktop/Shaun_Howard/rknn-llm-main-1.2.1/examples/Qwen2-VL_Demo/deploy/install/demo_Linux_aarch64/demo.jpg","question":"图片的人在做什么？"}'

```

## 6 python调用main.cpp

1. 传入图片路径+问题 → 返回回答
2. 只传入图片 → 返回图片描述
3. 只传入问题 → 返回回答（纯文字）

------

### 1) 头文件：`rkvlm_api.h`

```cpp
// rkvlm_api.h
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// 初始化：加载LLM和图像编码器
// 返回0表示成功；非0表示失败
int rkvlm_init(
    const char* encoder_model_path,
    const char* llm_model_path,
    int max_new_tokens,
    int max_context_len,
    int rknn_core_num);

// 清理KV缓存（可选）
int rkvlm_reset();

// 释放资源
int rkvlm_release();

// 纯文本问答：输入问题，输出回答（out_text 由库 malloc，需要调用 rkvlm_free 释放）
int rkvlm_ask(const char* question, char** out_text);

// 图像+问题：输入图片路径和问题，输出回答
int rkvlm_ask_image(const char* image_path, const char* question, char** out_text);

// 仅图像：输入图片路径，输出图片描述
int rkvlm_describe(const char* image_path, char** out_text);

// 释放由库分配的字符串
void rkvlm_free(char* p);

#ifdef __cplusplus
}
#endif
```

------

### 2) 实现：`rkvlm_api.cpp`

```cpp
// rkvlm_api.cpp
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <mutex>
#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>

#include "image_enc.h"
#include "rkllm.h"
#include "rkvlm_api.h"

#define IMAGE_HEIGHT 392
#define IMAGE_WIDTH 392
#define IMAGE_TOKEN_NUM 196
#define EMBED_SIZE 1536

using namespace std;

static LLMHandle g_llm = nullptr;
static rknn_app_context_t g_imgenc;
static bool g_imgenc_inited = false;

static int g_max_new_tokens = 128;
static int g_max_context_len = 2048;

static std::mutex g_mutex; // 简单串行保护（注意：整个库仍不建议多线程并发）

// ------- 工具函数 -------

// 扩展为方形并填充指定背景色
static cv::Mat expand2square(const cv::Mat& img, const cv::Scalar& bg) {
    int w = img.cols, h = img.rows;
    if (w == h) return img.clone();
    int size = std::max(w, h);
    cv::Mat result(size, size, img.type(), bg);
    int x = (size - w) / 2;
    int y = (size - h) / 2;
    img.copyTo(result(cv::Rect(x, y, w, h)));
    return result;
}

// 将回调流式文本写入 string（通过userdata传入）
static int collect_callback(RKLLMResult* result, void* userdata, LLMCallState state) {
    if (!userdata) return 0;
    std::string* buf = reinterpret_cast<std::string*>(userdata);
    if (state == RKLLM_RUN_NORMAL && result && result->text) {
        buf->append(result->text);
    }
    return 0;
}

// 构造 chat template（与原 main.cpp 保持一致）
static void ensure_chat_template() {
    if (!g_llm) return;
    rkllm_set_chat_template(
        g_llm,
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        "<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n"
    );
}

// 运行 LLM（纯文本）
static int run_llm_text(const char* question, std::string& out) {
    if (!g_llm || !question) return -1;

    RKLLMInput in;
    memset(&in, 0, sizeof(in));
    in.input_type = RKLLM_INPUT_PROMPT;
    in.role = "user";
    in.prompt_input = const_cast<char*>(question);

    RKLLMInferParam params;
    memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;

    ensure_chat_template();

    int ret = rkllm_run(g_llm, &in, &params, (void*)&out);
    return ret;
}

// 运行 LLM（图像 + 问题）
// 这里会按你的流程做OpenCV预处理 -> image_enc编码 -> multimodal输入
static int run_llm_image_text(const char* image_path, const char* question, std::string& out) {
    if (!g_llm || !g_imgenc_inited || !image_path) return -1;
    std::string prompt = question ? question : "Describe this image.";

    // 读取BGR并转RGB
    cv::Mat img_bgr = cv::imread(image_path);
    if (img_bgr.empty()) return -2;
    cv::Mat img;
    cv::cvtColor(img_bgr, img, cv::COLOR_BGR2RGB);

    // 扩展为方形 & resize 到 392x392（背景127.5）
    cv::Scalar bg(127.5, 127.5, 127.5);
    cv::Mat square = expand2square(img, bg);
    cv::Mat resized;
    cv::resize(square, resized, cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), 0, 0, cv::INTER_LINEAR);

    // 图像编码
    const size_t n_image_tokens = IMAGE_TOKEN_NUM;
    const size_t image_embed_len = EMBED_SIZE;
    const int embed_total = int(n_image_tokens * image_embed_len);
    std::vector<float> img_vec(embed_total);

    int r = run_imgenc(&g_imgenc, resized.data, img_vec.data());
    if (r != 0) return -3;

    // 组装 multimodal 输入
    RKLLMInput in;
    memset(&in, 0, sizeof(in));
    in.input_type = RKLLM_INPUT_MULTIMODAL;
    in.role = "user";

    // 建议在问题前显式带 "<image>"，以与训练模板对齐
    std::string mm_prompt;
    if (question && strstr(question, "<image>")) {
        mm_prompt = question;
    } else {
        mm_prompt = std::string("<image>") + prompt;
    }
    in.multimodal_input.prompt = const_cast<char*>(mm_prompt.c_str());
    in.multimodal_input.image_embed = img_vec.data();
    in.multimodal_input.n_image_tokens = n_image_tokens;
    in.multimodal_input.n_image = 1;
    in.multimodal_input.image_height = IMAGE_HEIGHT;
    in.multimodal_input.image_width = IMAGE_WIDTH;

    RKLLMInferParam params;
    memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;

    ensure_chat_template();

    int ret = rkllm_run(g_llm, &in, &params, (void*)&out);
    return ret;
}

// ------- 对外导出函数实现 -------

int rkvlm_init(const char* encoder_model_path,
               const char* llm_model_path,
               int max_new_tokens,
               int max_context_len,
               int rknn_core_num) {
    std::lock_guard<std::mutex> lock(g_mutex);

    if (g_llm || g_imgenc_inited) {
        // 已初始化则先释放
        rkvlm_release();
    }

    g_max_new_tokens = max_new_tokens > 0 ? max_new_tokens : 128;
    g_max_context_len = max_context_len > 0 ? max_context_len : 2048;

    // LLM 参数
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = llm_model_path;
    param.top_k = 1;
    param.max_new_tokens = g_max_new_tokens;
    param.max_context_len = g_max_context_len;
    param.skip_special_token = true;
    param.img_start = (char*)"<|vision_start|>";
    param.img_end = (char*)"<|vision_end|>";
    param.img_content = (char*)"<|image_pad|>";
    param.extend_param.base_domain_id = 1;

    // 初始化 LLM（注册收集回调）
    int ret = rkllm_init(&g_llm, &param, collect_callback);
    if (ret != 0 || !g_llm) {
        g_llm = nullptr;
        return -10;
    }

    // 初始化图像编码器
    memset(&g_imgenc, 0, sizeof(g_imgenc));
    ret = init_imgenc(encoder_model_path, &g_imgenc, rknn_core_num);
    if (ret != 0) {
        rkllm_destroy(g_llm);
        g_llm = nullptr;
        return -11;
    }
    g_imgenc_inited = true;

    return 0;
}

int rkvlm_reset() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm) return -1;
    int ret = rkllm_clear_kv_cache(g_llm, 1, nullptr, nullptr);
    return ret;
}

int rkvlm_release() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_imgenc_inited) {
        release_imgenc(&g_imgenc);
        g_imgenc_inited = false;
    }
    if (g_llm) {
        rkllm_destroy(g_llm);
        g_llm = nullptr;
    }
    return 0;
}

static int make_c_string_from_std(const std::string& s, char** out_text) {
    if (!out_text) return -1;
    char* p = (char*)malloc(s.size() + 1);
    if (!p) return -2;
    memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    *out_text = p;
    return 0;
}

int rkvlm_ask(const char* question, char** out_text) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !question || !out_text) return -1;

    std::string buf;
    int ret = run_llm_text(question, buf);
    if (ret != 0) return ret;

    return make_c_string_from_std(buf, out_text);
}

int rkvlm_ask_image(const char* image_path, const char* question, char** out_text) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !g_imgenc_inited || !image_path || !out_text) return -1;

    std::string buf;
    int ret = run_llm_image_text(image_path, question, buf);
    if (ret != 0) return ret;

    return make_c_string_from_std(buf, out_text);
}

int rkvlm_describe(const char* image_path, char** out_text) {
    return rkvlm_ask_image(image_path, "Describe this image.", out_text);
}

void rkvlm_free(char* p) {
    if (p) free(p);
}
```

------

### 3) CMake 构建文件：`CMakeLists.txt`

> 请根据你本机/SDK 的实际路径，调整 `RKLLM_INCLUDE_DIRS`、`RKLLM_LIBS`、`IMGEC_INCLUDE_DIRS`、`IMGEC_LIBS`、`OpenCV` 路径查找等。

```cmake
cmake_minimum_required(VERSION 3.10)
project(rkvlm_so LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 1) OpenCV
find_package(OpenCV REQUIRED core imgproc imgcodecs)
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# 2) RKLLM / image_enc 头文件与库（示例路径，请按需修改）
# 假设：
#   include/ 下有 rkllm.h, image_enc.h
#   lib/ 下有 librkllm.so, librknnrt.so, libimage_enc.so（名称示例）
set(RKLLM_INCLUDE_DIRS ${CMAKE_SOURCE_DIR}/include)
set(IMGEC_INCLUDE_DIRS ${CMAKE_SOURCE_DIR}/include)
include_directories(${RKLLM_INCLUDE_DIRS} ${IMGEC_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})

# 链接库路径
link_directories(${CMAKE_SOURCE_DIR}/lib)

# 需要链接的库名（按实际SDK提供的名称替换）
set(RKLLM_LIBS rkllm)
set(RKNNRT_LIBS rknnrt)
set(IMGEC_LIBS image_enc)

add_library(rkvlm SHARED rkvlm_api.cpp)
target_include_directories(rkvlm PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(rkvlm
    ${RKLLM_LIBS}
    ${RKNNRT_LIBS}
    ${IMGEC_LIBS}
    ${OpenCV_LIBS}
)

# 输出名：librkvlm.so
set_target_properties(rkvlm PROPERTIES OUTPUT_NAME "rkvlm")
```

### 构建命令

```bash
mkdir build && cd build
cmake ..
make -j
# 生成 ./build/librkvlm.so
```

> 运行时请确保 `librkvlm.so` 以及依赖的 `librkllm.so`、`librknnrt.so`、`libimage_enc.so` 与其依赖的 RKNN 驱动/固件等都能被动态加载（通过 `LD_LIBRARY_PATH` 或安装到系统库路径）。

------

### 4) Python 侧调用示例：`demo.py`（ctypes）

```python
import ctypes
import os

# 载入共享库（路径按需修改）
lib = ctypes.CDLL(os.path.abspath("./build/librkvlm.so"))

# 声明函数签名
lib.rkvlm_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.rkvlm_init.restype = ctypes.c_int

lib.rkvlm_reset.argtypes = []
lib.rkvlm_reset.restype = ctypes.c_int

lib.rkvlm_release.argtypes = []
lib.rkvlm_release.restype = ctypes.c_int

lib.rkvlm_ask.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
lib.rkvlm_ask_image.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
lib.rkvlm_describe.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]

lib.rkvlm_ask.restype = ctypes.c_int
lib.rkvlm_ask_image.restype = ctypes.c_int
lib.rkvlm_describe.restype = ctypes.c_int

lib.rkvlm_free.argtypes = [ctypes.c_char_p]
lib.rkvlm_free.restype = None

def get_and_free(cpp_str_ptr):
    if not cpp_str_ptr:
        return ""
    s = ctypes.string_at(cpp_str_ptr).decode("utf-8", errors="ignore")
    lib.rkvlm_free(cpp_str_ptr)  # 释放C侧内存
    return s

if __name__ == "__main__":
    # 路径示例（按需替换）
    encoder_model_path = b"./models/imgenc.rknn"
    llm_model_path = b"./models/llm.rkllm"
    max_new_tokens = 128
    max_context_len = 2048
    rknn_core_num = 2

    ret = lib.rkvlm_init(encoder_model_path, llm_model_path, max_new_tokens, max_context_len, rknn_core_num)
    if ret != 0:
        raise RuntimeError(f"rkvlm_init failed: {ret}")

    # 1) 纯文本问答
    out_ptr = ctypes.c_char_p()
    q = "用一句话解释RKNN是什么？".encode("utf-8")
    ret = lib.rkvlm_ask(q, ctypes.byref(out_ptr))
    print("Q-only ret:", ret)
    print("Answer:", get_and_free(out_ptr))

    # 2) 图片+问题
    out_ptr = ctypes.c_char_p()
    img_path = b"./test.jpg"
    question = "这张图片里有哪些物体？请用中文简要回答。".encode("utf-8")
    ret = lib.rkvlm_ask_image(img_path, question, ctypes.byref(out_ptr))
    print("Image+Q ret:", ret)
    print("Answer:", get_and_free(out_ptr))

    # 3) 仅图片（自动描述）
    out_ptr = ctypes.c_char_p()
    ret = lib.rkvlm_describe(img_path, ctypes.byref(out_ptr))
    print("Image-only ret:", ret)
    print("Caption:", get_and_free(out_ptr))

    # 可选：清理KV
    lib.rkvlm_reset()

    # 释放
    lib.rkvlm_release()
```

