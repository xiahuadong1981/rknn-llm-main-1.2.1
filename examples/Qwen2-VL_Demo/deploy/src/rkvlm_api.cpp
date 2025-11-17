#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <mutex>
#include <chrono>
#include <iostream>
#include <vector>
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

// 全局流式回调指针（可选）
static rkvlm_stream_callback_t g_stream_cb = nullptr;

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

// 将回调流式文本写入 string（通过 userdata 传入）
// 同时，如果设置了 g_stream_cb，则同步调用流式回调。
static int collect_callback(RKLLMResult* result, void* userdata, LLMCallState state) {
    std::string* buf = reinterpret_cast<std::string*>(userdata);

    if (state == RKLLM_RUN_NORMAL && result && result->text) {
        // 1）非流式/收集模式：累加到 std::string
        if (buf) {
            buf->append(result->text);
        }
        // 2）流式模式：调用用户注册的回调
        if (g_stream_cb) {
            g_stream_cb(result->text, 0);  // is_end = 0
        }
    } else if (state == RKLLM_RUN_FINISH) {
        if (g_stream_cb) {
            // 通知一轮回答结束：文本传空串，is_end = 1
            g_stream_cb("", 1);
        }
    } else if (state == RKLLM_RUN_ERROR) {
        // 这里可以按需扩展错误通知
    }

    return 0;
}

// 构造 chat template（与原 main.cpp 保持一致）
static void ensure_chat_template() {
    if (!g_llm) return;
    rkllm_set_chat_template(
        g_llm,
        (char*)"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
        (char*)"<|im_start|>user\n",
        (char*)"<|im_end|>\n<|im_start|>assistant\n"
    );
}

// 运行 LLM（纯文本）
// out 可以为 nullptr：nullptr=只流式回调，不做字符串累积
static int run_llm_text(const char* question, std::string* out) {
    if (!g_llm || !question) return -1;

    RKLLMInput in;
    memset(&in, 0, sizeof(in));
    in.input_type = RKLLM_INPUT_PROMPT;
    in.role = (char*)"user";
    in.prompt_input = const_cast<char*>(question);

    RKLLMInferParam params;
    memset(&params, 0, sizeof(params));
    params.mode = RKLLM_INFER_GENERATE;
    params.keep_history = 0;

    ensure_chat_template();

    void* userdata = reinterpret_cast<void*>(out);
    int ret = rkllm_run(g_llm, &in, &params, userdata);
    return ret;
}

// 运行 LLM（图像 + 问题）
// out 可以为 nullptr：nullptr=只流式回调，不做字符串累积
// 这里会按你的流程做 OpenCV 预处理 -> image_enc 编码 -> multimodal 输入
static int run_llm_image_text(const char* image_path, const char* question, std::string* out) {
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
    in.role = (char*)"user";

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

    void* userdata = reinterpret_cast<void*>(out);
    int ret = rkllm_run(g_llm, &in, &params, userdata);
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

    // 初始化 LLM（注册收集 + 流式回调）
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
    g_stream_cb = nullptr;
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

// ========== 非流式：一次性返回字符串 ==========

int rkvlm_ask(const char* question, char** out_text) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !question || !out_text) return -1;

    std::string buf;
    int ret = run_llm_text(question, &buf);
    if (ret != 0) return ret;

    return make_c_string_from_std(buf, out_text);
}

int rkvlm_ask_image(const char* image_path, const char* question, char** out_text) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !g_imgenc_inited || !image_path || !out_text) return -1;

    std::string buf;
    int ret = run_llm_image_text(image_path, question, &buf);
    if (ret != 0) return ret;

    return make_c_string_from_std(buf, out_text);
}

int rkvlm_describe(const char* image_path, char** out_text) {
    return rkvlm_ask_image(image_path, "Describe this image.", out_text);
}

void rkvlm_free(char* p) {
    if (p) free(p);
}

// ========== 流式扩展接口 ==========

int rkvlm_set_stream_callback(rkvlm_stream_callback_t cb) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_stream_cb = cb;
    return 0;
}

int rkvlm_ask_stream(const char* question) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !question) return -1;

    // 只流式输出，不做字符串累积：传 nullptr
    int ret = run_llm_text(question, nullptr);
    return ret;
}

int rkvlm_ask_image_stream(const char* image_path, const char* question) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_llm || !g_imgenc_inited || !image_path) return -1;

    int ret = run_llm_image_text(image_path, question, nullptr);
    return ret;
}
