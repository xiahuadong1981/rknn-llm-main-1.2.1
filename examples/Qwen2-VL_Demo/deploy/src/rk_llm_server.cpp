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
