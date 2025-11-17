#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

    // =============== 基础初始化/释放接口 ===============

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

    // =============== 非流式（一次性返回字符串）接口 ===============

    // 纯文本问答：输入问题，输出回答（out_text 由库 malloc，需要调用 rkvlm_free 释放）
    int rkvlm_ask(const char* question, char** out_text);

    // 图像+问题：输入图片路径和问题，输出回答
    int rkvlm_ask_image(const char* image_path, const char* question, char** out_text);

    // 仅图像：输入图片路径，输出图片描述
    int rkvlm_describe(const char* image_path, char** out_text);

    // 释放由库分配的字符串
    void rkvlm_free(char* p);

    // =============== 流式接口扩展 ===============
    //
    // 为了支持和 main.cpp 一样的“边推理边输出”，我们增加一个 C 回调：
    // 每次生成一段新文本，就会调用一次。
    //
    // text_chunk：本次追加的文本（UTF-8），生成结束时可能为空字符串 ""
    // is_end   ：0 = 正常追加中；1 = 本轮回答结束（FINISH）
    //
    // 注意：回调在 rkvlm_ask_stream / rkvlm_ask_image_stream 调用线程中被同步触发。

    typedef void (*rkvlm_stream_callback_t)(const char* text_chunk, int is_end);

    // 设置全局流式回调（可以传 NULL 取消）
    int rkvlm_set_stream_callback(rkvlm_stream_callback_t cb);

    // 纯文本流式问答：不返回字符串，只通过回调输出
    int rkvlm_ask_stream(const char* question);

    // 图像+问题流式问答：不返回字符串，只通过回调输出
    int rkvlm_ask_image_stream(const char* image_path, const char* question);

#ifdef __cplusplus
}
#endif
