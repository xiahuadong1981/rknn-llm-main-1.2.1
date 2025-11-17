import ctypes
import os
import threading
import queue

# 1. 加载 .so
lib_path = "/home/radxa/Desktop/Shaun_Howard/rknn-llm-main-1.2.1/examples/Qwen2-VL_Demo/deploy/install/demo_Linux_aarch64/librkvlm.so"
lib = ctypes.cdll.LoadLibrary(lib_path)

# 2. 声明 C 函数原型
lib.rkvlm_init.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]
lib.rkvlm_init.restype = ctypes.c_int

lib.rkvlm_reset.argtypes = []
lib.rkvlm_reset.restype = ctypes.c_int

lib.rkvlm_release.argtypes = []
lib.rkvlm_release.restype = ctypes.c_int

# 非流式接口（可选，可不用）
lib.rkvlm_ask.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
lib.rkvlm_ask.restype = ctypes.c_int
lib.rkvlm_free.argtypes = [ctypes.c_char_p]
lib.rkvlm_free.restype = None

# ========== 流式回调接口 ==========
STREAM_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int)

lib.rkvlm_set_stream_callback.argtypes = [STREAM_CB_TYPE]
lib.rkvlm_set_stream_callback.restype = ctypes.c_int

lib.rkvlm_ask_stream.argtypes = [ctypes.c_char_p]
lib.rkvlm_ask_stream.restype = ctypes.c_int

lib.rkvlm_ask_image_stream.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
lib.rkvlm_ask_image_stream.restype = ctypes.c_int


# ========== 一个小工具：把 C 回调“转成” Python generator ==========

class TokenStream:
    def __init__(self):
        self.queue = queue.Queue()
        self.end_event = threading.Event()
        self.error = None  # 用来传递 C 层的错误码

    def callback(self, text_ptr, is_end):
        """给 C 回调用的函数：推送 token 到队列"""
        if text_ptr:
            chunk = text_ptr.decode("utf-8", errors="ignore")
        else:
            chunk = ""

        if chunk:
            # 把增量 token 放进队列
            self.queue.put(chunk)

        if is_end:
            # 通知结束：放一个 None 作为结束标记
            self.end_event.set()
            self.queue.put(None)

    def generator(self):
        """给 Python 侧使用的生成器"""
        while True:
            item = self.queue.get()
            if item is None:
                break
            yield item


def _run_and_stream(call_func, *args):
    """
    通用流式封装：
    - call_func 是 C 函数（rkvlm_ask_stream 或 rkvlm_ask_image_stream）
    - *args 是它的参数
    - 返回一个 Python 生成器，yield 每次 callback 过来的增量字符串
    """
    ts = TokenStream()
    cb = STREAM_CB_TYPE(ts.callback)

    # 设置这次调用专用的回调
    ret = lib.rkvlm_set_stream_callback(cb)
    if ret != 0:
        raise RuntimeError(f"rkvlm_set_stream_callback failed: {ret}")

    # 后台线程里跑阻塞的 C 调用，
    # 主线程这边从队列里拿增量 chunk，做到“边算边 yield”
    def runner():
        r = call_func(*args)
        if r != 0:
            ts.error = RuntimeError(f"C call failed, ret={r}")
            # 如果 C 出错可能没触发 FINISH，这里确保 generator 能退出
            ts.queue.put(None)

    t = threading.Thread(target=runner, daemon=True)
    t.start()

    # 把队列中的增量一个个 yield 出去
    for chunk in ts.generator():
        yield chunk

    # 等线程结束
    t.join()

    # 如果 C 层出错，抛异常给上层
    if ts.error:
        raise ts.error


# ========== 对外暴露的“像 OpenAI 一样用”的接口 ==========

def stream_rkvlm_text(prompt: str):
    """
    本地 Qwen-LM 纯文本流式接口：
    用法：
        for chunk in stream_rkvlm_text("你好"):
            print(chunk, end="")
    """
    if not isinstance(prompt, str):
        raise TypeError("prompt must be str")

    return _run_and_stream(
        lib.rkvlm_ask_stream,
        prompt.encode("utf-8"),
    )


def stream_rkvlm_image(image_path: str, prompt: str):
    """
    本地 Qwen-VL 图像 + 文本流式接口：
    用法：
        for chunk in stream_rkvlm_image("demo.jpg", "图里有什么？"):
            print(chunk, end="")
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)
    if not isinstance(prompt, str):
        raise TypeError("prompt must be str")

    return _run_and_stream(
        lib.rkvlm_ask_image_stream,
        image_path.encode("utf-8"),
        prompt.encode("utf-8"),
    )


# ========== 初始化模型 ==========

def init_rkvlm():
    encoder_path = b"/home/models/Qwen2-VL-2B-RKLLM/qwen2_vl_2b_vision_rk3588.rknn"
    llm_path = b"/home/models/Qwen2-VL-2B-RKLLM/qwen2-vl-llm_rk3588.rkllm"

    ret = lib.rkvlm_init(
        encoder_path,
        llm_path,
        128,  # max_new_tokens 模型允许“输出”的最大 token 数量
        512,  # max_context_len 模型允许“输出” + “输入” 的最大 token 数量
        3  # rknn_core_num
    )
    if ret != 0:
        raise RuntimeError(f"rkvlm_init failed: {ret}")


def release_rkvlm():
    lib.rkvlm_release()


init_rkvlm()

# ========== demo：像你现在的 stream_qwen_vl 一样用 ==========

if __name__ == "__main__":

    try:
        print("文本流式示例：")
        for chunk in stream_rkvlm_text("用中文介绍一下你自己"):
            print(chunk, end="", flush=True)
        print("\n" + "=" * 40)

        print("图像流式示例：")
        img = "demo.jpg"
        for chunk in stream_rkvlm_image(img, "这张图片里有什么？"):
            print(chunk, end="", flush=True)
        print("\n" + "=" * 40)

    finally:
        release_rkvlm()
