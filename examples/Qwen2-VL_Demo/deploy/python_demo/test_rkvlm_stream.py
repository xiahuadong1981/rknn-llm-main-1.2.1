import ctypes
import os
import threading
import queue
import time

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

# 非流式接口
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


# ========== TokenStream：保存回调 + 时间戳 + 输出字符长度 ==========
class TokenStream:
    def __init__(self):
        self.queue = queue.Queue()
        self.end_event = threading.Event()
        self.error = None

        # 时间
        self.call_start_time = None
        self.call_end_time = None
        self.first_token_time = None
        self.last_token_time = None
        self.token_timestamps = []

        self._cb = None  # 防 GC

        # 输出文字统计
        self.output_char_count = 0

    def callback(self, text_ptr, is_end):
        if text_ptr:
            chunk = text_ptr.decode("utf-8", errors="ignore")
        else:
            chunk = ""

        if chunk:
            now = time.time()

            # 记录 token 时间
            if self.first_token_time is None:
                self.first_token_time = now
            self.last_token_time = now
            self.token_timestamps.append(now)

            # 累加输出字符数量
            self.output_char_count += len(chunk)

            # 推入队列
            self.queue.put(chunk)

        if is_end:
            self.end_event.set()
            self.queue.put(None)

    def generator(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            yield item


# ========== 包装器：添加 stats ==========
class StreamWithStats:
    def __init__(self, gen, stats: dict):
        self._gen = gen
        self.stats = stats

    def __iter__(self): return self
    def __next__(self): return next(self._gen)


# ========== 核心流式函数 ==========
def _run_and_stream(call_func, *args, stats=None):
    ts = TokenStream()
    cb = STREAM_CB_TYPE(ts.callback)
    ts._cb = cb

    ret = lib.rkvlm_set_stream_callback(cb)
    if ret != 0:
        raise RuntimeError(f"rkvlm_set_stream_callback failed: {ret}")

    # 后台线程：执行 C 调用
    def runner():
        ts.call_start_time = time.time()
        r = call_func(*args)
        ts.call_end_time = time.time()
        if r != 0:
            ts.error = RuntimeError(f"C call failed, ret={r}")
            ts.queue.put(None)

    t = threading.Thread(target=runner, daemon=True)
    t.start()

    # 生成器：边取边输出
    def gen():
        for chunk in ts.generator():
            yield chunk

        t.join()

        if ts.error:
            raise ts.error

        # ===== 填充统计 =====
        if stats is not None:
            # 总耗时（C 调用时间）
            if ts.call_start_time and ts.call_end_time:
                total_time = ts.call_end_time - ts.call_start_time
                stats["total_time"] = total_time
            else:
                total_time = None
                stats["total_time"] = None

            # 首 token 延迟（图像 + 文本 + prefill 的总时间）
            if ts.first_token_time:
                first_token_latency = ts.first_token_time - ts.call_start_time
                stats["first_token_latency"] = first_token_latency
            else:
                first_token_latency = None
                stats["first_token_latency"] = None

            # 回答时间（仅生成阶段）
            if ts.first_token_time and ts.last_token_time:
                answer_time = ts.last_token_time - ts.first_token_time
            else:
                answer_time = None
            stats["answer_time"] = answer_time

            # 输出 token 统计（注意：这里仍是“step 数”，不是模型内部真 token 数）
            output_step_count = len(ts.token_timestamps)
            stats["output_step_count"] = output_step_count  # 回调次数
            # 如果你想用“字符 ~ token”的近似，可以把下行改成 ts.output_char_count
            stats["output_token_count"] = output_step_count

            # 输出文字数量（真实字符数）
            stats["output_char_count"] = ts.output_char_count

            # 输出 TPS（按 step 计）
            if answer_time and output_step_count > 0:
                output_tps = output_step_count / answer_time
            else:
                output_tps = None
            stats["output_tokens_per_second"] = output_tps

            # 总 token 数（这里是：输入近似 token + 输出 step 数）
            stats["total_token_count"] = stats.get("input_token_count", 0) + output_step_count

            # 每秒输入 token（用首 token 延迟粗略估算）
            input_token_count = stats.get("input_token_count", 0)
            if first_token_latency and input_token_count > 0:
                stats["input_tokens_per_second"] = input_token_count / first_token_latency
            else:
                stats["input_tokens_per_second"] = None

            # 如果有图片 token，就给出图片 token 的 TPS（同样是粗略估算）
            image_token_count = stats.get("image_token_count")
            if image_token_count is not None and first_token_latency:
                stats["image_input_tokens_per_second"] = image_token_count / first_token_latency
            else:
                stats["image_input_tokens_per_second"] = None

    return gen()


# ========== 文本接口 ==========
def stream_rkvlm_text(prompt: str):
    if not isinstance(prompt, str):
        raise TypeError("prompt must be str")

    prompt_bytes = prompt.encode("utf-8")

    # 文本输入：用字符长度近似 token 数
    text_token_count = len(prompt)
    text_char_count = len(prompt)

    stats = {
        "input_token_count": text_token_count,   # 仅文本（无图）
        "input_char_count": text_char_count,
        "text_token_count": text_token_count,
        "text_char_count": text_char_count,
        # 无图片时，这些字段保持缺省
        "image_token_count": 0,
        "image_input_time_py": 0.0,
    }

    gen = _run_and_stream(
        lib.rkvlm_ask_stream,
        prompt_bytes,
        stats=stats,
    )

    return StreamWithStats(gen, stats)


# ========== 图像接口 ==========
def stream_rkvlm_image(image_path: str, prompt: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)
    if not isinstance(prompt, str):
        raise TypeError("prompt must be str")

    # ===== 图片路径编码时间（Python 层的“图片输入时间”，仅供参考）=====
    t_img_start = time.time()
    image_bytes = image_path.encode("utf-8")
    t_img_end = time.time()
    image_input_time_py = t_img_end - t_img_start

    # 文本编码
    prompt_bytes = prompt.encode("utf-8")

    # 文本 token 近似
    text_token_count = len(prompt)
    text_char_count = len(prompt)

    # 视觉 token 数：根据模型结构，这里用 196（从你的 log 中看到 dims=[196,1536,...]）
    image_token_count = 196  # 如果换模型，这个值需要同步修改

    stats = {
        # 总输入 token ≈ 文本 token + 图片 token
        "input_token_count": text_token_count + image_token_count,
        "input_char_count": text_char_count,

        "text_token_count": text_token_count,
        "text_char_count": text_char_count,

        "image_token_count": image_token_count,
        "image_input_time_py": image_input_time_py,  # Python 层图片路径处理时间
    }

    gen = _run_and_stream(
        lib.rkvlm_ask_image_stream,
        image_bytes,
        prompt_bytes,
        stats=stats,
    )

    return StreamWithStats(gen, stats)


# ========== 初始化 / 释放 ==========
def init_rkvlm():
    encoder_path = b"/home/models/Qwen2-VL-2B-RKLLM/qwen2_vl_2b_vision_rk3588.rknn"
    llm_path = b"/home/models/Qwen2-VL-2B-RKLLM/qwen2-vl-llm_rk3588.rkllm"
    ret = lib.rkvlm_init(encoder_path, llm_path, 128, 512, 3)
    if ret != 0:
        raise RuntimeError(f"rkvlm_init failed: {ret}")

def release_rkvlm():
    lib.rkvlm_release()

init_rkvlm()


# ========== 打印统计 ==========
def pretty_print_stats(title, s):
    print(f"\n===== {title} =====")
    print(f"总耗时 total_time: {s.get('total_time'):.3f}s" if s.get("total_time") is not None else "总耗时 total_time: None")
    print(f"首 token 延迟 first_token_latency: {s.get('first_token_latency')}")
    print(f"回答时间 answer_time: {s.get('answer_time')}")

    print(f"输入 token 数(文本+图片): {s.get('input_token_count')}")
    print(f"  文本 token 数: {s.get('text_token_count')}")
    print(f"  图片 token 数(估计): {s.get('image_token_count')}")

    print(f"输出 token 数(按step计): {s.get('output_token_count')}")
    print(f"总 token 数: {s.get('total_token_count')}")

    print(f"输入字符数: {s.get('input_char_count')}")
    print(f"输出字符数: {s.get('output_char_count')}")

    print(f"每秒输入 token: {s.get('input_tokens_per_second')}")
    print(f"每秒输出 token: {s.get('output_tokens_per_second')}")
    print(f"图片输入时间(Python) image_input_time_py: {s.get('image_input_time_py')}s")
    print(f"图片输入 token 速率(估计) image_input_tokens_per_second: {s.get('image_input_tokens_per_second')}")


# ========== Demo ==========
if __name__ == "__main__":
    try:
        print("文本流式示例：")
        g_text = stream_rkvlm_text("用中文介绍一下你自己")
        for chunk in g_text:
            print(chunk, end="", flush=True)
        pretty_print_stats("文本统计", g_text.stats)

        print("\n" + "=" * 40)

        print("图像流式示例：")
        g_img = stream_rkvlm_image("demo.jpg", "这张图片里有什么？")
        for chunk in g_img:
            print(chunk, end="", flush=True)
        pretty_print_stats("图像统计", g_img.stats)

    finally:
        release_rkvlm()
