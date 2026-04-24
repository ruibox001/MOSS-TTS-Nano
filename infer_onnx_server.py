from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import threading
import asyncio

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from onnx_tts_runtime import (
    DEFAULT_BROWSER_ONNX_MODEL_DIR,
    OnnxTtsRuntime,
)

# 配置日志
logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
)

# 创建 FastAPI 应用
app = FastAPI(
    title="MOSS-TTS-Nano ONNX Service",
    description="Text-to-Speech service using MOSS-TTS-Nano with ONNX runtime",
    version="1.0.0"
)

# 配置管理
class Config:
    MAX_CONCURRENT_WORKERS = 4
    DEFAULT_VOICE = "Junhao"
    DEFAULT_PROMPT_AUDIO = "assets/audio/zh_4.wav"
    MAX_TEXT_LENGTH = 1000  # 限制文本长度，防止资源滥用

# 运行时实例池
runtime_pool: list[OnnxTtsRuntime] = []
pool_lock = threading.Lock()
executor: Optional[ThreadPoolExecutor] = None


def initialize_runtime_pool():
    """初始化运行时实例池"""
    global runtime_pool, executor

    with pool_lock:
        if runtime_pool:
            return

        try:
            logging.info(f"Initializing ONNX TTS runtime pool with {Config.MAX_CONCURRENT_WORKERS} workers...")

            # 创建多个运行时实例
            for i in range(Config.MAX_CONCURRENT_WORKERS):
                logging.info(f"Creating runtime instance {i + 1}/{Config.MAX_CONCURRENT_WORKERS}")
                runtime = OnnxTtsRuntime(
                    model_dir=None,  # 使用默认目录
                    thread_count=2,  # 每个实例使用较少线程，避免资源竞争
                    max_new_frames=375,
                    do_sample=True,
                    sample_mode="fixed",
                )

                # 设置生成默认参数
                generation_defaults = runtime.manifest["generation_defaults"]
                generation_defaults["text_temperature"] = 1.0
                generation_defaults["text_top_p"] = 1.0
                generation_defaults["text_top_k"] = 50
                generation_defaults["audio_temperature"] = 0.8
                generation_defaults["audio_top_p"] = 0.95
                generation_defaults["audio_top_k"] = 25
                generation_defaults["audio_repetition_penalty"] = 1.2

                runtime_pool.append(runtime)
                logging.info(f"Runtime instance {i + 1} initialized successfully")

            # 创建线程池执行器
            executor = ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT_WORKERS)
            logging.info(f"ONNX TTS runtime pool initialized with {Config.MAX_CONCURRENT_WORKERS} instances")

        except Exception as e:
            logging.error(f"Failed to initialize runtime pool: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to initialize TTS runtime pool: {str(e)}")


def get_runtime_from_pool() -> OnnxTtsRuntime:
    """从池中获取可用的运行时实例（简单轮询）"""
    if not runtime_pool:
        initialize_runtime_pool()

    # 简单的轮询策略 - 可以根据需要改为更复杂的负载均衡
    with pool_lock:
        # 使用全局计数器实现轮询
        if not hasattr(get_runtime_from_pool, '_counter'):
            get_runtime_from_pool._counter = 0

        index = get_runtime_from_pool._counter % len(runtime_pool)
        get_runtime_from_pool._counter += 1

        return runtime_pool[index]


def synthesize_audio_sync(text: str) -> Tuple[bytes, Dict[str, Any]]:
    """同步执行音频合成"""
    # 从池中获取运行时实例
    tts_runtime = get_runtime_from_pool()

    # 创建临时文件用于存储生成的音频
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        output_audio_path = tmp_file.name

    try:
        # 执行语音合成（使用默认参数）
        logging.info(f"Synthesizing speech for text (length={len(text)}): {text[:100]}...")

        result = tts_runtime.synthesize(
            text=text,
            voice=Config.DEFAULT_VOICE,  # 默认声音
            prompt_audio_path=Config.DEFAULT_PROMPT_AUDIO,  # 默认参考音频
            output_audio_path=output_audio_path,
            sample_mode="fixed",
            do_sample=True,
            streaming=True,
            max_new_frames=375,
            voice_clone_max_text_tokens=75,
            enable_wetext=True,
            enable_normalize_tts_text=True,
            seed=None,
        )

        # 读取生成的音频文件
        audio_path = Path(result["audio_path"])
        if not audio_path.exists():
            raise HTTPException(status_code=500, detail="Failed to generate audio file")

        # 读取音频数据
        with open(audio_path, "rb") as f:
            audio_data = f.read()

        # 删除临时文件
        audio_path.unlink(missing_ok=True)

        logging.info(
            f"Audio generated successfully: sample_rate={result['sample_rate']}, "
            f"frames={int(result['audio_token_ids'].shape[0])}"
        )

        return audio_data, result

    except Exception as e:
        # 清理临时文件
        Path(output_audio_path).unlink(missing_ok=True)
        raise e


async def synthesize_audio_async(text: str) -> Tuple[bytes, Dict[str, Any]]:
    """异步执行音频合成"""
    # 确保运行时池已初始化
    initialize_runtime_pool()
    
    # 在线程池中执行
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, synthesize_audio_sync, text)


class TTSRequest(BaseModel):
    """TTS 请求模型"""
    text: str = Field(..., description="要转换为语音的文本", max_length=Config.MAX_TEXT_LENGTH)


@app.get("/health")
async def health_check():
    """健康检查接口"""
    pool_size = len(runtime_pool) if runtime_pool else 0
    return {
        "status": "healthy",
        "service": "MOSS-TTS-Nano ONNX",
        "concurrent_workers": Config.MAX_CONCURRENT_WORKERS,
        "initialized_instances": pool_size
    }


@app.get("/tts")
async def text_to_speech_get(
    text: str = Query(..., description="要转换为语音的文本", max_length=Config.MAX_TEXT_LENGTH)
):
    """
    文本转语音接口 (GET)

    接收文本参数，返回 WAV 格式的音频流，可直接在浏览器中播放

    Args:
        text: 要转换为语音的文本

    Returns:
        WAV 格式的音频流
    """
    # 验证输入
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Text parameter cannot be empty")

    text = text.strip()

    try:
        # 执行音频合成
        audio_data, result = await synthesize_audio_async(text)

        # 返回音频流，设置为 inline 以便在浏览器中直接播放
        return StreamingResponse(
            io.BytesIO(audio_data),
            media_type="audio/wav",
            headers={
                "Content-Disposition": f"inline; filename=output.wav",
                "Content-Length": str(len(audio_data)),
                "Cache-Control": "no-cache",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Unexpected error in TTS endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/tts", response_class=StreamingResponse)
async def text_to_speech(request: TTSRequest):
    """
    文本转语音接口

    接收文本，返回 WAV 格式的音频流

    Args:
        request: 包含 text 字段的请求体

    Returns:
        WAV 格式的音频流
    """
    # 验证输入
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    text = request.text.strip()

    try:
        # 执行音频合成
        audio_data, result = await synthesize_audio_async(text)

        # 返回音频流
        return StreamingResponse(
            io.BytesIO(audio_data),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=output.wav",
                "Content-Length": str(len(audio_data)),
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Unexpected error in TTS endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.on_event("shutdown")
async def shutdown_event():
    """服务关闭时清理资源"""
    global executor
    if executor:
        logging.info("Shutting down thread pool executor...")
        executor.shutdown(wait=True)
        logging.info("Thread pool executor shut down successfully")


if __name__ == "__main__":
    import uvicorn

    logging.info("Starting MOSS-TTS-Nano ONNX FastAPI server with multi-concurrency support...")
    logging.info(f"Max concurrent workers: {Config.MAX_CONCURRENT_WORKERS}")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        workers=1  # 使用单 worker，通过线程池实现并发
    )