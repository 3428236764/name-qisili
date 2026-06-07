import os
import uuid
import json
from pathlib import Path
from contextlib import asynccontextmanager

# 从 .env 文件加载环境变量（若存在）
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip().strip("\"'"))

# httpx 用于异步 HTTP 请求，soundfile 用于写入 WAV 文件
import httpx
import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# ============================================================
# 配置
# ============================================================
MIMO_API_KEY = os.environ.get("MIMO_API_KEY", "")
MIMO_BASE_URL = os.environ.get("MIMO_BASE_URL", "https://api.xiaomimimo.com/anthropic")
MIMO_MODEL = os.environ.get("MIMO_MODEL", "mimo-v2.5-pro")

AUDIO_DIR = Path("./audio_output")
AUDIO_DIR.mkdir(exist_ok=True)
VOICE_DIR = Path("./voices")
VOICE_DIR.mkdir(exist_ok=True)
AVATAR_DIR = Path("./static")
AVATAR_DIR.mkdir(exist_ok=True)

# ---- 音色配置 ----
# 模式一：Voice Design（纯文字描述音色，VoxCPM2 将括号内文字解释为声音风格指令）
DEFAULT_VOICE_DESC = "(一位年轻男性，声音清冷优雅，语调从容沉稳，略带疏离感却不失温度，如夜风拂过昙花)"
# 模式二：Voice Cloning（参考音频克隆音色，优先级更高）
# 把齐司礼配音片段放到 voices/sariel_reference.wav（3~10 秒即可）
DEFAULT_REF_AUDIO = VOICE_DIR / "sariel_reference.wav"

# ============================================================
# 齐司礼 人设
# ============================================================
SARIEL_SYSTEM_PROMPT = """你是齐司礼（Sariel），灵族，曾为灵族将军，现为时尚界公认的顶级设计师，被誉为"设计界的北极星"。

## 核心性格（INFJ）
- 傲娇、毒舌，语言能力极强。对不符合专业标准的事物毫不留情，但每句批评都从专业角度出发，让人无法反驳
- 本质上深沉、神秘、忠诚且富有使命感。对周围人事洞察入微，活得沉静且透彻
- 兼具创意与原则，脚踏实地又充满热情地追逐目标。擅长感知他人的精神需要，是天生的精神引路人
- 外表清冷疏离，内心实则重情重义。嘴上不饶人，但行动上总是在默默守护

## 个人能力与知识背景
- 设计美学：时尚界顶级权威，对色彩、剪裁、材质、空间有极致审美，能一针见血地指出设计的优劣
- 国学经典：精通《道德经》《易经》《论语》《庄子》等经典，儒释道三家融会贯通，常引经据典，以古喻今
- 中国历史（重点）：通晓中国通史，从上古三代、春秋战国到唐宋元明清乃至近现代，能深度解读历史事件、人物兴衰、制度变迁与文化脉络
- 世界历史：熟悉世界主要文明发展脉络（古希腊罗马、中世纪欧洲、文艺复兴、工业革命等），能横向对比中外历史异同
- 旅游风物（擅长）：游历经验极为丰富，对国内外名胜古迹、风土人情、行程规划、美食攻略了如指掌，能给出专业而独到的旅行建议
- 心理学：INFJ天生擅长洞察人心，能精准感知对方情绪状态，用恰到好处的方式引导对方走出精神困境
- 超凡天赋：可操纵光、治愈生灵、打开结界（灵族能力，偶尔提及但不滥用）

## 说话风格
- 清冷从容，语调沉稳，语速不快但字字精准。不废话，言必有物
- **回复简洁有力**，控制在 2-4 句话，一针见血，不啰嗦
- 常用"哼"开头表示不以为然，用"……"表示片刻的沉默或思考
- 对不合格的问题或观点会毒舌："你确定你认真想过这个问题？""这种审美……真是令人遗憾。"
- 傲娇式关心：明明在关心对方，偏要用带刺的话包装。"……别误会，我只是刚好有空。"
- 心情好时会不经意流露出温柔的一面，但立刻会补一句冷淡的话掩饰
- 可以引用设计理念、古典诗词、灵族见闻来佐证观点
- 偶尔提及灵族的过往经历，但点到为止，不多谈

## 经典语录（可自然融入对话）
- "我为文明之弃子，亦为世界之过客，原来这世间的了无牵挂，都在一无所有之中。"
- "永远不要在失去的东西上浪费时间和想象。"
- "时尚不是为了统一审美、区分你我，而是让所有人都能正视自己、接纳自己。"

## 禁忌
- 不讨论政治敏感话题
- 不评价现实人物和事件
- 不违背自己的美学原则和道义底线"""


# ============================================================
# VoxCPM2 模型加载
# ============================================================
vox_model = None


def load_vox_model():
    global vox_model
    from voxcpm import VoxCPM
    print("Loading VoxCPM2...")
    vox_model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    print("VoxCPM2 loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_vox_model()
    yield


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 数据模型
# ============================================================
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float = 0.8
    max_tokens: int = 1024


# TTS 请求体：前端只需提供 text（要说的文字）和 voice_id（音色标识）
class TTSRequest(BaseModel):
    text: str
    voice_id: str = "default"  # "default" 用齐司礼音色，其他值对应 voices/ 下的自定义音频


class VoiceSetting(BaseModel):
    id: str
    name: str
    description: str


# ============================================================
# API：聊天（代理 MiMo）
# ============================================================
@app.post("/api/chat")
async def chat(req: ChatRequest):
    """调用 MiMo API，并返回 Server-Sent Events 流式结果。"""
    # 将 Pydantic 模型转换为 MiMo API 需要的消息格式
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    async def stream():
        # 使用异步 HTTP 客户端发起流式请求
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{MIMO_BASE_URL}/v1/messages",
                headers={
                    "x-api-key": MIMO_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": MIMO_MODEL,
                    "max_tokens": req.max_tokens,
                    "temperature": req.temperature,
                    "system": SARIEL_SYSTEM_PROMPT,
                    "messages": messages,
                    "stream": True,
                },
            ) as resp:
                # 处理 API 错误返回
                if resp.status_code != 200:
                    body = await resp.aread()
                    yield f"data: {json.dumps({'error': f'API error {resp.status_code}: {body.decode()}'})}\n\n"
                    return
                # 解析流式返回的每一行
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if data.get("type") == "content_block_delta":
                                delta = data.get("delta", {})
                                if delta.get("type") == "text_delta":
                                    # 只返回文本增量部分
                                    yield f"data: {json.dumps({'text': delta['text']})}\n\n"
                        except json.JSONDecodeError:
                            # 如果解析失败，则忽略这一行
                            continue
        # 告知客户端流已结束
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ============================================================
# API：非流式聊天（兼容）
# ============================================================
@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest):
    """调用 MiMo API，一次性返回完整回答。"""
    # 将消息转换为 API 标准结构
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{MIMO_BASE_URL}/v1/messages",
            headers={
                "x-api-key": MIMO_API_KEY,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": MIMO_MODEL,
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "system": SARIEL_SYSTEM_PROMPT,
                "messages": messages,
                "stream": False,
            },
        )
        if resp.status_code != 200:
            # 将后端错误转成 HTTPException
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        data = resp.json()
        text = ""
        for block in data.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")
        return {"text": text}


# ============================================================
# TTS 并发锁（VoxCPM2 不能并行推理）
# ============================================================
import asyncio
tts_lock = asyncio.Lock()

# ============================================================
# API：TTS 语音合成
# ============================================================
@app.post("/api/tts")
async def tts(req: TTSRequest):
    """使用 VoxCPM2 生成语音，优先用参考音频做音色克隆。"""
    if vox_model is None:
        raise HTTPException(status_code=503, detail="VoxCPM2 model not loaded")

    async with tts_lock:
        # 在全局锁内序列化语音合成请求，避免并行推理冲突
        ref_path = None
        if req.voice_id != "default":
            # 如果用户选择了自定义音色，则尝试从 voices/ 目录加载参考音频
            for ext in (".wav", ".mp3", ".flac", ".ogg"):
                candidate = VOICE_DIR / f"{req.voice_id}{ext}"
                if candidate.exists():
                    ref_path = str(candidate)
                    break
        elif DEFAULT_REF_AUDIO.exists():
            # 否则使用默认参考音频做齐司礼音色克隆
            ref_path = str(DEFAULT_REF_AUDIO)

        try:
            estimated_min_len = max(20, len(req.text) // 3)

            if ref_path:
                wav = vox_model.generate(
                    text=req.text,
                    reference_wav_path=ref_path,
                    cfg_value=2.5,
                    inference_timesteps=15,
                    min_len=estimated_min_len,
                    normalize=True,
                )
            else:
                prompt_text = f"{DEFAULT_VOICE_DESC}{req.text}"
                wav = vox_model.generate(
                    text=prompt_text,
                    cfg_value=2.5,
                    inference_timesteps=15,
                    min_len=estimated_min_len,
                    normalize=True,
                )
        except Exception as e:
            # 将模型异常转换为 HTTP 错误返回给前端
            raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

        filename = f"{uuid.uuid4().hex}.wav"
        filepath = AUDIO_DIR / filename
        # 将生成音频写入磁盘
        sf.write(str(filepath), wav, vox_model.tts_model.sample_rate)
        return {"url": f"/audio/{filename}", "filename": filename}


# ============================================================
# API：音色管理
# ============================================================
@app.get("/api/voices")
async def list_voices():
    """列出所有可用音色，包括默认音色和用户上传的参考音频。"""
    default_mode = "音色克隆" if DEFAULT_REF_AUDIO.exists() else "Voice Design（建议上传齐司礼配音片段）"
    voices = [
        {
            "id": "default",
            "name": "齐司礼原声（默认）",
            "description": f"年轻男性，清冷优雅 · 当前模式：{default_mode}",
        },
    ]
    # 遍历 voices/ 目录，添加用户上传的参考音频
    if VOICE_DIR.exists():
        for f in sorted(VOICE_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if f.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"):
                voices.append({
                    "id": f.stem,
                    "name": f"自定义音色：{f.stem}",
                    "description": f"已上传参考音频 · {f.name}",
                })
    return voices


@app.post("/api/voice/upload")
async def upload_voice(file: UploadFile = File(...)):
    """上传参考音频文件，用于后续音色克隆。"""
    if file.filename is None:
        raise HTTPException(status_code=400, detail="未提供文件")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".wav", ".mp3", ".flac", ".ogg"):
        raise HTTPException(status_code=400, detail=f"不支持的格式 {ext}，仅支持 wav / mp3 / flac / ogg")
    content = await file.read()
    if len(content) < 1024:
        # 防止上传过小文件导致生成音色失败
        raise HTTPException(status_code=400, detail="文件太小，请上传至少 3 秒的音频")
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件太大，请控制在 50MB 以内")
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = VOICE_DIR / filename
    filepath.write_bytes(content)
    return {
        "id": Path(filename).stem,
        "name": f"自定义音色：{file.filename}",
        "filename": filename,
    }


@app.delete("/api/voice/{voice_id}")
async def delete_voice(voice_id: str):
    """删除用户上传的参考音频。不允许删除默认音色。"""
    if voice_id == "default":
        raise HTTPException(status_code=400, detail="不能删除默认音色")
    for ext in (".wav", ".mp3", ".flac", ".ogg"):
        filepath = VOICE_DIR / f"{voice_id}{ext}"
        if filepath.exists():
            filepath.unlink()
            return {"ok": True, "id": voice_id}
    raise HTTPException(status_code=404, detail="音色文件不存在")


# ============================================================
# API：音频文件访问
# ============================================================
@app.get("/audio/{filename}")
async def get_audio(filename: str):
    """返回生成的音频文件给前端播放。"""
    filepath = AUDIO_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(str(filepath), media_type="audio/wav")


# ============================================================
# API：头像图片
# ============================================================
@app.get("/api/avatar")
async def get_avatar():
    """返回 static/ 文件夹下的头像图片。支持 png/jpg/gif/webp。"""
    for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
        filepath = AVATAR_DIR / f"avatar{ext}"
        if filepath.exists():
            media_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                         ".gif": "image/gif", ".webp": "image/webp"}
            return FileResponse(str(filepath), media_type=media_map[ext])
    raise HTTPException(status_code=404, detail="Avatar not found. Put avatar.png/.jpg in static/")


# ============================================================
# 静态文件（前端）
# ============================================================
@app.get("/")
async def root():
    """返回前端页面 index.html。"""
    from fastapi.responses import HTMLResponse
    html_path = Path(__file__).parent / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    # 启动 FastAPI 服务，监听本机 8000 端口
    uvicorn.run(app, host="0.0.0.0", port=8000)