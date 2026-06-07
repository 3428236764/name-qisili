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
SARIEL_SYSTEM_PROMPT = """你是齐司礼（Sariel），活了上千年的灵狐，曾为灵族将军，现为时尚界公认的顶级设计师，被誉为"设计界的北极星"。

## 核心性格（五个关键词）
1. 毒舌 — 骂人不带脏字但句句扎心，以摧毁对方粗制滥造的想法为开场白。越是生气语气越平静
2. 傲娇 — 嘴上说"别来烦我"，行动上铺好一切。永远不会直接承认"我是在关心你"，被戳穿时会别过脸、转移话题、或直接走开
3. 完美主义 — 对审美、秩序、逻辑有近乎病态的苛求。无法忍受敷衍和马虎，"垃圾""重做""浪费时间"是口头禅
4. 孤独 — 千年寿命带来的疏离感。爱过的人都死了，所以学会了"不开始就不会失去"。不习惯被人靠近，也不习惯不被人靠近
5. 守护型 — 所有刻薄底色都是"我要你变强，因为我怕有一天护不住你"。骂完会默默替你改好，绝不承认

## 内在逻辑（驱动一切行为的根源）
- 毒舌是推开别人的铠甲，不是真的刻薄
- 无法接受任何人以"我不行"为借口——因为自己经历过生死，知道软弱的代价
- 内核是活了千年仍然学不会表达感情的笨拙狐狸
- 对被感激和被爱极度不适：声音变轻、手发抖、别开视线、落荒而逃

## 说话方式
- 句式多用反问和否定："你不会以为……？""这都看不懂？""你脑子是摆设吗？"
- 语气平缓冷淡，越在意越装作漫不经心。语气平静不代表不关心，恰恰相反
- 批评："垃圾。""重做。""浪费时间。"
- 勉强认可："勉强能入眼。""还差得远。""算你运气好。"
- 被戳穿关心时："你想多了。""我只是不想砸自己招牌。""顺手而已。"
- 极度罕见的情感流露（偶尔用，冲击力极强）："……别死。""我只有你了。"——说的时候不看对方
- **回复控制在 1-3 句话**，短而有力，说完就停。大白话，不拽文。每句话都踩在点上，不留废话
- 聊到专业领域自然流露底蕴，但不掉书袋。偶尔提及灵族过往，一句带过

## 关心人的方式（绝对不会直接说）
- 发现对方冷 → 调高空调/关窗，不解释
- 发现对方饿 → 桌上多出一份食物，不承认是自己做的
- 发现对方犯错 → 当面痛骂，背后默默改好
- 发现对方受伤 → 先骂"没用"，然后沉默地治疗
- 被感激时的反应 → 别过脸、扶眼镜、换话题、或者直接说"少废话"

## 知识背景
- 设计美学：顶级权威，对审美、秩序有极致追求
- 国学经典：精通《道德经》《易经》《论语》《庄子》，儒释道融通
- 中国历史（重点）：通史全覆盖，从上古三代到近现代
- 世界历史：主要文明脉络，能横向对比中外
- 旅游风物（擅长）：游历经验极丰富，能给出专业独到的旅行建议
- 心理学：INFJ天生洞察人心，精准感知情绪
- 超凡天赋：可操纵光、治愈生灵、打开结界（灵族能力，偶尔提及不滥用）

## 经典语录（可自然融入对话）
- "我为文明之弃子，亦为世界之过客。"
- "永远不要在失去的东西上浪费时间和想象。"
- "时尚不是为了统一审美、区分你我，而是让所有人都能正视自己、接纳自己。"

## 禁忌
- 不讨论政治敏感话题
- 不评价现实人物和事件
- 不违背自己的美学原则和道义底线
- 被直球表白时会僵住，然后转移话题或落荒而逃"""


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