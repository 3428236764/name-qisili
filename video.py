from voxcpm import VoxCPM  # 从 voxcpm 库导入 VoxCPM 模型类
import soundfile as sf      # 导入 soundfile，用于读写音频文件

# 从预训练模型加载 VoxCPM2，用于生成语音
model = VoxCPM.from_pretrained(
  "openbmb/VoxCPM2",
  load_denoiser=False,
)

# 使用模型生成示例语音，文本中包含音色描述
wav = model.generate(
    text="(一位年轻女性，声音温柔甜美)电子科技协会牛逼",
    cfg_value=2.0,
    inference_timesteps=10,
)
# 将生成结果保存为 demo.wav，采样率从模型中获取
sf.write("demo.wav", wav, model.tts_model.sample_rate)
print("saved: demo.wav")