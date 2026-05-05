from __future__ import annotations

from flask import Flask, request, jsonify, send_file, send_from_directory
import os
import json
from datetime import datetime
import re
import threading
import sys

try:
    from flask_cors import CORS
except Exception:  # pragma: no cover
    CORS = None

# ffmpeg：不要硬编码到开发机路径。
# 如需指定 ffmpeg，可在启动前设置环境变量：FFMPEG_BIN 指向包含 ffmpeg.exe 的目录。
ffmpeg_bin = (os.environ.get('FFMPEG_BIN') or '').strip()
if ffmpeg_bin:
    os.environ['PATH'] = ffmpeg_bin + os.pathsep + os.environ.get('PATH', '')

app = Flask(__name__)
if CORS is not None:
    CORS(app)
else:
    # 简易 CORS（避免因为未安装 flask-cors 导致服务无法启动）
    @app.after_request
    def _add_cors_headers(resp):
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        return resp

# 路径策略：
# - 开发环境：python_server/ 作为数据目录，dist/ 在项目根目录
# - 打包环境（PyInstaller frozen）：exe 同目录作为数据目录，dist/ 与 models_cache/ 放在 exe 同目录
if getattr(sys, 'frozen', False):
    DATA_DIR = os.path.dirname(sys.executable)
    APP_ROOT = DATA_DIR
else:
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
    APP_ROOT = os.path.abspath(os.path.join(DATA_DIR, '..'))

BASE_DIR = DATA_DIR
UPLOAD_FOLDER = os.path.join(DATA_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(DATA_DIR, 'outputs')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 运行模式：
# - demo: 不加载/不下载任何大模型，接口可用并返回占位图（便于”启动即用”）
# - full: 加载 Whisper + Stable Diffusion，走真实语音识别与图片生成（需要大模型与较高算力）
# 注意：默认改为 full 模式，如需 demo 模式请设置环境变量 AI_MODE=demo
AI_MODE = (os.environ.get('AI_MODE', 'full').strip().lower() or 'full')
DEMO_MODE = AI_MODE != 'full'

# full 模式下是否强制离线（只使用本地缓存模型，不允许下载）
OFFLINE_MODE = (os.environ.get('OFFLINE_MODE') or '0').strip() in ('1', 'true', 'True', 'YES', 'yes')
if OFFLINE_MODE:
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

# 若存在前端 build 产物（dist/），直接由 Flask 托管（用于 exe/离线发行）
FRONTEND_DIST_DIR = os.path.abspath(os.path.join(APP_ROOT, 'dist'))

# 全局变量存储模型状态
whisper_model = None
sd_pipeline = None
models_loaded = False

# 生成参数（优化速度，CPU友好）
DEFAULT_NUM_INFERENCE_STEPS = 20    # 减少步数：40->20 (提速50%)
DEFAULT_GUIDANCE_SCALE = 5.0        # 降低引导：7.5->5.0 (提速+减少伪影)
DEFAULT_HEIGHT = 384                # 减小尺寸：512->384 (减少75%计算量)
DEFAULT_WIDTH = 384

# 一组通用负向提示词，减少糊、畸形、低清
DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, lowres, blurry, jpeg artifacts, watermark, text, logo, "
    "bad anatomy, bad hands, deformed, disfigured, extra fingers, missing fingers, "
    "cropped, out of frame"
)

# 翻译器（懒加载；仅在检测到中文提示词时初始化）
_translator = None
_translator_lock = threading.Lock()


def _looks_like_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _get_zh_en_translator():
    """Lazy init a small zh->en translator using transformers.

    If model download is unavailable, returns None and we fall back.
    """
    global _translator
    if _translator is not None:
        return _translator
    with _translator_lock:
        if _translator is not None:
            return _translator
        try:
            from transformers import pipeline

            # 较常用的离线翻译模型（首次会下载权重）
            _translator = pipeline(
                "translation_zh_to_en",
                model="Helsinki-NLP/opus-mt-zh-en",
            )
            return _translator
        except Exception:
            return None


def _normalize_prompt(prompt: str) -> tuple[str, str]:
    """Return (positive_prompt, negative_prompt).

    Strategy:
    - If prompt contains Chinese, try translate to English for SD1.5.
    - Append a light quality suffix.
    - Always apply a default negative prompt.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        prompt = "a beautiful landscape"

    translated = None
    # demo 模式下不触发任何模型下载（包括翻译模型），直接使用原提示词
    if (not DEMO_MODE) and _looks_like_chinese(prompt):
        translator = _get_zh_en_translator()
        if translator is not None:
            try:
                out = translator(prompt, max_length=128)
                if isinstance(out, list) and out and "translation_text" in out[0]:
                    translated = (out[0]["translation_text"] or "").strip()
            except Exception:
                translated = None

    base = translated if translated else prompt

    # 轻量的“提质”后缀（不要太夸张，避免跑偏）
    positive = f"{base}, high quality, detailed, sharp focus"
    negative = DEFAULT_NEGATIVE_PROMPT
    return positive, negative


def _is_ready() -> bool:
    # 前端用 models_loaded 来决定按钮可用，这里 demo 也视为“已就绪”
    return models_loaded or DEMO_MODE


def _demo_extract_audio_features(audio_path: str):
    """轻量音频特征提取（仅使用标准库 + numpy）。

    返回 dict：duration / dominant_freq / rms
    """
    try:
        import wave
        import numpy as np

        with wave.open(audio_path, 'rb') as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth != 2:
            return None

        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        duration = float(len(data)) / float(sr) if sr else 0.0
        if len(data) < 512 or sr <= 0:
            return {
                'duration': duration,
                'dominant_freq': 0.0,
                'rms': float(np.sqrt(np.mean(np.square(data)))) if len(data) else 0.0,
                'sample_rate': sr,
            }

        # 主频（粗略）
        window = np.hanning(len(data))
        spec = np.fft.rfft(data * window)
        mag = np.abs(spec)
        freqs = np.fft.rfftfreq(len(data), d=1.0 / sr)
        idx = int(np.argmax(mag[1:])) + 1 if len(mag) > 1 else 0
        dominant = float(freqs[idx]) if idx < len(freqs) else 0.0
        rms = float(np.sqrt(np.mean(np.square(data))))

        return {
            'duration': duration,
            'dominant_freq': dominant,
            'rms': rms,
            'sample_rate': sr,
        }
    except Exception:
        return None


def _demo_guess_animal(features) -> str | None:
    if not features:
        return None
    dominant = float(features.get('dominant_freq') or 0.0)
    duration = float(features.get('duration') or 0.0)
    rms = float(features.get('rms') or 0.0)

    # 很粗的规则：只是为了 demo 可用，不追求准确率
    if rms < 0.01:
        return None
    if 800 <= dominant <= 2200 and duration <= 6.0:
        return 'cat'
    if 120 <= dominant <= 800 and duration >= 0.8:
        return 'dog'
    if dominant >= 2000 and duration <= 4.0:
        return 'bird'
    return None


def _demo_make_image(prompt_text: str, animal: str | None, out_path: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img = Image.new('RGB', (DEFAULT_WIDTH, DEFAULT_HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 简单配色
    header = 'DEMO MODE (no models)'
    if animal == 'cat':
        color = (255, 140, 0)
        label = 'CAT'
    elif animal == 'dog':
        color = (30, 144, 255)
        label = 'DOG'
    elif animal == 'bird':
        color = (50, 205, 50)
        label = 'BIRD'
    else:
        color = (120, 120, 120)
        label = 'UNKNOWN'

    # 字体
    try:
        font_big = ImageFont.truetype('arial.ttf', 48)
        font_mid = ImageFont.truetype('arial.ttf', 20)
    except Exception:
        font_big = ImageFont.load_default()
        font_mid = ImageFont.load_default()

    # 顶部条
    draw.rectangle([0, 0, DEFAULT_WIDTH, 78], fill=(245, 245, 245))
    draw.text((16, 12), header, fill=(60, 60, 60), font=font_mid)
    draw.text((16, 34), f'Guess: {label}', fill=color, font=font_mid)

    # 中心标签
    draw.text((16, 110), label, fill=color, font=font_big)

    # 提示词（换行）
    text = (prompt_text or '').strip() or '(empty prompt)'
    max_chars = 44
    lines = [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
    y = 190
    for line in lines[:10]:
        draw.text((16, y), line, fill=(30, 30, 30), font=font_mid)
        y += 26

    img.save(out_path)

def load_models():
    """延迟加载AI模型 - 支持本地缓存"""
    global whisper_model, sd_pipeline, models_loaded

    if DEMO_MODE:
        # demo 模式永远不加载大模型
        return False

    if models_loaded:
        return True

    try:
        # 设置本地模型缓存目录（开发：python_server/models_cache；打包：exe同目录/models_cache）
        models_cache_dir = os.path.join(BASE_DIR, 'models_cache')
        os.makedirs(models_cache_dir, exist_ok=True)

        whisper_cache = os.path.join(models_cache_dir, 'whisper')
        sd_cache = os.path.join(models_cache_dir, 'stable-diffusion')
        os.makedirs(whisper_cache, exist_ok=True)
        os.makedirs(sd_cache, exist_ok=True)

        print("正在加载Whisper模型...")
        print(f"模型缓存目录: {whisper_cache}")
        import whisper

        # OFFLINE_MODE=1：必须已存在本地模型文件
        if OFFLINE_MODE:
            base_pt = os.path.join(whisper_cache, 'base.pt')
            if not os.path.exists(base_pt):
                raise RuntimeError(f"OFFLINE_MODE=1 但未找到 Whisper 模型文件: {base_pt}")

        whisper_model = whisper.load_model("base", download_root=whisper_cache)
        print("Whisper模型加载完成(已缓存到本地)")

        print("正在加载Stable Diffusion模型...")
        print(f"模型缓存目录: {sd_cache}")
        from diffusers import StableDiffusionPipeline
        from diffusers import EulerAncestralDiscreteScheduler
        import torch

        # 从本地缓存加载；OFFLINE_MODE=1 时不允许下载
        sd_pipeline = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            cache_dir=sd_cache,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            local_files_only=OFFLINE_MODE
        )

        # 使用更常见的 Euler A 采样器，通常比默认更“稳”一些
        try:
            sd_pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(sd_pipeline.scheduler.config)
        except Exception:
            pass

        # 内存优化（不影响输出质量，提升稳定性/降低爆内存概率）
        try:
            sd_pipeline.enable_attention_slicing()
        except Exception:
            pass
        try:
            sd_pipeline.enable_vae_slicing()
        except Exception:
            pass

        if torch.cuda.is_available():
            sd_pipeline = sd_pipeline.to("cuda")
            # 若用户安装了 xformers，可进一步加速
            try:
                sd_pipeline.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
            print("使用GPU加速")
        else:
            print("使用CPU运行(较慢)")

        models_loaded = True
        print("=" * 50)
        print("所有模型加载完成并已缓存到本地!")
        print(f"Whisper缓存: {whisper_cache}")
        print(f"Stable Diffusion缓存: {sd_cache}")
        print("下次启动将直接从本地加载,无需重新下载")
        print("=" * 50)
        return True

    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def analyze_audio_features(audio_path):
    """分析音频特征以检测动物声音"""
    try:
        import numpy as np
        import wave

        with wave.open(audio_path, 'rb') as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth != 2 or sr <= 0:
            return None

        audio_data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            audio_data = audio_data.reshape(-1, n_channels).mean(axis=1)

        duration = float(len(audio_data)) / float(sr) if sr else 0.0

        # 简单频谱（粗略 dominant + variability）
        if len(audio_data) < 1024:
            dominant_freq = 0.0
            variability = 0.0
        else:
            window = np.hanning(len(audio_data))
            spec = np.fft.rfft(audio_data * window)
            power = np.abs(spec)
            freqs = np.fft.rfftfreq(len(audio_data), d=1.0 / sr)
            idx = int(np.argmax(power[1:])) + 1 if len(power) > 1 else 0
            dominant_freq = float(freqs[idx]) if idx < len(freqs) else 0.0
            spectral_changes = np.diff(power)
            variability = float(np.std(spectral_changes)) if len(spectral_changes) else 0.0

        # 计算响度
        rms = float(np.sqrt(np.mean(np.square(audio_data)))) if len(audio_data) else 0.0

        return {
            'duration': duration,
            'dominant_freq': dominant_freq,
            'rms': rms,
            'variability': variability,
            'sample_rate': sr
        }
    except Exception as e:
        print(f"音频分析失败: {str(e)}")
        return None

def classify_animal_sound(features, whisper_text):
    """根据音频特征和Whisper文本分类动物"""
    if not features:
        return None

    animal_info = {
        'type': None,
        'color': None,
        'action': None,
        'confidence': 0
    }

    dominant_freq = features.get('dominant_freq', 0)
    variability = features.get('variability', 0)
    duration = features.get('duration', 0)
    rms = features.get('rms', 0)

    # 猫叫声特征: 频率800-2000Hz, 持续时间0.5-2秒, 高可变性
    if 800 < dominant_freq < 2000 and variability > 0.1 and 0.5 < duration < 5:
        animal_info['type'] = 'cat'
        animal_info['action'] = 'meowing'
        animal_info['confidence'] = 0.7

        # 检查文本中的颜色词
        if '橘' in whisper_text or 'orange' in whisper_text.lower():
            animal_info['color'] = 'orange'
        elif '黑' in whisper_text or 'black' in whisper_text.lower():
            animal_info['color'] = 'black'
        elif '白' in whisper_text or 'white' in whisper_text.lower():
            animal_info['color'] = 'white'
        else:
            animal_info['color'] = 'tabby'

    # 狗叫声特征: 频率500-1500Hz, 较低可变性
    elif 500 < dominant_freq < 1500 and variability < 0.1 and duration > 1:
        animal_info['type'] = 'dog'
        animal_info['action'] = 'barking'
        animal_info['confidence'] = 0.6

    # 鸟叫声特征: 频率2000-8000Hz, 高频
    elif dominant_freq > 2000 and duration < 3:
        animal_info['type'] = 'bird'
        animal_info['action'] = 'singing'
        animal_info['confidence'] = 0.5

    return animal_info if animal_info['type'] else None

def enhance_prompt(text, animal_info):
    """基于识别的文本和动物信息增强提示词"""
    if not text or text == "a beautiful landscape":
        # 如果Whisper没有识别到有用的文本,使用动物信息生成提示
        if animal_info and animal_info['type']:
            if animal_info['type'] == 'cat':
                color_desc = f"{animal_info['color']}" if animal_info['color'] else "fluffy"
                prompt = f"a {color_desc} cat {animal_info['action']}, close-up, detailed, professional photo"
            elif animal_info['type'] == 'dog':
                prompt = f"a dog {animal_info['action']}, happy, detailed, professional photo"
            elif animal_info['type'] == 'bird':
                prompt = f"a beautiful bird {animal_info['action']}, colorful feathers, detailed"
            else:
                prompt = text
        else:
            prompt = text
    else:
        # 如果有Whisper识别结果,检查是否需要增强
        prompt = text
        if animal_info and animal_info['type']:
            # 在原文本基础上添加更多细节
            if animal_info['type'] == 'cat':
                prompt = f"{text}, detailed cat, {animal_info['action']}"
            elif animal_info['type'] == 'dog':
                prompt = f"{text}, detailed dog, {animal_info['action']}"

    return prompt

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    import os
    current_ai_mode = (os.environ.get('AI_MODE', 'full').strip().lower() or 'full')
    current_demo_mode = current_ai_mode != 'full'
    return jsonify({
        'status': 'ok',
        'mode': 'demo' if current_demo_mode else 'full',
        'models_loaded': _is_ready(),
        'heavy_models_loaded': models_loaded,
        'message': '服务运行正常',
        'debug': {
            'ai_mode_env': os.environ.get('AI_MODE'),
            'ai_mode_parsed': current_ai_mode,
            'demo_mode': current_demo_mode,
            'version': 'v2'  # 添加版本标记
        }
    })

@app.route('/api/load-models', methods=['POST'])
def load_models_endpoint():
    """手动触发模型加载"""
    if DEMO_MODE:
        return jsonify({'success': True, 'message': 'DEMO模式：未加载任何大模型，服务已可用'})

    success = load_models()
    if success:
        return jsonify({'success': True, 'message': '模型加载成功'})
    return jsonify({'success': False, 'message': '模型加载失败'}), 500

@app.route('/api/speech-to-text', methods=['POST'])
def speech_to_text():
    """语音转文字接口"""
    if (not DEMO_MODE) and (not models_loaded):
        return jsonify({'error': '模型未加载,请先调用 /api/load-models'}), 503

    if 'audio' not in request.files:
        return jsonify({'error': '没有上传音频文件'}), 400

    audio_file = request.files['audio']
    audio_path = os.path.join(UPLOAD_FOLDER, f"{datetime.now().timestamp()}.wav")
    audio_file.save(audio_path)

    try:
        if DEMO_MODE:
            features = _demo_extract_audio_features(audio_path)
            animal = _demo_guess_animal(features)
            if animal == 'cat':
                text = '一只猫在叫'
            elif animal == 'dog':
                text = '一只狗在叫'
            elif animal == 'bird':
                text = '一只鸟在叫'
            else:
                text = '（demo）已收到音频'
            language = 'zh'
        else:
            result = whisper_model.transcribe(audio_path, language='zh')
            text = result['text'].strip()
            language = result.get('language', 'zh')

        os.remove(audio_path)

        return jsonify({
            'success': True,
            'text': text,
            'language': language
        })

    except Exception as e:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        return jsonify({'error': f'语音识别失败: {str(e)}'}), 500

@app.route('/api/text-to-image', methods=['POST'])
def text_to_image():
    """文字转图片接口"""
    if (not DEMO_MODE) and (not models_loaded):
        return jsonify({'error': '模型未加载,请先调用 /api/load-models'}), 503

    data = request.json
    prompt = data.get('prompt', '')

    if not prompt:
        return jsonify({'error': '没有提供文字描述'}), 400

    try:
        positive_prompt, negative_prompt = _normalize_prompt(prompt)

        if DEMO_MODE:
            filename = f"demo_{datetime.now().timestamp()}.png"
            output_path = os.path.join(OUTPUT_FOLDER, filename)
            _demo_make_image(positive_prompt, None, output_path)

            return jsonify({
                'success': True,
                'image_url': f'/api/image/{filename}',
                'prompt': prompt,
                'prompt_used': positive_prompt,
                'mode': 'demo'
            })

        import torch
        with torch.inference_mode():
            image = sd_pipeline(
                positive_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=DEFAULT_NUM_INFERENCE_STEPS,
                guidance_scale=DEFAULT_GUIDANCE_SCALE,
                height=DEFAULT_HEIGHT,
                width=DEFAULT_WIDTH,
            ).images[0]

        # 保存图片
        filename = f"generated_{datetime.now().timestamp()}.png"
        output_path = os.path.join(OUTPUT_FOLDER, filename)
        image.save(output_path)

        return jsonify({
            'success': True,
            'image_url': f'/api/image/{filename}',
            'prompt': prompt,
            'prompt_used': positive_prompt
        })
    except Exception as e:
        return jsonify({'error': f'图片生成失败: {str(e)}'}), 500

@app.route('/api/speech-to-image', methods=['POST'])
def speech_to_image():
    """语音直接转图片(完整流程)"""
    if (not DEMO_MODE) and (not models_loaded):
        return jsonify({'error': '模型未加载,请先调用 /api/load-models'}), 503

    if 'audio' not in request.files:
        return jsonify({'error': '没有上传音频文件'}), 400

    audio_file = request.files['audio']
    audio_path = os.path.join(UPLOAD_FOLDER, f"{datetime.now().timestamp()}.wav")
    audio_file.save(audio_path)

    try:
        if DEMO_MODE:
            features = _demo_extract_audio_features(audio_path)
            animal = _demo_guess_animal(features)
            if animal == 'cat':
                text = '一只猫在叫'
                prompt = 'a cute cat, close-up, detailed'
            elif animal == 'dog':
                text = '一只狗在叫'
                prompt = 'a cute dog, close-up, detailed'
            elif animal == 'bird':
                text = '一只鸟在叫'
                prompt = 'a beautiful bird, colorful feathers, detailed'
            else:
                text = '（demo）已收到音频'
                prompt = 'a simple illustration, high quality'

            positive_prompt, _negative_prompt = _normalize_prompt(prompt)

            filename = f"demo_{datetime.now().timestamp()}.png"
            output_path = os.path.join(OUTPUT_FOLDER, filename)
            _demo_make_image(positive_prompt, animal, output_path)

            if os.path.exists(audio_path):
                os.remove(audio_path)

            return jsonify({
                'success': True,
                'text': text,
                'enhanced_prompt': prompt,
                'animal_detected': animal,
                'image_url': f'/api/image/{filename}',
                'message': 'DEMO模式：未加载大模型，已返回占位图',
                'prompt_used': positive_prompt,
                'mode': 'demo'
            })

        # 验证音频文件
        file_size = os.path.getsize(audio_path)
        if file_size < 1000:  # 小于1KB可能是无效文件
            if os.path.exists(audio_path):
                os.remove(audio_path)
            return jsonify({'error': '音频文件无效或为空'}), 400

        # 步骤1: 分析音频特征(检测动物声音)
        audio_features = analyze_audio_features(audio_path)

        # 步骤2: 语音转文字 - 直接使用WAV文件
        result = whisper_model.transcribe(audio_path, language='zh', fp16=False)
        text = result['text'].strip()

        # 步骤3: 分类动物声音
        animal_info = classify_animal_sound(audio_features, text) if audio_features else None

        # 步骤4: 增强提示词
        if not text:
            text = "a beautiful landscape"

        prompt = enhance_prompt(text, animal_info)

        # 清理上传的文件
        if os.path.exists(audio_path):
            os.remove(audio_path)

        # 步骤5: 文字转图片（对中文提示词做翻译/提质处理）
        import torch

        positive_prompt, negative_prompt = _normalize_prompt(prompt)
        with torch.inference_mode():
            image = sd_pipeline(
                positive_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=DEFAULT_NUM_INFERENCE_STEPS,
                guidance_scale=DEFAULT_GUIDANCE_SCALE,
                height=DEFAULT_HEIGHT,
                width=DEFAULT_WIDTH,
            ).images[0]

        # 保存图片
        filename = f"generated_{datetime.now().timestamp()}.png"
        output_path = os.path.join(OUTPUT_FOLDER, filename)
        image.save(output_path)

        return jsonify({
            'success': True,
            'text': text,
            'enhanced_prompt': prompt,
            'animal_detected': animal_info['type'] if animal_info else None,
            'image_url': f'/api/image/{filename}',
            'message': '语音转图片成功',
            'prompt_used': positive_prompt
        })

    except Exception as e:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        return jsonify({'error': f'处理失败: {str(e)}'}), 500

@app.route('/api/image/<filename>', methods=['GET'])
def get_image(filename):
    """获取生成的图片"""
    image_path = os.path.join(OUTPUT_FOLDER, filename)
    if os.path.exists(image_path):
        return send_file(image_path, mimetype='image/png')
    return jsonify({'error': '图片不存在'}), 404


@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    """托管前端 build 产物（dist/），用于 exe/离线发行。

    - API 保留在 /api/*
    - 其他路径：静态资源优先，否则回退到 index.html（SPA）
    """
    if path.startswith('api'):
        return jsonify({'error': 'Not found'}), 404

    if not os.path.isdir(FRONTEND_DIST_DIR):
        return jsonify({
            'message': '前端未构建。请先在项目根目录运行 npm run build 生成 dist/。',
            'dist_dir': FRONTEND_DIST_DIR,
        }), 404

    if path and os.path.exists(os.path.join(FRONTEND_DIST_DIR, path)):
        return send_from_directory(FRONTEND_DIST_DIR, path)

    index_path = os.path.join(FRONTEND_DIST_DIR, 'index.html')
    if os.path.exists(index_path):
        return send_from_directory(FRONTEND_DIST_DIR, 'index.html')

    return jsonify({'error': 'dist/index.html 不存在'}), 404

if __name__ == '__main__':
    print("=" * 50)
    print("Python AI服务启动中...")
    print(f"AI_MODE 环境变量: {os.environ.get('AI_MODE', '未设置')}")
    print(f"实际模式: {'DEMO' if DEMO_MODE else 'FULL'}")
    print("=" * 50)
    if DEMO_MODE:
        print("\n当前模式: DEMO")
        print("- 不会下载/加载 Whisper 或 Stable Diffusion 大模型")
        print("- /api/health、/api/speech-to-image 可直接使用（返回占位图）")
        print("\n如需真实 AI 生成:")
        print("- Windows: 先执行  set AI_MODE=full  再运行 start.bat")
        print("- Linux/Mac: export AI_MODE=full && ./start.sh")
        print("- 然后调用 POST /api/load-models 加载模型")
    else:
        print("\n注意: 首次运行需要下载模型文件(约10GB)")
        print("- Whisper模型: ~150MB (base) 或 ~3GB (large)")
        print("- Stable Diffusion: ~4-7GB")
        print("\n建议:")
        print("1. 确保有足够的磁盘空间")
        print("2. 如果有NVIDIA GPU,安装CUDA以加速")
        print("3. 首次启动后调用 POST /api/load-models 加载模型")
    print("=" * 50)

    # Windows 下 debug reloader 可能导致双进程占端口，出现”能连上但无响应”的情况。
    # demo 模式默认关闭 reloader，并绑定到本机回环地址，确保启动即用。
    # 注意：debug 模式会导致代码重载，可能使用旧版本代码，因此始终禁用
    app.run(
        host='127.0.0.1',
        port=5001,
        debug=False,
        use_reloader=False,
        threaded=True,
    )
