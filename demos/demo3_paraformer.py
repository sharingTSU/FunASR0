#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Demo 3: Paraformer
Paraformer 是一个非自回归端到端语音识别模型。
特点：
- 高准确率、高效率
- 支持 VAD (语音活动检测)
- 支持标点恢复
- 支持说话人分离 (可选)
"""

import torch
import os
import sys

def apply_compat_patch():
    """
    Apply Python 3.12 compatibility patch for distutils.version.
    This must be called before importing funasr.
    """
    if sys.version_info >= (3, 12):
        try:
            from funasr.utils._compat import apply_distutils_compat_patch
            apply_distutils_compat_patch()
            print("[INFO] Applied Python 3.12 compatibility patch for distutils.version")
        except ImportError:
            print("[WARNING] Could not apply compatibility patch. "
                  "If you encounter 'distutils.version' errors, "
                  "please ensure funasr/utils/_compat.py exists.")

def main():
    print("=" * 60)
    print("FunASR Demo 3: Paraformer")
    print("=" * 60)
    
    apply_compat_patch()
    
    from funasr import AutoModel
    
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")
    
    print("\n[INFO] Loading Paraformer model with VAD and Punctuation...")
    print("[INFO] Model: paraformer-zh (alias for full pipeline)")
    print("[INFO] This may take a while on first run as models are downloaded...")
    
    model = AutoModel(
        model="paraformer-zh",
        vad_model="fsmn-vad",
        punc_model="ct-punc",
        device=device,
    )
    
    test_audios = [
        ("Online test audio (Chinese)", 
         "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav"),
        ("Model example audio", 
         f"{model.model_path}/example/asr_example.wav"),
    ]
    
    for name, audio_input in test_audios:
        print("\n" + "-" * 60)
        print(f"[INFO] Testing: {name}")
        print(f"[INFO] Input: {audio_input}")
        print("-" * 60)
        
        if audio_input.startswith("http"):
            print("[INFO] Using online audio URL...")
        elif not os.path.exists(audio_input):
            print(f"[WARNING] Audio file not found: {audio_input}")
            continue
        
        res = model.generate(
            input=audio_input,
            cache={},
            batch_size_s=300,
        )
        
        print(f"\n[RESULT] Full response:")
        for i, item in enumerate(res):
            print(f"\n  [{i}] key: {item.get('key', 'N/A')}")
            print(f"      text: {item.get('text', 'N/A')}")
            if 'timestamp' in item:
                print(f"      timestamp: {item.get('timestamp', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("Paraformer Features:")
    print("=" * 60)
    print("""
1. VAD (Voice Activity Detection):
   - 使用 vad_model="fsmn-vad" 启用
   - 自动分割长音频

2. Punctuation Restoration:
   - 使用 punc_model="ct-punc" 启用
   - 自动添加标点符号

3. Speaker Diarization (可选):
   - 使用 spk_model="cam++" 启用
   - 自动分离不同说话人

4. Hotword Customization:
   - 使用 hotword='魔搭' 参数
   - 提高特定词汇识别率
""")
    
    print("\n" + "=" * 60)
    print("Demo 3 completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
