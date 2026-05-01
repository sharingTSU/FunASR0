#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Demo 2: SenseVoice
SenseVoiceSmall 是一个多功能语音理解模型，支持：
- ASR (自动语音识别)
- LID (语言识别)
- SER (情感识别)
- AED (事件检测)
支持语言: 中文、粤语、英文、日文、韩文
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
    print("FunASR Demo 2: SenseVoice")
    print("=" * 60)
    
    apply_compat_patch()
    
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    
    model_dir = "iic/SenseVoiceSmall"
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")
    
    print("\n[INFO] Loading SenseVoice model...")
    print(f"[INFO] Model: {model_dir}")
    print(f"[INFO] This may take a while on first run as models are downloaded...")
    
    model = AutoModel(
        model=model_dir,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device=device,
    )
    
    test_cases = [
        ("English", f"{model.model_path}/example/en.mp3", "en"),
        ("Chinese", f"{model.model_path}/example/zh.mp3", "zh"),
        ("Cantonese", f"{model.model_path}/example/yue.mp3", "yue"),
        ("Japanese", f"{model.model_path}/example/ja.mp3", "ja"),
        ("Korean", f"{model.model_path}/example/ko.mp3", "ko"),
    ]
    
    for lang_name, wav_path, lang_code in test_cases:
        print("\n" + "-" * 60)
        print(f"[INFO] Testing {lang_name}...")
        print(f"[INFO] Audio file: {wav_path}")
        print("-" * 60)
        
        if not os.path.exists(wav_path):
            print(f"[WARNING] Test audio file not found: {wav_path}")
            continue
        
        res = model.generate(
            input=wav_path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        
        text = rich_transcription_postprocess(res[0]["text"])
        print(f"\n[RESULT] {lang_name} recognition:")
        print(f"         {text}")
        
        res_with_ts = model.generate(
            input=wav_path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
            output_timestamp=True,
        )
        print(f"\n[INFO] With timestamp: {res_with_ts[0].get('timestamp', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("Demo 2 completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
