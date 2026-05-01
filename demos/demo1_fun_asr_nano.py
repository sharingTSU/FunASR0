#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Demo 1: Fun-ASR-Nano
Fun-ASR-Nano-2512 是一个支持31种语言的端到端语音识别大模型。
支持低延迟实时转录，覆盖中文、英文、日文等多种语言和方言。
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
    print("FunASR Demo 1: Fun-ASR-Nano")
    print("=" * 60)
    
    apply_compat_patch()
    
    from funasr import AutoModel
    
    model_dir = "FunAudioLLM/Fun-ASR-Nano-2512"
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")
    
    print("\n[INFO] Loading Fun-ASR-Nano model...")
    print(f"[INFO] Model: {model_dir}")
    print(f"[INFO] This may take a while on first run as models are downloaded...")
    
    model = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        device=device,
        hub="ms",
    )
    
    wav_path = f"{model.model_path}/example/zh.mp3"
    print(f"\n[INFO] Using test audio: {wav_path}")
    
    if not os.path.exists(wav_path):
        print(f"[WARNING] Test audio file not found: {wav_path}")
        print("[INFO] You can provide your own audio file path.")
        wav_path = input("Please enter audio file path (or press Enter to skip): ").strip()
        if not wav_path:
            print("[INFO] Skipping actual inference due to missing audio file.")
            print("[INFO] Demo code structure is shown below:")
            print("""
# Example usage:
res = model.generate(
    input=[wav_path],
    cache={},
    batch_size=1,
    hotwords=["开放时间"],
    language="中文",
    itn=True,
)
text = res[0]["text"]
print(text)
""")
            return
    
    print("\n" + "-" * 60)
    print("[INFO] Running inference...")
    print("-" * 60)
    
    res = model.generate(
        input=[wav_path],
        cache={},
        batch_size=1,
        hotwords=["开放时间"],
        language="中文",
        itn=True,
    )
    
    text = res[0]["text"]
    print(f"\n[RESULT] Recognized text:")
    print(f"         {text}")
    
    print("\n" + "=" * 60)
    print("Demo 1 completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
