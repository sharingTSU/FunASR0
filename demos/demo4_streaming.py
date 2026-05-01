#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Demo 4: Speech Recognition (Streaming)
流式语音识别，支持实时处理音频片段。

特点：
- 低延迟实时转录
- 支持配置不同的延迟参数
- 使用 chunk 机制处理流式音频

配置说明：
- chunk_size = [0, 10, 5] 表示 600ms 延迟
  - 0: 保留参数
  - 10: 实时显示粒度 = 10 * 60ms = 600ms
  - 5: 前瞻信息 = 5 * 60ms = 300ms
- chunk_size = [0, 8, 4] 表示 480ms 延迟 (更低延迟)
"""

import torch
import os
import sys
import soundfile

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
    print("FunASR Demo 4: Speech Recognition (Streaming)")
    print("=" * 60)
    
    apply_compat_patch()
    
    from funasr import AutoModel
    
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")
    
    chunk_size = [0, 10, 5]
    encoder_chunk_look_back = 4
    decoder_chunk_look_back = 1
    
    print(f"\n[INFO] Streaming configuration:")
    print(f"       chunk_size = {chunk_size}")
    print(f"       - Real-time granularity: {chunk_size[1]} * 60ms = {chunk_size[1] * 60}ms")
    print(f"       - Look-ahead: {chunk_size[2]} * 60ms = {chunk_size[2] * 60}ms")
    print(f"       - Total latency: {chunk_size[1] * 60}ms")
    print(f"       encoder_chunk_look_back = {encoder_chunk_look_back}")
    print(f"       decoder_chunk_look_back = {decoder_chunk_look_back}")
    
    print("\n[INFO] Loading Paraformer streaming model...")
    print("[INFO] Model: paraformer-zh-streaming")
    print("[INFO] This may take a while on first run as models are downloaded...")
    
    model = AutoModel(
        model="paraformer-zh-streaming",
        device=device,
    )
    
    wav_file = os.path.join(model.model_path, "example/asr_example.wav")
    print(f"\n[INFO] Test audio file: {wav_file}")
    
    if not os.path.exists(wav_file):
        print(f"[WARNING] Test audio file not found: {wav_file}")
        print("[INFO] Demo will show streaming simulation code structure.")
        print("""
# Streaming recognition workflow:
# 1. Load audio and split into chunks
# 2. Process each chunk sequentially
# 3. Maintain cache between chunks

# Example code:
speech, sample_rate = soundfile.read(wav_file)
chunk_stride = chunk_size[1] * 960  # 600ms per chunk

cache = {}
total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)

for i in range(total_chunk_num):
    speech_chunk = speech[i * chunk_stride : (i + 1) * chunk_stride]
    is_final = i == total_chunk_num - 1
    res = model.generate(
        input=speech_chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=chunk_size,
        encoder_chunk_look_back=encoder_chunk_look_back,
        decoder_chunk_look_back=decoder_chunk_look_back,
    )
    print(res)
""")
        print("\n[INFO] For offline file transcription using streaming model:")
        print("       You can also use the non-streaming approach:")
        print("""
res = model.generate(
    input=wav_file,
    chunk_size=chunk_size,
    encoder_chunk_look_back=encoder_chunk_look_back,
    decoder_chunk_look_back=decoder_chunk_look_back,
)
print(res)
""")
        return
    
    print("\n" + "-" * 60)
    print("[INFO] Method 1: Offline file transcription with streaming model")
    print("-" * 60)
    
    res_offline = model.generate(
        input=wav_file,
        chunk_size=chunk_size,
        encoder_chunk_look_back=encoder_chunk_look_back,
        decoder_chunk_look_back=decoder_chunk_look_back,
    )
    print(f"\n[RESULT] Offline transcription:")
    for i, item in enumerate(res_offline):
        print(f"  [{i}] {item.get('text', 'N/A')}")
    
    print("\n" + "-" * 60)
    print("[INFO] Method 2: Simulated streaming (chunk-by-chunk)")
    print("-" * 60)
    
    speech, sample_rate = soundfile.read(wav_file)
    print(f"[INFO] Audio info: {len(speech)} samples, {sample_rate}Hz")
    
    chunk_stride = chunk_size[1] * 960
    print(f"[INFO] Chunk stride: {chunk_stride} samples ({chunk_size[1] * 60}ms)")
    
    total_chunk_num = int((len(speech) - 1) / chunk_stride + 1)
    print(f"[INFO] Total chunks: {total_chunk_num}")
    
    cache = {}
    all_results = []
    
    for i in range(total_chunk_num):
        speech_chunk = speech[i * chunk_stride : (i + 1) * chunk_stride]
        is_final = i == total_chunk_num - 1
        
        res = model.generate(
            input=speech_chunk,
            cache=cache,
            is_final=is_final,
            chunk_size=chunk_size,
            encoder_chunk_look_back=encoder_chunk_look_back,
            decoder_chunk_look_back=decoder_chunk_look_back,
        )
        
        if res and len(res) > 0:
            text = res[0].get('text', '')
            if text:
                all_results.append(text)
                print(f"  [Chunk {i+1}/{total_chunk_num}] {text}")
    
    print(f"\n[RESULT] Full streaming transcription:")
    print(f"         {' '.join(all_results)}")
    
    print("\n" + "=" * 60)
    print("Streaming Configuration Options:")
    print("=" * 60)
    print("""
1. Lower latency (480ms):
   chunk_size = [0, 8, 4]
   - Real-time: 480ms
   - Look-ahead: 240ms

2. Standard latency (600ms):
   chunk_size = [0, 10, 5]
   - Real-time: 600ms
   - Look-ahead: 300ms

3. Key parameters:
   - encoder_chunk_look_back: Number of chunks to lookback for encoder self-attention
   - decoder_chunk_look_back: Number of encoder chunks to lookback for decoder cross-attention
""")
    
    print("\n" + "=" * 60)
    print("Demo 4 completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
