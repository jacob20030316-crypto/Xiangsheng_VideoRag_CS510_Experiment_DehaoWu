import os
import torch
import logging
from tqdm import tqdm
from faster_whisper import WhisperModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def speech_to_text(video_name, working_dir, segment_index2name, audio_output_format):
    whisper_model_path = os.environ.get("VIDEORAG_WHISPER_MODEL", "./faster-distil-whisper-large-v3")
    whisper_language = os.environ.get("VIDEORAG_WHISPER_LANGUAGE", None)
    whisper_initial_prompt = os.environ.get("VIDEORAG_WHISPER_INITIAL_PROMPT", None)
    model = WhisperModel(whisper_model_path)
    model.logger.setLevel(logging.WARNING)

    cache_path = os.path.join(working_dir, '_cache', video_name)

    transcribe_kwargs = {}
    if whisper_language:
        transcribe_kwargs["language"] = whisper_language
    if whisper_initial_prompt:
        transcribe_kwargs["initial_prompt"] = whisper_initial_prompt

    transcripts = {}
    for index in tqdm(segment_index2name, desc=f"Speech Recognition {video_name}"):
        segment_name = segment_index2name[index]
        audio_file = os.path.join(cache_path, f"{segment_name}.{audio_output_format}")

        # if the audio file does not exist, skip it
        if not os.path.exists(audio_file):
            transcripts[index] = ""
            continue

        segments, info = model.transcribe(audio_file, **transcribe_kwargs)
        result = ""
        for segment in segments:
            result += "[%.2fs -> %.2fs] %s\n" % (segment.start, segment.end, segment.text)
        transcripts[index] = result
    
    return transcripts