import os
import logging
import warnings
import multiprocessing
import sys

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

from videorag._llm import openai_4o_mini_config
from videorag import VideoRAG, QueryParam


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')

    video_paths = [
        './test_videos/b26bf3de7079d4e8859d64576af611d5.mp4',
    ]
    working_dir = os.environ.get('VIDEORAG_WORKDIR', './workdir_zh_test')

    print(f"[run_insert] video_paths={video_paths}", flush=True)
    print(f"[run_insert] working_dir={working_dir}", flush=True)
    print(f"[run_insert] whisper_model={os.environ.get('VIDEORAG_WHISPER_MODEL')}", flush=True)
    print(f"[run_insert] whisper_language={os.environ.get('VIDEORAG_WHISPER_LANGUAGE')}", flush=True)

    videorag = VideoRAG(llm=openai_4o_mini_config, working_dir=working_dir)
    videorag.insert_video(video_path_list=video_paths)
    print("[run_insert] DONE", flush=True)
