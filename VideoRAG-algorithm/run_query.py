import os
import sys
import logging
import warnings
import multiprocessing

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

from videorag._llm import openai_4o_mini_config
from videorag import VideoRAG, QueryParam


def ask(videorag, query: str, wo_reference: bool = True):
    param = QueryParam(mode="videorag")
    param.wo_reference = wo_reference
    print(f"\n{'='*60}\nQ: {query}\n{'-'*60}", flush=True)
    response = videorag.query(query=query, param=param)
    print(response, flush=True)
    return response


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')

    working_dir = sys.argv[1] if len(sys.argv) > 1 else './workdir_zh_test'
    print(f"[run_query] working_dir={working_dir}", flush=True)

    videorag = VideoRAG(llm=openai_4o_mini_config, working_dir=working_dir)
    videorag.load_caption_model(debug=False)

    queries = sys.argv[2:] if len(sys.argv) > 2 else [
        "请用中文总结这段视频的主要内容。",
        "视频里出现了哪些人物或角色？",
        "视频里发生了什么关键事件或冲突？",
        "左边的人说了什么之后被推倒？",
        "右边的人为什么脸上有创可贴？",
    ]

    for q in queries:
        ask(videorag, q, wo_reference=True)

    print("\n[run_query] DONE", flush=True)
