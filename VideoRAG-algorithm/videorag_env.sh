#!/usr/bin/env bash
# Source this file (not execute) before running VideoRAG:
#   source videorag_env.sh
#
# Sets up:
#   - conda env activation
#   - LD_LIBRARY_PATH -> torch-bundled cuDNN 8 + cuBLAS 12 (required by CTranslate2/faster-whisper)
#   - Chinese Whisper overrides (VIDEORAG_WHISPER_MODEL / VIDEORAG_WHISPER_LANGUAGE)
#     Reads by the patched videorag/_videoutil/asr.py.

source /home/dehaowu2/miniconda3/etc/profile.d/conda.sh
conda activate videorag

ENV_SITE="/home/dehaowu2/miniconda3/envs/videorag/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="${ENV_SITE}/nvidia/cudnn/lib:${ENV_SITE}/nvidia/cublas/lib:${LD_LIBRARY_PATH}"

# Chinese extension: use multilingual faster-whisper-large-v3 and force zh decoding.
# Unset (or export '') these to revert to English Distil-Whisper.
export VIDEORAG_WHISPER_MODEL="./faster-whisper-large-v3"
export VIDEORAG_WHISPER_LANGUAGE="zh"

# Whisper initial_prompt: originally intended to bias the decoder toward common
# Chinese everyday vocabulary (e.g. 创可贴, 游行) over acoustic near-homophones.
# ROLLED BACK — see notebook Section 5.4 for the failure analysis. The plumbing
# is kept in asr.py so the hint can still be opted in for future experiments
# (e.g. with a domain-tuned hotword list), but the default is disabled.
# export VIDEORAG_WHISPER_INITIAL_PROMPT="以下是一段中文现场对话，包含口语化表达、日常生活词汇和网络流行语。"

# MiniCPM-V caption language. Default in code is "English"; overriding to
# Chinese keeps captions, transcripts, and KG entity names in one language,
# which matters for multilingual retrieval and for cn-named entity extraction.
export VIDEORAG_CAPTION_LANGUAGE="Chinese"

# Local secrets (.env.local is gitignored; holds OPENAI_API_KEY etc.)
if [ -f "$(dirname "${BASH_SOURCE[0]}")/.env.local" ]; then
    source "$(dirname "${BASH_SOURCE[0]}")/.env.local"
fi
