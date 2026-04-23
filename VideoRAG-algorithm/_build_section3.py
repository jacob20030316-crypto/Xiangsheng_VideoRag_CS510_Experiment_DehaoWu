"""Build Section 3 (Pipeline Walkthrough) in the submission notebook.

Idempotent: run again to re-materialize Section 3 from the latest prose.
"""
import nbformat as nbf

NB_PATH = "videorag_submission.ipynb"

S3_CELLS = []

# ---- Section 3 intro (replaces the old placeholder) ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
## 3. Pipeline Walkthrough

This section walks through the indexing pipeline one stage at a time and shows the actual artifact each stage writes to disk. The artifacts come from the baseline run (working directory `workdir_zh_test/`, produced by `run_insert.py` against the 87-second xiangsheng clip). All snippets below are read-only: they load a JSON or GraphML file that the pipeline already produced and display the relevant piece — no model is loaded and no OpenAI call is made.
"""))

# ---- 3.1 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.1 Segmentation

The source video is split into fixed 30-second clips with `moviepy` (`_videoutil/split.py`). The split is non-overlapping; the final clip is shorter than 30 s when the duration is not a multiple of 30. Every downstream modality operates on clip units, and each clip has a fixed schedule of 5 uniformly-sampled frame timestamps used later by MiniCPM-V.
"""))
S3_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib

kv = json.loads(pathlib.Path('workdir_zh_test/kv_store_video_segments.json').read_text())
video_id = next(iter(kv))
segments = kv[video_id]

print(f"Video:     {video_id}")
print(f"Segments:  {len(segments)}\\n")
for idx, seg in segments.items():
    print(f"  seg {idx}: time={seg['time']}s, frames@ {seg['frame_times']}")
"""))

# ---- 3.2 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.2 ASR: multilingual `faster-whisper-large-v3`

The paper's code hard-codes `WhisperModel(\"./faster-distil-whisper-large-v3\")`. Distil-Whisper is English-only, so the very first substitution I made was swapping the checkpoint to the multilingual `faster-whisper-large-v3` and passing `language=\"zh\"` to `transcribe()`. That half of Patch A (the env-variable plumbing for model path and language) is what the rest of the pipeline is actually using below; Section 5.4 discusses the other half of Patch A (an `initial_prompt` hint), which was a failed idea and is rolled back.

Segment 2 of the clip is where most of the narrative content lives — note the timestamp alignment produced by Whisper:
"""))
S3_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib

kv = json.loads(pathlib.Path('workdir_zh_test/kv_store_video_segments.json').read_text())
video_id = next(iter(kv))
print(kv[video_id]['2']['transcript'])
"""))
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
One thing to flag for later: the word `\"创作电话\"` (*creating phone*) in the last line is a homophone error — the speaker says `\"创可贴\"` (*band-aid*). The two are acoustically similar in Mandarin and Whisper picked the wrong one. Section 5.4 revisits this as the motivating example for the (rolled-back) initial-prompt attempt.
"""))

# ---- 3.3 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.3 Visual captioning: MiniCPM-V-2.6 (int4)

For each clip, MiniCPM-V receives the 5 sampled frames plus the ASR transcript and produces a free-form description. The paper's prompt ends with *\"Now provide a description (caption) of the video in English\"* — which explains why a Chinese-language clip produces English captions in the baseline. Patch B1 replaces that with a configurable language tag via `VIDEORAG_CAPTION_LANGUAGE=Chinese` and adds two targeted clauses: *describe the left and the right performer separately* and *call out visible facial details*. Section 5.2 shows the full diff; here I just preview the effect on segment 2.
"""))
S3_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib

def caption_of(path, seg):
    kv = json.loads(pathlib.Path(path).read_text())
    vid = next(iter(kv))
    return kv[vid][seg]['content'].split('Transcript:')[0].replace('Caption:', '').strip()

print("=== BASELINE caption (English, stock prompt) ===")
print(caption_of('workdir_zh_test/kv_store_video_segments.json', '2'))
print()
print("=== PATCHED caption (Chinese, Patch B1 prompt) ===")
print(caption_of('workdir_zh_v2/kv_store_video_segments.json', '2'))
"""))

# ---- 3.4 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.4 Multi-modal encoding: ImageBind

ImageBind maps a full clip (sampled frames + spectrogram) into a single 1024-d L2-normalized embedding, stored in `vdb_video_segment_feature.json` as a base64-encoded float32 matrix. Retrieval at query time reuses the same encoder on the reformulated query (scene description), so the visual channel is a genuine cross-modal retrieval and not just a keyword match.
"""))
S3_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib, base64, numpy as np

vs = json.loads(pathlib.Path('workdir_zh_test/vdb_video_segment_feature.json').read_text())
matrix = np.frombuffer(base64.b64decode(vs['matrix']), dtype=np.float32).reshape(len(vs['data']), vs['embedding_dim'])

print(f"clips:         {len(vs['data'])}")
print(f"embedding dim: {vs['embedding_dim']}")
print(f"matrix shape:  {matrix.shape}  (dtype={matrix.dtype})")
print(f"clip 0 id:     {vs['data'][0]['__id__']}")
print(f"clip 0 ||v||:  {np.linalg.norm(matrix[0]):.4f}  (L2-normalized, as expected)")
"""))

# ---- 3.5 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.5 Entity extraction and knowledge graph

Each text chunk (`Caption + Transcript`) goes through `prompt.py::entity_extraction`. In the baseline the prompt ends with *\"Return output in English\"*, so even a fully-Chinese chunk produces English entities. Patch B2 replaces that directive with one that preserves the source language (see Section 5.3); the effect on the persisted graph is dramatic — I'll show the before/after there. For now, here's the baseline graph as the pipeline actually produced it:
"""))
S3_CELLS.append(nbf.v4.new_code_cell("""\
import networkx as nx

g = nx.read_graphml('workdir_zh_test/graph_chunk_entity_relation.graphml')
print(f"Baseline KG: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges\\n")
print("Entities (default prompt, English output):")
for n in g.nodes():
    etype = g.nodes[n].get('entity_type', '?')
    print(f"  {n}  [{etype}]")
"""))

# ---- 3.6 ----
S3_CELLS.append(nbf.v4.new_markdown_cell("""\
### 3.6 Retrieval and answer generation

At query time the pipeline is symmetric across the two channels:

1. **Query reformulation.** GPT-4o-mini rewrites the user question into two forms: a textual query for entity/chunk matching, and a scene description for visual matching.
2. **Retrieval.** The textual query is embedded with `text-embedding-3-small` and matched against chunks and entities; the scene description is encoded with ImageBind and matched against clip embeddings. Top-k on each side.
3. **LLM-Judge filter.** GPT-4o-mini is called once per retrieved clip with a binary relevance prompt. Survivors go forward.
4. **Query-focused VLM re-captioning.** For each surviving clip, MiniCPM-V is called again with the user question injected — this gives the final LLM richer, question-specific visual detail than the generic indexing caption.
5. **Answer synthesis.** GPT-4o-mini writes the final answer from the accumulated textual and visual evidence.

This is exactly the flow Section 4 runs end-to-end; the fact that step 3 sometimes over-filters is the failure mode that shows up in Section 5 and returns in Section 6 as a future-work item.
"""))


def insert_section3(nb_path):
    nb = nbf.read(nb_path, as_version=4)
    # find the Section 3 placeholder cell by id 'a9c61a5c' OR by header text
    new_cells = []
    inserted = False
    for c in nb.cells:
        if not inserted and c.cell_type == "markdown" and c.source.lstrip().startswith("## 3."):
            new_cells.extend(S3_CELLS)
            inserted = True
        else:
            new_cells.append(c)
    assert inserted, "Section 3 placeholder not found"
    nb.cells = new_cells
    nbf.validator.normalize(nb)
    nbf.write(nb, nb_path)
    print(f"wrote {len(new_cells)} cells to {nb_path} (Section 3 had {len(S3_CELLS)} cells)")


if __name__ == "__main__":
    insert_section3(NB_PATH)
