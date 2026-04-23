"""Build Section 5 (Chinese Extension: Before and After) in the submission notebook."""
import nbformat as nbf

NB_PATH = "videorag_submission.ipynb"

S5_CELLS = []

# --- 5.0 intro ---
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
## 5. Chinese Extension: Before and After

Before running VideoRAG on a Chinese clip I expected one or two rough edges. Running it surfaced three concrete failure modes, each located at a point where English was the implicit default in the stock code. The rest of this section walks through each patch, shows the diff, and shows the effect on the artifacts that were actually written to disk by the baseline run vs. the patched run. It closes with one attempted patch that backfired and got rolled back.
"""))

# --- 5.1 ---
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
### 5.1 Where the pipeline assumes English

1. **ASR checkpoint is English-only.** The paper pins `faster-distil-whisper-large-v3`, a distilled variant whose distilled checkpoints drop the multilingual capability of the parent Whisper-large-v3. Fix: swap to the full multilingual `Systran/faster-whisper-large-v3` and pass `language="zh"` to `transcribe()`. This fix is trivially correct and already in use from Section 3.2 onward; no before/after needed.
2. **MiniCPM-V caption prompt hard-codes English output.** `caption.py` ends every prompt with *\"Now provide a description (caption) of the video in English.\"* So MiniCPM writes in English even when the transcript and scene are Chinese. Fix = **Patch B1** (§5.2).
3. **Entity-extraction prompt hard-codes English output.** `prompt.py`'s entity extraction step 3 literally says *\"Return output in English\"*. So even with B1 on, the knowledge graph still translates Chinese captions into English entity names, and Chinese question text has nothing to match. Fix = **Patch B2** (§5.3).

A fourth thing I *tried* to fix — Whisper homophone errors such as `"创可贴"` (*band-aid*) transcribed as `"创作电话"` (*creating phone*) — turned into a negative result. That is §5.4.
"""))

# --- 5.2 Patch B1 ---
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
### 5.2 Patch B1: Chinese captions (`caption.py`)

Two places in `caption.py` needed the same treatment — `segment_caption` for indexing-time and `retrieved_segment_caption` for query-time re-captioning. The change makes the language a parameter and nudges the model to describe the left and right performer separately, with attention to visible facial details. The default is still `\"English\"` so the original English path is preserved.

```diff
- query = f\"The transcript of the current video:\\n{segment_transcript}.\\nNow provide a description (caption) of the video in English.\"
+ caption_lang = os.environ.get(\"VIDEORAG_CAPTION_LANGUAGE\", \"English\")
+ query = (
+     f\"The transcript of the current video:\\n{segment_transcript}.\\n\"
+     f\"Now provide a description (caption) of the video in {caption_lang}. \"
+     f\"Include the left person and the right person separately, what they wear, \"
+     f\"any visible facial details (e.g. band-aids, glasses), and their actions.\"
+ )
```

The second place (`retrieved_segment_caption`) gets the mirror change. Effect on segment 2:
"""))
S5_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib, textwrap

def caption_of(path, seg):
    kv = json.loads(pathlib.Path(path).read_text())
    vid = next(iter(kv))
    return kv[vid][seg]['content'].split('Transcript:')[0].replace('Caption:', '').strip()

def show(title, text):
    print(f"--- {title} ---")
    print(textwrap.fill(text, width=100))
    print()

show("BASELINE caption (English, stock prompt)",
     caption_of('workdir_zh_test/kv_store_video_segments.json', '2'))
show("PATCHED caption (Chinese, Patch B1 prompt)",
     caption_of('workdir_zh_v2/kv_store_video_segments.json', '2'))
"""))
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
The v2 caption picks up concrete visual facts that the English one glossed over: `"橙色长袍"` (*orange traditional robes*), `"大红色屏幕"` (*large red screen*), and even the on-screen slogan `"趣/谈/文/明"`. More importantly, it distinguishes `"左边的人"` (*the person on the left*) and `"右边的人"` (*the person on the right*) as separate entities — which is what lets B2 in the next subsection produce left/right-specific graph nodes.
"""))

# --- 5.3 Patch B2 ---
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
### 5.3 Patch B2: Source-language-preserving entity extraction (`prompt.py`)

This was the one-line change with the biggest downstream effect. The stock entity-extraction prompt ends step 3 with `\"Return output in English\"`; that single clause is enough to force GPT-4o-mini to translate a Chinese text chunk into an English knowledge graph:

```diff
- 3. Return output in English as a single list of all the entities and relationships
-    identified in steps 1 and 2. Use **{record_delimiter}** as the list delimiter.
+ 3. Return output as a single list of all the entities and relationships identified
+    in steps 1 and 2. Use **{record_delimiter}** as the list delimiter. IMPORTANT:
+    entity_name and entity_description MUST be in the SAME language as the source text
+    (e.g. if the source is Chinese, entity_name and descriptions must be in Chinese).
+    Keep entity_type in English (one of the provided types).
```

I added the same language-preservation clause to `summarize_entity_descriptions`, to prevent a later summarization step from silently re-translating the entities back.

Effect on the knowledge graph written to disk:
"""))
S5_CELLS.append(nbf.v4.new_code_cell("""\
import networkx as nx

b = nx.read_graphml('workdir_zh_test/graph_chunk_entity_relation.graphml')
v = nx.read_graphml('workdir_zh_v2/graph_chunk_entity_relation.graphml')

def show(label, g):
    print(f"--- {label}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges ---")
    for n in g.nodes():
        etype = g.nodes[n].get('entity_type', '?')
        print(f"  {n}  [{etype}]")
    print()

show("BASELINE KG (English, stock prompt)", b)
show("PATCHED KG (Chinese, Patch B2)", v)
"""))
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
Why this matters for retrieval: the v2 graph exposes `"左侧的男性"` (*left-side male performer*) and `"右侧的男性"` (*right-side male performer*) as separate PERSON nodes. A Chinese question such as `"左边的人..."` (*\"what did the person on the left...\"*) now has an entity to match by name-level similarity. In the baseline graph the closest node is `\"PERFORMERS\"` — indistinguishable between left and right, and it is an English string that does not share any surface form with the Chinese query.

One minor annoyance: GPT-4o-mini's entity-type classification is still slightly off for culturally-specific concepts (`"橙色长袍"` is classed as TECHNOLOGY, `"大红色屏幕"` as GEO). That is a prompt-engineering issue one level deeper than language — the allowed types list is English and tuned on English corpora, and the model stretches it when the entity doesn't map cleanly. I left it as-is rather than chasing it; the retrieval path uses name-level embeddings, not type.
"""))

# --- 5.4 Negative result ---
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
### 5.4 Negative result: Whisper `initial_prompt` backfire (`asr.py`)

The motivating failure was a homophone error in the baseline ASR: in segment 2, the speaker says `"创可贴"` (*band-aid*) but Whisper transcribes `"创作电话"` (*creating phone*). Acoustically adjacent, lexically unrelated. My hypothesis was that `faster-whisper`'s `initial_prompt` parameter — which conditions the decoder on text claimed to precede the audio — could bias the decoder toward common Chinese vocabulary without leaking any specific answer.

I added the plumbing (`asr.py` now reads a `VIDEORAG_WHISPER_INITIAL_PROMPT` environment variable and forwards it into `model.transcribe(...)`) and set a deliberately generic Chinese hint:

```bash
export VIDEORAG_WHISPER_INITIAL_PROMPT="以下是一段中文现场对话，包含口语化表达、日常生活词汇和网络流行语。"
```

**What actually happened.** The hint made ASR dramatically *worse*. Segment 0 regurgitated a paraphrase of the prompt itself as its transcription; segment 2 was truncated from 27 s to 9 s, dropping exactly the content we wanted to fix.
"""))
S5_CELLS.append(nbf.v4.new_code_cell("""\
import json, pathlib

def trans_of(path, seg):
    kv = json.loads(pathlib.Path(path).read_text())
    vid = next(iter(kv))
    return kv[vid][seg]['transcript'].rstrip()

for seg in ['0', '2']:
    print(f"=== seg {seg}: baseline ===")
    print(trans_of('workdir_zh_test/kv_store_video_segments.json', seg))
    print()
    print(f"=== seg {seg}: v2 (with VIDEORAG_WHISPER_INITIAL_PROMPT set) ===")
    print(trans_of('workdir_zh_v2/kv_store_video_segments.json', seg))
    print()
"""))
S5_CELLS.append(nbf.v4.new_markdown_cell("""\
**Why this happened.** `initial_prompt` is concatenated to the decoder context as if it were the final tokens immediately preceding the audio. When the prompt genuinely matches (e.g. a real product-name list or the previous utterance of a known speaker), the decoder uses it as a style/vocabulary prior. When it is generic prose that does not match the audio, the decoder tries to continue *from* it — producing either (a) a paraphrase of the prompt as output, or (b) early termination because the decoder emits its end-of-utterance token in the wrong place. Both modes fired on the same clip.

**Rollback.** The env variable is now commented out in `videorag_env.sh` with a pointer to this section. The `asr.py` plumbing stays, because the hook is still useful for narrower experiments — a domain-specific hotword list *would* be a well-conditioned `initial_prompt`, whereas a generic genre hint is not.

**What I actually learned.** `language="zh"` plus the full-multilingual checkpoint gets most of the way for Chinese ASR. Genuine homophone corrections (`"创可贴"` vs `"创作电话"`) are better addressed by a **post-ASR LLM correction pass** — feed the raw transcript plus the scene caption to GPT-4o-mini and ask it to fix obvious mis-recognitions using cross-modal context. That is the first thing I would try next, and it is the first item in Section 6's future-work list.
"""))


def insert_section5(nb_path):
    nb = nbf.read(nb_path, as_version=4)
    new_cells = []
    inserted = False
    for c in nb.cells:
        if (not inserted
            and c.cell_type == "markdown"
            and c.source.lstrip().startswith("## 5.")):
            new_cells.extend(S5_CELLS)
            inserted = True
        else:
            new_cells.append(c)
    assert inserted, "Section 5 placeholder not found"
    nb.cells = new_cells
    nbf.validator.normalize(nb)
    nbf.write(nb, nb_path)
    print(f"wrote {len(new_cells)} cells (Section 5 replaced placeholder with {len(S5_CELLS)} cells)")


if __name__ == "__main__":
    insert_section5(NB_PATH)
