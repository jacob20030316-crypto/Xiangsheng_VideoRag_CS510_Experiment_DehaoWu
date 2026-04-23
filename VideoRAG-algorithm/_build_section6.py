"""Build Section 6 (Reflection + Future Work) in the submission notebook."""
import nbformat as nbf

NB_PATH = "videorag_submission.ipynb"

S6_CELLS = [
    nbf.v4.new_markdown_cell("""\
## 6. Reflection and Future Work

### What I take away from this

The first-hand lesson from this assignment is that in a multi-modal RAG pipeline of this shape, **language is a prompt-level concern, not an architectural one.** All three patches that actually helped live at the exact three points where the paper's code had quietly hard-coded the word \"English\": the VLM caption instruction, the entity-extraction instruction, and the ASR checkpoint. Swapping each is a handful of lines — but I would not have discovered those interfaces without reading the stock pipeline end-to-end on a Chinese clip. A scaffolded single-file tutorial, even one that fills in every stub correctly, would not have surfaced them.

The second lesson is the negative result in §5.4. I spent longer on that rollback than on either successful patch, and I think it is the most instructive part of the work. Not because `initial_prompt` is deep on its own, but because it ruled out a plausible-looking lever and forced me to re-describe the homophone problem — `"创可贴"` (*band-aid*) misheard as `"创作电话"` (*creating phone*) — as a cross-modal reasoning problem rather than a decoder-conditioning problem. The caption *sees* the band-aid; the transcript *hears* the wrong word; an LLM sitting above both can reconcile them. That is the first thing I would try next.

### Where I would take this next

1. **Post-ASR LLM correction.** One GPT-4o-mini call per segment, taking the raw Chinese transcript plus the VLM caption as joint context, with instructions to fix obvious mis-recognitions (homophone errors, proper-noun mis-hears). This is the natural fix for the `"创可贴"` failure and is strictly cheaper than any model-level intervention.
2. **Frame-level visual indexing.** Everything currently operates on 30-second segments. Events that fire for one or two seconds — one performer getting shoved mid-bit, a band-aid reveal, a facial-expression punchline — never land in the caption, so they cannot be retrieved. A natural follow-up is to caption 5-second sub-windows and let retrieval pick the finer slice.
3. **LLM-Judge backstop.** The current Judge can drop every retrieved segment, silently falling back to \"use everything unfiltered.\" Adding a simple rule — *always keep at least the top-1 survivor, even if every clip is rated 0* — would recover recall on exactly the kind of question the current pipeline struggles with (spatially-specific, visually-grounded questions like *what did the person on the left say before being shoved?*).
4. **Cross-video KG.** The paper's real selling point is indexing hundreds of hours across many videos, with entity unification across them. With a collection of xiangsheng performances, the knowledge graph would start to expose thematic connections between clips — every time a performer invokes `"文明"` across different shows, every recurring character, every re-used bit. I stayed on one clip to keep the assignment bounded; the indexing infrastructure already handles multi-video input.
""")
]


def insert_section6(nb_path):
    nb = nbf.read(nb_path, as_version=4)
    new_cells = []
    inserted = False
    for c in nb.cells:
        if (not inserted
            and c.cell_type == "markdown"
            and c.source.lstrip().startswith("## 6.")):
            new_cells.extend(S6_CELLS)
            inserted = True
        else:
            new_cells.append(c)
    assert inserted, "Section 6 placeholder not found"
    nb.cells = new_cells
    nbf.validator.normalize(nb)
    nbf.write(nb, nb_path)
    print(f"wrote {len(new_cells)} cells (Section 6 replaced placeholder with {len(S6_CELLS)} cells)")


if __name__ == "__main__":
    insert_section6(NB_PATH)
