"""Build Section 4 (End-to-End Demo) in the submission notebook."""
import nbformat as nbf

NB_PATH = "videorag_submission.ipynb"

S4_CELLS = []

S4_CELLS.append(nbf.v4.new_markdown_cell("""\
## 4. End-to-End Demo

This is the assignment's minimum requirement: video in, question in, grounded answer out. The three questions below were each run against the indexed `workdir_zh_test/` from Section 3 (the baseline run — English captions, English entities) using `python run_query.py`. Every answer is the real output from a GPT-4o-mini call over retrieved text chunks + query-focused VLM re-captions; the full run log is `query_run.log`. The final-answer prompt is language-agnostic, so a Chinese question naturally produces a Chinese answer even though the baseline captions are English.
"""))

S4_CELLS.append(nbf.v4.new_markdown_cell("""\
### Q1 · `"请用中文总结这段视频的主要内容。"`
*(Summarize the main content of the video in Chinese.)*

**Retrieval.** Top-3 text segments and top-3 visual segments returned; 2 of 3 survived the LLM-Judge filter; MiniCPM-V re-captioned the survivors with the query as context before GPT-4o-mini wrote the answer below.

**Answer.**

> 该视频记录了一场在室内进行的公共演讲活动，现场由两位身着传统中国红色服饰的演讲者组成。他们在舞台上与观众进行互动，背景大屏幕上展示了与文化或教育主题相关的内容，包括生动的红色图形和中文字符。演讲者通过手势和动态动作吸引观众的注意，整个过程展现出一种生动的交流氛围。
>
> 演讲内容涉及对当代社会问题的批判性评论，特别是强调"文明"对于当代大学生素质的重要性。演讲中提到青年应以实际行动践行社会主义核心价值观。观众们坐在座位上，表现出高度的关注和投入，表明演讲内容对于他们是有意义的。这次活动的整体氛围兼具教育性与互动性，意在引导学生们思考与讨论社会价值及责任。

Gets the setting (two performers, red backdrop, auditorium) and the thematic content (`"文明"`, *civilization*) right. Reads the clip as a "lecture / presentation" because the baseline English caption labels it that way — the fact that it is actually a crosstalk routine is never recovered. That is a caption-side failure mode, not a retrieval one.
"""))

S4_CELLS.append(nbf.v4.new_markdown_cell("""\
### Q2 · `"视频里出现了哪些人物或角色？"`
*(Which characters or roles appear in the video?)*

**Retrieval.** Top-3 text / top-3 visual; 1 of 3 survived the LLM-Judge filter.

**Answer.**

> 根据视频的内容，虽然并没有明确提及特定的人物或角色名字，但可以概括出以下几点信息：
>
> ### 表演者
> 视频中出现了两位穿着传统中国服装的表演者。他们在一个室内场合进行演讲或互动展示，站在麦克风后向观众传达信息。这表明他们可能是活动的主讲人或主持人，负责引导讨论或表演。
>
> ### 互动关系
> 表演者之间存在明显的互动，一位表演者在讲话时进行手势和表情丰富的表现，以增强他们的表达效果。另一个表演者则可能是在聆听或参与交流。
>
> ### 观众
> 虽然视频中没有具体描述观众的身份，但可以看到观众席上有一群人认真听讲，这强调了表演者与观众之间的互动，以及主题的相关性和重要性。

Faithful to what the pipeline actually indexed: nobody is named in the transcript or the captions, so the answer refuses to make names up and sticks to roles. The cost of that honesty is blandness.
"""))

S4_CELLS.append(nbf.v4.new_markdown_cell("""\
### Q3 · `"视频里发生了什么关键事件或冲突？"`
*(What key events or conflicts happen in the video?)*

**Retrieval.** Top-3 text / top-3 visual; 1 of 3 survived the LLM-Judge filter.

**Answer.**

> 根据视频的内容和描述，关键事件或冲突主要围绕着两个穿着传统中国服装的演讲者与观众之间的互动进行。这些演讲者似乎在进行一场正式的讲座或表演，讨论有关文化、教育和当代大学生应承担的社会责任等主题。
>
> ### 事件表现
> 在视频中，演讲者通过麦克风与观众进行交流，使用手势来强调他们的观点，这表明他们正在积极与听众互动。有趣的是，尽管舞台上的气氛保持着正式的结构，但演讲者的表现也包含一些轻松幽默的元素，可能引发了观众的共鸣。
>
> ### 冲突与讨论
> 冲突的元素主要体现在演讲者提到的对现代社会现象的批评，尤其是在谈到大学生的举动时。例如，有段内容提到一些年轻人的不当行为，如极端的狂热反应和不文明行为，这可能暗示着对当前社会趋势的不满。

This is the softest of the three. The physical beats that actually *are* events in the clip (one performer getting shoved as part of the bit, the band-aid reveal) never enter the baseline English caption, so the LLM falls back on thematic "conflicts in the speech content" rather than on screen events. Section 5 and Section 6 return to this — it's the clearest signal that VLM caption quality bottlenecks downstream QA.
"""))


def insert_section4(nb_path):
    nb = nbf.read(nb_path, as_version=4)
    new_cells = []
    inserted = False
    for c in nb.cells:
        if (not inserted
            and c.cell_type == "markdown"
            and c.source.lstrip().startswith("## 4.")):
            new_cells.extend(S4_CELLS)
            inserted = True
        else:
            new_cells.append(c)
    assert inserted, "Section 4 placeholder not found"
    nb.cells = new_cells
    nbf.validator.normalize(nb)
    nbf.write(nb, nb_path)
    print(f"wrote {len(new_cells)} cells (Section 4 replaced placeholder with {len(S4_CELLS)} cells)")


if __name__ == "__main__":
    insert_section4(NB_PATH)
