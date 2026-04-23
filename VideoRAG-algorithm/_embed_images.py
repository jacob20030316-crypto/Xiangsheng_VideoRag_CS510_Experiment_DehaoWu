"""Inline notebook images as base64 data URLs so the .ipynb is fully standalone."""
import base64
import io
import re
from pathlib import Path

import nbformat
from PIL import Image

NB_PATH = "videorag_submission.ipynb"
MAX_WIDTH = 1200


def resized_png_b64(path: Path) -> str:
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    if w > MAX_WIDTH:
        new_h = int(h * (MAX_WIDTH / w))
        img = img.resize((MAX_WIDTH, new_h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    print(f"  {path.name}: {w}x{h} -> {img.size[0]}x{img.size[1]} "
          f"({path.stat().st_size/1e6:.2f} MB -> {len(png_bytes)/1e6:.2f} MB)")
    return base64.b64encode(png_bytes).decode("ascii")


def embed(nb_path: str):
    nb = nbformat.read(nb_path, as_version=4)
    assets = Path("notebook_assets")
    print("Encoding images:")
    b64_by_name = {p.name: resized_png_b64(p) for p in assets.glob("*.png")}

    # Pattern: ![alt text](notebook_assets/foo.png)
    pattern = re.compile(r"!\[([^\]]*)\]\(notebook_assets/([^)]+)\)")
    n_replaced = 0

    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue

        def _sub(m):
            nonlocal n_replaced
            alt, fname = m.group(1), m.group(2)
            if fname not in b64_by_name:
                return m.group(0)
            n_replaced += 1
            return f"![{alt}](data:image/png;base64,{b64_by_name[fname]})"

        cell.source = pattern.sub(_sub, cell.source)

    nbformat.validator.normalize(nb)
    nbformat.write(nb, nb_path)
    print(f"embedded {n_replaced} image reference(s)")


if __name__ == "__main__":
    embed(NB_PATH)
