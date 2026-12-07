"""Execute the five M3 notebooks and publish their actual outputs to the offline catalog."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile

import nbformat
from matplotlib.mathtext import math_to_image
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
SERIES = ("N2847", "N2854", "N2612", "N1273", "N0379")


def report_outputs(book, series_id):
    figures, results = [], []
    for cell in book.cells:
        tags = cell.metadata.get("tags", [])
        for output in cell.get("outputs", []):
            if output.output_type == "error":
                raise ValueError(f"{series_id}: failed cell")
            data = output.get("data", {})
            if "report-figure" in tags and "image/png" in data:
                figures.append(data["image/png"])
            if "report-result" in tags and "application/json" in data:
                results.append(data["application/json"])
    if len(figures) != 5 or len(results) != 1 or results[0]["id"] != series_id:
        raise ValueError(f"{series_id}: execute all notebook cells before publishing")
    return {**results[0], "figures": figures}


def render_equations(result):
    """Typeset fitted equations from TeX and embed them in the offline report."""
    intercept, slope, *fourier = result["coefficients"]
    period = result["period"]

    def number(x, signed=False):
        rounded = round(x, 4)
        value = f"{abs(rounded):.4f}".rstrip("0").rstrip(".").replace(".", "{,}")
        return ("-" if rounded < 0 else "+" if signed else "") + value

    terms = iter(fourier)
    seasonal = []
    for k in range(1, result["harmonics"] + 1):
        angle = rf"\frac{{{2*k}\pi u}}{{{period}}}"
        wave = rf"{number(next(terms))}\cos\!\left({angle}\right)"
        if 2*k != period:
            wave += rf"{number(next(terms), True)}\sin\!\left({angle}\right)"
        seasonal.append((f"Гармоника {k}", rf"S_{{{k},t}} \approx {wave}"))
    total = "+".join(rf"S_{{{k},t}}" for k in range(1, len(seasonal)+1))
    equations = [
        ("Линейный тренд", rf"T_t \approx {number(intercept)} {number(slope, True)}\,u"),
        *seasonal,
        ("Сезонность", rf"S_t = {total}"),
        ("Приближение", r"\hat{y}_t = T_t + S_t"),
        ("Остаток", r"R_t = y_t - \hat{y}_t"),
    ]
    rendered = []
    for label, tex in equations:
        image = BytesIO()
        math_to_image(f"${tex}$", image, format="svg", color="#163d39")
        rendered.append(dict(label=label, tex=tex,
                             svg=base64.b64encode(image.getvalue()).decode("ascii")))
    return rendered


def script_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")


def build(saved_outputs=False):
    models = {}
    raw = json.loads((ROOT / "m3_data.json").read_text())
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        for series_id in SERIES:
            path = ROOT / "notebooks" / f"{series_id}.ipynb"
            book = nbformat.read(path, as_version=4)
            if not saved_outputs:
                NotebookClient(book, kernel_name="python3", timeout=120).execute(cwd=str(path.parent))
                nbformat.write(book, stage / path.name)
            result = report_outputs(book, series_id)
            result["equations"] = render_equations(result)
            models[series_id] = result
        html = (ROOT / "report/m3.template.html").read_text()
        html = html.replace("__CATALOG_DATA__", script_json(raw))
        html = html.replace("__NOTEBOOK_RESULTS__", script_json(models))
        (stage / "M3.html").write_text(html, encoding="utf-8")
        for notebook in stage.glob("*.ipynb"):
            notebook.replace(ROOT / "notebooks" / notebook.name)
        (stage / "M3.html").replace(ROOT / "M3.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-outputs", action="store_true", help="Render saved notebook outputs")
    build(parser.parse_args().from_outputs)
