"""Lee con PaddleOCR los PDFs escaneados y guarda el texto de cada página.

Por cada PDF crea una carpeta en datos/ocr/ con un archivo por página
(pagina-01.txt, pagina-02.txt, ...). Cada renglón detectado va en una línea,
ordenado de arriba hacia abajo y de izquierda a derecha. Junto a cada .txt
deja un .json con la posición de cada texto detectado.

Reparte las páginas entre varios procesos; cada uno carga su propio PaddleOCR.

Uso (desde la raíz del proyecto, con el entorno activado):
    python scripts/ocr_pdfs.py                    # todos los PDFs
    python scripts/ocr_pdfs.py reporte-258        # solo los que contengan ese texto
    python scripts/ocr_pdfs.py --procesos 4       # elegir cuántos procesos
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_PDFS = RAIZ / "insumos-clase2" / "pdfs-escaneados"
CARPETA_SALIDA = RAIZ / "datos" / "ocr"

ESCALA = 3  # 72 ppp x 3 = 216 ppp; suficiente para la letra chica de los cuadros
TOLERANCIA_RENGLON = 0.5  # fracción de la altura de la letra para considerar "mismo renglón"

_ocr = None  # una instancia por proceso


def _iniciar_proceso(hilos):
    """Se ejecuta una vez en cada proceso: carga el modelo."""
    global _ocr
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import PaddleOCR

    _ocr = PaddleOCR(
        lang="es",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        cpu_threads=hilos,
    )


def _ordenar_en_renglones(textos, cajas):
    """Agrupa las cajas en renglones según su altura y ordena cada uno de izquierda a derecha."""
    items = []
    for texto, (x1, y1, x2, y2) in zip(textos, cajas):
        if texto.strip():
            items.append((float(y1 + y2) / 2, float(x1), float(y2 - y1), texto.strip()))
    items.sort()

    # Los escaneos vienen algo inclinados: a lo ancho de una tabla, la altura del mismo
    # renglón cambia. Por eso cada texto se compara con el texto más cercano en horizontal
    # de cada renglón ya armado (no con el primero), y se une al renglón más próximo.
    renglones = []  # cada renglón: lista de (x, y, texto)
    for y, x, alto, texto in items:
        mejor, mejor_dist = None, None
        for r in renglones[-6:]:
            _, y_vecino, _ = min(r, key=lambda p: abs(p[0] - x))
            dist = abs(y - y_vecino)
            if dist <= alto * TOLERANCIA_RENGLON and (mejor_dist is None or dist < mejor_dist):
                mejor, mejor_dist = r, dist
        if mejor is not None:
            mejor.append((x, y, texto))
        else:
            renglones.append([(x, y, texto)])

    renglones.sort(key=lambda r: min(p[1] for p in r))
    return ["  ".join(t for _, _, t in sorted(r)) for r in renglones]


def _leer_pagina(ruta_pdf, indice):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(ruta_pdf)
    imagen = pdf[indice].render(scale=ESCALA).to_numpy()[:, :, :3].copy()
    pdf.close()

    resultado = _ocr.predict(imagen)[0]
    lineas = _ordenar_en_renglones(resultado["rec_texts"], resultado["rec_boxes"])

    destino = CARPETA_SALIDA / Path(ruta_pdf).stem / f"pagina-{indice + 1:02d}.txt"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")

    # Además, cada texto con su posición (x1, y1, x2, y2 en píxeles) y confianza,
    # para reconstruir columnas de tablas con celdas vacías.
    cajas = [
        {"texto": t, "caja": [int(v) for v in c], "confianza": round(float(s), 4)}
        for t, c, s in zip(resultado["rec_texts"], resultado["rec_boxes"], resultado["rec_scores"])
        if t.strip()
    ]
    alto, ancho = imagen.shape[:2]
    destino.with_suffix(".json").write_text(
        json.dumps({"ancho": ancho, "alto": alto, "cajas": cajas}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return destino, len(lineas)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("filtro", nargs="?", default="", help="procesar solo PDFs cuyo nombre contenga este texto")
    parser.add_argument("--procesos", type=int, default=4, help="procesos en paralelo (por defecto 4)")
    args = parser.parse_args()

    import pypdfium2 as pdfium

    pdfs = sorted(p for p in CARPETA_PDFS.glob("*.pdf") if args.filtro in p.name)
    if not pdfs:
        raise SystemExit(f"No hay PDFs que coincidan con '{args.filtro}' en {CARPETA_PDFS}")

    tareas = []
    for pdf in pdfs:
        doc = pdfium.PdfDocument(pdf)
        tareas += [(str(pdf), i) for i in range(len(doc))]
        doc.close()

    nucleos = os.cpu_count() or 1
    procesos = max(1, min(args.procesos, len(tareas)))
    hilos = max(1, nucleos // procesos)
    print(f"{len(pdfs)} PDF(s), {len(tareas)} páginas | {procesos} procesos x {hilos} hilos ({nucleos} núcleos)")

    inicio = time.time()
    with ProcessPoolExecutor(procesos, initializer=_iniciar_proceso, initargs=(hilos,)) as pool:
        futuros = {pool.submit(_leer_pagina, ruta, i): (ruta, i) for ruta, i in tareas}
        for n, fut in enumerate(as_completed(futuros), 1):
            ruta, i = futuros[fut]
            try:
                destino, nlineas = fut.result()
                print(f"[{n}/{len(tareas)}] {destino.relative_to(RAIZ)}  ({nlineas} renglones)")
            except Exception as e:
                print(f"[{n}/{len(tareas)}] ERROR en {Path(ruta).name} página {i + 1}: {e}")

    print(f"Listo en {time.time() - inicio:.0f} s. Texto en {CARPETA_SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
