"""Graba varias radios en vivo a la vez, desde el catálogo radios.csv.

Elige hasta N radios del departamento indicado que respondieron en la prueba
(columna respondio_30nov = "si") y graba la misma duración de todas en paralelo.
El audio se copia tal como llega (sin recodificar) a audio/.

Uso (desde la raíz del proyecto, con el entorno activado):
    python scripts/grabar_radios.py --departamento Tacna
    python scripts/grabar_radios.py --departamento Puno --max 3 --minutos 2
"""

import argparse
import csv
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import av

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "insumos-clase2" / "radios.csv"
CARPETA_AUDIO = RAIZ / "audio"

# códec del stream -> (formato de salida, extensión)
FORMATOS = {"mp3": ("mp3", ".mp3"), "aac": ("adts", ".aac"),
            "opus": ("ogg", ".ogg"), "vorbis": ("ogg", ".ogg")}


def normalizar(texto):
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sin_tildes.strip().lower()


def nombre_archivo(medio):
    return re.sub(r"[^a-z0-9]+", "-", normalizar(medio)).strip("-")


def elegir_radios(departamento, maximo):
    with CATALOGO.open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    elegidas = [r for r in filas
                if normalizar(r["departamento"]) == normalizar(departamento)
                and normalizar(r["respondio_30nov"]) == "si"]
    return elegidas[:maximo]


def grabar(radio, segundos, sello):
    """Graba una radio. Devuelve un dict con el resultado."""
    medio, url = radio["medio"], radio["stream"]
    resultado = {"medio": medio, "url": url, "archivo": None, "segundos": 0.0, "error": None}
    inicio = time.time()
    entrada = salida = None
    try:
        entrada = av.open(url, timeout=(15, 30), options={
            "reconnect": "1", "reconnect_streamed": "1", "reconnect_delay_max": "10",
            "user_agent": "Mozilla/5.0 (grabador de radios del curso)",
        })
        audio = next(s for s in entrada.streams if s.type == "audio")
        codec = audio.codec_context.name.replace("float", "").replace("_fixed", "")  # mp3float -> mp3
        formato, ext = FORMATOS.get(codec, ("matroska", ".mka"))
        destino = CARPETA_AUDIO / f"{nombre_archivo(medio)}_{sello}{ext}"
        salida = av.open(str(destino), "w", format=formato)
        pista = salida.add_stream_from_template(audio)
        resultado["archivo"] = destino

        primero = None
        for paquete in entrada.demux(audio):
            if paquete.dts is None:
                continue
            if primero is None:
                primero = paquete.pts
            paquete.pts -= primero
            paquete.dts -= primero
            paquete.stream = pista
            salida.mux(paquete)
            resultado["segundos"] = float(paquete.pts * audio.time_base)
            # se detiene al completar el audio pedido (o si la conexión va muy lenta)
            if resultado["segundos"] >= segundos or time.time() - inicio > segundos + 120:
                break
    except StopIteration:
        resultado["error"] = "el stream no trae audio"
    except Exception as e:  # red caída, servidor apagado, formato raro...
        resultado["error"] = f"{type(e).__name__}: {e}"
    finally:
        if salida is not None:
            salida.close()
        if entrada is not None:
            entrada.close()
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--departamento", required=True)
    parser.add_argument("--max", type=int, default=2, help="cuántas radios como máximo (por defecto 2)")
    parser.add_argument("--minutos", type=float, default=5, help="duración de la grabación (por defecto 5)")
    args = parser.parse_args()

    radios = elegir_radios(args.departamento, args.max)
    if not radios:
        raise SystemExit(f"No hay radios de '{args.departamento}' que hayan respondido.")

    CARPETA_AUDIO.mkdir(exist_ok=True)
    segundos = args.minutos * 60
    sello = datetime.now().strftime("%Y%m%d-%H%M")
    print(f"Grabando {args.minutos:g} min de {len(radios)} radio(s) de {args.departamento} a la vez:")
    for r in radios:
        print(f"  - {r['medio']}  ({r['stream']})")

    with ThreadPoolExecutor(len(radios)) as pool:
        resultados = list(pool.map(lambda r: grabar(r, segundos, sello), radios))

    print("\nResultado:")
    for r in resultados:
        completa = r["segundos"] >= segundos * 0.95
        if completa:
            estado = "GRABÓ"
        elif r["segundos"] > 0:
            estado = "INCOMPLETA"
        else:
            estado = "NO GRABÓ"
        tam = f"{r['archivo'].stat().st_size / 1e6:.1f} MB" if r["archivo"] and r["archivo"].exists() else "-"
        archivo = r["archivo"].relative_to(RAIZ) if r["archivo"] else "-"
        print(f"  {estado:<10} {r['medio']}: {r['segundos'] / 60:.1f} min, {tam}, {archivo}")
        if r["error"]:
            print(f"             motivo: {r['error']}")


if __name__ == "__main__":
    main()
