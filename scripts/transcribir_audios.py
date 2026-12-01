"""Transcribe con faster-whisper los audios de audio/.

Por cada audio deja en datos/transcripciones/:
  <nombre>.json  segmentos con inicio, fin, texto y probabilidad de que no sea voz
  <nombre>.txt   una línea por segmento: [mm:ss] texto

Los audios ya transcritos se saltan (borra el .json para repetir uno).

Uso (desde la raíz del proyecto, con el entorno activado):
    python scripts/transcribir_audios.py
    python scripts/transcribir_audios.py --modelo medium     # más preciso, más lento
"""

import argparse
import json
import os
import time
from pathlib import Path

import av
import numpy as np
from faster_whisper import WhisperModel

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_AUDIO = RAIZ / "audio"
CARPETA_SALIDA = RAIZ / "datos" / "transcripciones"
EXTENSIONES = {".mp3", ".aac", ".m4a", ".ogg", ".opus", ".wav", ".mka", ".flac"}


def leer_audio(ruta, frecuencia=16000):
    """Decodifica el audio a mono 16 kHz float32.

    faster-whisper 1.2.1 trae su propio decodificador, pero usa un parámetro que
    PyAV 19 ya no acepta; por eso decodificamos aquí y le pasamos el arreglo.
    """
    remuestreo = av.AudioResampler(format="s16", layout="mono", rate=frecuencia)
    partes = []
    with av.open(str(ruta)) as contenedor:
        for cuadro in contenedor.decode(audio=0):
            for salida in remuestreo.resample(cuadro):
                partes.append(salida.to_ndarray().reshape(-1))
        for salida in remuestreo.resample(None):
            partes.append(salida.to_ndarray().reshape(-1))
    return np.concatenate(partes).astype(np.float32) / 32768.0


def mmss(segundos):
    return f"{int(segundos // 60):02d}:{int(segundos % 60):02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modelo", default="small", help="tamaño del modelo Whisper (por defecto small)")
    args = parser.parse_args()

    audios = sorted(p for p in CARPETA_AUDIO.glob("*") if p.suffix.lower() in EXTENSIONES)
    pendientes = [a for a in audios if not (CARPETA_SALIDA / f"{a.stem}.json").exists()]
    if not pendientes:
        print(f"No hay audios nuevos en {CARPETA_AUDIO.relative_to(RAIZ)}.")
        return

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    print(f"Cargando Whisper '{args.modelo}' (CPU, int8)...")
    modelo = WhisperModel(args.modelo, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)

    for audio in pendientes:
        inicio = time.time()
        segmentos, info = modelo.transcribe(
            leer_audio(audio),
            language="es",
            beam_size=5,
            vad_filter=True,                        # salta tramos sin voz (música, silencio)
            vad_parameters={"min_silence_duration_ms": 1000},
            condition_on_previous_text=False,       # reduce repeticiones inventadas en música
            word_timestamps=True,                   # inicio real de cada frase (sin esto, un tramo
        )                                           # largo de música hereda el inicio del bloque)
        datos = []
        for s in segmentos:
            palabras = s.words or []
            desde = palabras[0].start if palabras else s.start
            hasta = palabras[-1].end if palabras else s.end
            datos.append({"inicio": round(desde, 2), "fin": round(hasta, 2), "texto": s.text.strip(),
                          "prob_no_voz": round(s.no_speech_prob, 3), "logprob": round(s.avg_logprob, 3)})
        (CARPETA_SALIDA / f"{audio.stem}.json").write_text(
            json.dumps({"audio": audio.name, "duracion": round(info.duration, 1),
                        "segmentos": datos}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        (CARPETA_SALIDA / f"{audio.stem}.txt").write_text(
            "".join(f"[{mmss(s['inicio'])}] {s['texto']}\n" for s in datos), encoding="utf-8")
        voz = sum(s["fin"] - s["inicio"] for s in datos)
        print(f"{audio.name}: {len(datos)} segmentos, {voz / 60:.1f} de {info.duration / 60:.1f} min con voz "
              f"({time.time() - inicio:.0f} s)")


if __name__ == "__main__":
    main()
