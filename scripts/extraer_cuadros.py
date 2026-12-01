"""Arma un CSV por cada cuadro que se repite en todos los reportes.

Lee el OCR de datos/ocr/ (los .json con la posición de cada texto), ubica
cada "Cuadro N°", identifica cuál es por su título y reconstruye filas y
columnas a partir de la posición de los textos. Escribe datos/cuadro_<nombre>.csv
con una columna "mes" (el mes del reporte, AAAA-MM).

Uso (desde la raíz del proyecto, con el entorno activado):
    python scripts/extraer_cuadros.py
    python scripts/extraer_cuadros.py --parciales   # escribe también cuadros que no están en todos los meses
"""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_OCR = RAIZ / "datos" / "ocr"
CARPETA_SALIDA = RAIZ / "datos"
PARCIALES = "--parciales" in sys.argv

# Cómo reconocer cada cuadro por su título y qué columnas tiene.
#   tipo "filas": una fila por categoría (región, tipo, actividad...)
#   tipo "meses": una fila con los 13 meses previos (mes del reporte incluido)
CUADROS = {
    "conflictos_por_region": dict(
        patron=r"POR ESTADO, SEG.N REGI.N", tipo="filas",
        columnas=["region", "total", "porcentaje", "activo", "latente"]),
    "conflictos_por_autoridad_y_tipo": dict(
        patron=r"AUTORIDAD COMPETENTE", tipo="filas",
        columnas=["tipo", "total", "porcentaje", "gobierno_nacional", "gobierno_regional",
                  "gobierno_local", "poder_judicial", "org_const_autonomo", "poder_legislativo"]),
    "conflictos_nuevos_por_mes": dict(
        patron=r"NUEVOS REGISTRADOS", tipo="meses", columnas=["periodo", "casos_nuevos"]),
    "conflictos_por_tipo": dict(
        patron=r"CONFLICTOS SOCIALES, SEG.N TIPO", tipo="filas",
        columnas=["tipo", "casos", "porcentaje"]),
    "socioambientales_por_actividad": dict(
        patron=r"SOCIOAMBIENTALES, SEG.N ACTIVIDAD", tipo="filas",
        columnas=["actividad", "casos", "porcentaje"]),
    "muertos_y_heridos_por_caso": dict(
        patron=r"MUERTOS Y/O HERIDOS", tipo="filas", columnas_por_encabezado=True, vacio_es_cero=True,
        columnas=["lugar_caso", "muertos_total", "muertos_civiles", "muertos_pnp_ffaa",
                  "heridos_total", "heridos_civiles", "heridos_pnp_ffaa"]),
    "heridos_por_mes": dict(
        patron=r"^PER.: HERIDOS EN CONFLICTOS", tipo="meses", columnas=["periodo", "heridos"]),
    "muertos_por_mes": dict(
        patron=r"^PER.: MUERTOS EN CONFLICTOS", tipo="meses", columnas=["periodo", "muertos"]),
}

MESES = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SET", "OCT", "NOV", "DIC"]
RE_NUMERO = re.compile(r"^-?\d[\d.,]*%?$|^-$")
RE_CUADRO = re.compile(r"^Cuadro\s*N[.°º\s]*\s*(\d+)", re.I)


# ---------------------------------------------------------------- utilidades
def es_numero(t):
    return bool(RE_NUMERO.match(t.replace(" ", "")))


def a_numero(t):
    t = t.replace(" ", "").replace(",", "")
    if t == "-":
        return 0  # en los reportes, "-" significa ninguno
    t = t.rstrip("%")
    try:
        return float(t) if "." in t else int(t)
    except ValueError:
        return t


def cargar_pagina(ruta):
    """Devuelve las cajas con coordenadas enderezadas (corrige la inclinación del escaneo)."""
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    cajas = []
    for c in datos["cajas"]:
        x1, y1, x2, y2 = c["caja"]
        cajas.append(dict(t=c["texto"].strip(), x1=x1, x2=x2, y1=y1, y2=y2,
                          cx=(x1 + x2) / 2, cy=(y1 + y2) / 2, h=y2 - y1, conf=c["confianza"]))

    # Pendiente: pares de cajas del mismo renglón, separadas en horizontal.
    pendientes = []
    numeros = [c for c in cajas if es_numero(c["t"])]
    for a in numeros:
        for b in numeros:
            dx = b["cx"] - a["cx"]
            if dx > 150 and abs(b["cy"] - a["cy"]) < 0.6 * a["h"]:
                pendientes.append((b["cy"] - a["cy"]) / dx)
    m = statistics.median(pendientes) if pendientes else 0.0
    for c in cajas:
        c["cy"] -= m * c["cx"]
        c["y1"] -= m * c["cx"]
        c["y2"] -= m * c["cx"]
    return cajas


def agrupar_renglones(cajas):
    renglones = []
    for c in sorted(cajas, key=lambda c: c["cy"]):
        if renglones and abs(c["cy"] - renglones[-1]["cy"]) < 0.5 * c["h"]:
            r = renglones[-1]
            r["cajas"].append(c)
            r["cy"] = statistics.mean(k["cy"] for k in r["cajas"])
        else:
            renglones.append({"cy": c["cy"], "cajas": [c]})
    for r in renglones:
        r["cajas"].sort(key=lambda c: c["x1"])
    return renglones


def agrupar_x(valores, separacion=45):
    """Agrupa posiciones horizontales cercanas y devuelve el centro de cada grupo."""
    grupos = []
    for v in sorted(valores):
        if grupos and v - grupos[-1][-1] < separacion:
            grupos[-1].append(v)
        else:
            grupos.append([v])
    return [statistics.mean(g) for g in grupos]


def mas_cercano(x, centros):
    return min(range(len(centros)), key=lambda i: abs(centros[i] - x))


# ---------------------------------------------------------------- cuadros
def encontrar_cuadros(cajas):
    """Ubica cada 'Cuadro N°', su título y la zona hasta la línea 'Fuente:'."""
    encontrados = []
    for c in cajas:
        m = RE_CUADRO.match(c["t"])
        if not m:
            continue
        debajo = sorted((k for k in cajas if k["cy"] > c["cy"]), key=lambda k: k["cy"])
        titulo = next((k for k in debajo[:3] if k["t"].upper().startswith("PER")), None)
        fuente = next((k for k in debajo if k["t"].lower().startswith("fuente")), None)
        if not titulo or not fuente:
            continue
        zona = [k for k in cajas if titulo["y2"] < k["cy"] < fuente["y1"]
                and not k["t"].startswith("(N")]  # quita "(Número de casos)"
        encontrados.append(dict(numero=int(m.group(1)), titulo=titulo["t"], zona=zona))
    return encontrados


def identificar(titulo):
    for nombre, conf in CUADROS.items():
        if re.search(conf["patron"], titulo.upper()):
            return nombre
    return None


def leer_filas(zona, conf):
    renglones = agrupar_renglones(zona)
    con_numeros = [r for r in renglones if any(es_numero(c["t"]) for c in r["cajas"])]
    # Los datos empiezan en el primer renglón con al menos dos números
    # (evita tomar como dato un encabezado mal leído, p. ej. "%" -> "9%").
    primero = next((r for r in renglones if sum(es_numero(c["t"]) for c in r["cajas"]) >= 2), None)
    if primero is None:
        return []
    inicio = primero["cy"]
    con_numeros = [r for r in con_numeros if r["cy"] >= inicio - 5]
    ncols = len(conf["columnas"]) - 1

    if conf.get("columnas_por_encabezado"):
        # Cuadro con pocas filas y celdas vacías: columnas tomadas del encabezado.
        enc = [c for r in renglones if r["cy"] < inicio for c in r["cajas"]
               if re.match(r"^(Total|Civiles|PNP|FFAA)", c["t"], re.I)]
        centros = agrupar_x([c["cx"] for c in enc], separacion=60)
    else:
        nums = [c["cx"] for r in con_numeros for c in r["cajas"] if es_numero(c["t"])]
        centros = agrupar_x(nums)
    if len(centros) != ncols:
        raise ValueError(f"esperaba {ncols} columnas numéricas y encontré {len(centros)}")

    borde_etiqueta = centros[0] - 60
    filas, sueltas = [], []
    for r in renglones:
        if r["cy"] < inicio - 5:
            continue  # encabezado
        etiqueta = " ".join(c["t"] for c in r["cajas"] if not es_numero(c["t"]) and c["cx"] < borde_etiqueta)
        numeros = [c for c in r["cajas"] if es_numero(c["t"])]
        if numeros:
            valores = [0 if conf.get("vacio_es_cero") else ""] * ncols
            for c in numeros:
                valores[mas_cercano(c["cx"], centros)] = a_numero(c["t"])
            filas.append({"cy": r["cy"], "etiqueta": etiqueta, "valores": valores})
        elif etiqueta:
            sueltas.append({"cy": r["cy"], "etiqueta": etiqueta})

    # Etiquetas en un renglón aparte (celdas de dos líneas): se unen a la fila
    # sin etiqueta más cercana; si todas tienen, completan la fila de arriba.
    # Un renglón suelto que empieza con "CASO:" es el inicio de la fila de abajo.
    for s in sueltas:
        if re.match(r"^CASO\b", s["etiqueta"], re.I):
            abajo = [f for f in filas if f["cy"] > s["cy"] and not re.match(r"^CASO\b", f["etiqueta"], re.I)]
            if abajo:
                f = min(abajo, key=lambda f: f["cy"] - s["cy"])
                f["etiqueta"] = (s["etiqueta"] + " " + f["etiqueta"]).strip()
                continue
        sin_etiqueta = [f for f in filas if not f["etiqueta"]]
        candidatas = sin_etiqueta or [f for f in filas if f["cy"] < s["cy"]]
        if candidatas:
            f = min(candidatas, key=lambda f: abs(f["cy"] - s["cy"]))
            f["etiqueta"] = (f["etiqueta"] + " " + s["etiqueta"]).strip()
    return [[f["etiqueta"]] + f["valores"] for f in filas]


CONFIANZA_MINIMA = 0.95  # en cuadros mensuales, un "-" mal leído sale como "1" con baja confianza


def leer_meses(zona, mes_reporte, descartes):
    renglones = agrupar_renglones(zona)
    meses = [c for r in renglones for c in r["cajas"] if c["t"][:3].upper() in MESES]
    if len(meses) != 13:
        raise ValueError(f"esperaba 13 meses en el encabezado y encontré {len(meses)}")
    meses.sort(key=lambda c: c["cx"])
    centros = [c["cx"] for c in meses]
    fondo = max(c["y2"] for c in meses)
    # Estas celdas nunca están vacías: lo que no se lee es un "-" pequeño (= 0).
    valores = [0] * 13
    for c in zona:
        if c["cy"] > fondo and es_numero(c["t"]):
            j = mas_cercano(c["cx"], centros)
            if c["conf"] < CONFIANZA_MINIMA:
                descartes.append(f"lectura '{c['t']}' descartada en la columna {meses[j]['t']} "
                                 f"(confianza {c['conf']:.2f}); se toma como '-'")
                continue
            valores[j] = a_numero(c["t"])

    anio, mes = map(int, mes_reporte.split("-"))
    periodos = []
    for k in range(12, -1, -1):
        a, m = anio, mes - k
        while m <= 0:
            a, m = a - 1, m + 12
        periodos.append(f"{a}-{m:02d}")
    return [[p, v] for p, v in zip(periodos, valores)]


def verificar_totales(nombre, mes, filas):
    """Compara la fila TOTAL con la suma del resto, columna por columna."""
    total = next((f for f in filas if f[0].strip().upper() == "TOTAL"), None)
    if total is None:
        return []
    resto = [f for f in filas if f is not total]
    avisos = []
    for j in range(1, len(total)):
        valores = [f[j] for f in resto]
        if total[j] == "" or any(v == "" or isinstance(v, str) for v in valores):
            avisos.append(f"{mes} {nombre}: columna {j} con celdas sin leer")
            continue
        suma = sum(valores)
        es_pct = isinstance(total[j], float)
        if (abs(suma - total[j]) > 0.6) if es_pct else (suma != total[j]):
            avisos.append(f"{mes} {nombre}: columna {j} suma {round(suma, 1)} y el TOTAL dice {total[j]}")
    return avisos


# ---------------------------------------------------------------- principal
def main():
    carpetas = sorted(p for p in CARPETA_OCR.iterdir() if p.is_dir())
    tablas = defaultdict(list)          # nombre -> filas (con mes)
    presencia = defaultdict(dict)       # nombre -> {mes: n filas}
    avisos = []

    for carpeta in carpetas:
        m = re.search(r"reporte-(\d+)-(\d{4})-(\d{2})", carpeta.name)
        mes_reporte = f"{m.group(2)}-{m.group(3)}"
        paginas = sorted(carpeta.glob("pagina-*.json"))
        print(f"\n{carpeta.name}  ({len(paginas)} páginas con OCR)")
        for pagina in paginas:
            for cuadro in encontrar_cuadros(cargar_pagina(pagina)):
                nombre = identificar(cuadro["titulo"])
                print(f"  {pagina.stem}  Cuadro {cuadro['numero']:>2}: {cuadro['titulo']}"
                      + ("" if nombre else "   [no reconocido]"))
                if not nombre:
                    continue
                conf = CUADROS[nombre]
                try:
                    if conf["tipo"] == "meses":
                        descartes = []
                        filas = leer_meses(cuadro["zona"], mes_reporte, descartes)
                        avisos += [f"{mes_reporte} {nombre}: {d}" for d in descartes]
                    else:
                        filas = leer_filas(cuadro["zona"], conf)
                except ValueError as e:
                    avisos.append(f"{mes_reporte} {nombre}: {e}")
                    continue
                tablas[nombre] += [[mes_reporte] + f for f in filas]
                presencia[nombre][mes_reporte] = len(filas)
                avisos += verificar_totales(nombre, mes_reporte, filas)

    meses = sorted({f"{m.group(1)}-{m.group(2)}" for c in carpetas
                    if (m := re.search(r"-(\d{4})-(\d{2})-", c.name))})
    print()
    for nombre, conf in CUADROS.items():
        if set(presencia[nombre]) != set(meses) and not PARCIALES:
            faltan = sorted(set(meses) - set(presencia[nombre]))
            print(f"(sin CSV) {nombre}: falta en {', '.join(faltan)}")
            continue
        destino = CARPETA_SALIDA / f"cuadro_{nombre}.csv"
        with destino.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["mes"] + conf["columnas"])
            w.writerows(tablas[nombre])
        print(f"{destino.relative_to(RAIZ)}: {len(tablas[nombre])} filas")

    # Cuadros mensuales: un mismo periodo aparece en varios reportes y debe coincidir.
    for nombre, conf in CUADROS.items():
        if conf["tipo"] != "meses":
            continue
        por_periodo = defaultdict(dict)
        for mes, periodo, valor in tablas[nombre]:
            por_periodo[periodo][mes] = valor
        for periodo, valores in sorted(por_periodo.items()):
            if len(set(valores.values())) > 1:
                detalle = ", ".join(f"reporte {m}: {v}" for m, v in sorted(valores.items()))
                avisos.append(f"{nombre} {periodo} no coincide entre reportes ({detalle})")

    if avisos:
        print("\nAvisos:")
        for a in avisos:
            print("  " + a)


if __name__ == "__main__":
    main()
