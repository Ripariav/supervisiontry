"""Cámara de portón: detecta personas (y carros) cerca del portón usando YOLO + Supervision.

Uso:
    uv run porton_cam.py --source 0                      # webcam local
    uv run porton_cam.py --source http://192.168.1.50:8080/video   # celular con app "IP Webcam"
    uv run porton_cam.py --source video.mp4              # probar con un video
    uv run porton_cam.py --source 0 --draw-zone          # dibujar la zona del portón con clics

Teclas: q = salir. En modo --draw-zone: clic izq. agrega punto, clic der. borra, ENTER guarda.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

ZONE_FILE = Path("zona.json")
CAPTURAS = Path("capturas")

# Clases COCO que nos interesan: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck
CLASES = {0: "persona", 1: "bici", 2: "carro", 3: "moto", 5: "bus", 7: "camion"}


def abrir_fuente(source: str) -> cv2.VideoCapture:
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"No pude abrir la fuente de video: {source}")
    return cap


def dibujar_zona(cap: cv2.VideoCapture) -> None:
    """Herramienta interactiva: clic para marcar el polígono del portón."""
    puntos: list[list[int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            puntos.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and puntos:
            puntos.pop()

    cv2.namedWindow("dibujar zona")
    cv2.setMouseCallback("dibujar zona", on_mouse)
    print("Clic izquierdo: agregar punto | clic derecho: deshacer | ENTER: guardar | q: cancelar")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if len(puntos) >= 2:
            cv2.polylines(frame, [np.array(puntos)], False, (0, 255, 255), 2)
        for p in puntos:
            cv2.circle(frame, tuple(p), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"puntos: {len(puntos)} (min 3)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("dibujar zona", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 13 and len(puntos) >= 3:  # ENTER
            ZONE_FILE.write_text(json.dumps(puntos))
            print(f"Zona guardada en {ZONE_FILE}")
            break
    cv2.destroyAllWindows()


def cargar_zona(frame_wh: tuple[int, int]) -> np.ndarray:
    if ZONE_FILE.exists():
        return np.array(json.loads(ZONE_FILE.read_text()))
    # Zona por defecto: franja inferior del cuadro (lo más cercano a la cámara)
    w, h = frame_wh
    return np.array([[0, int(h * 0.55)], [w, int(h * 0.55)], [w, h], [0, h]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="0", help="índice de webcam, URL RTSP/HTTP o archivo de video")
    ap.add_argument("--model", default="yolo11n.pt", help="modelo YOLO (se descarga solo)")
    ap.add_argument("--conf", type=float, default=0.4, help="confianza mínima")
    ap.add_argument("--cooldown", type=float, default=10.0, help="segundos entre capturas de alerta")
    ap.add_argument("--draw-zone", action="store_true", help="dibujar la zona del portón y salir")
    args = ap.parse_args()

    cap = abrir_fuente(args.source)
    if args.draw_zone:
        dibujar_zona(cap)
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    model = YOLO(args.model)
    tracker = sv.ByteTrack()
    zona = sv.PolygonZone(polygon=cargar_zona((w, h)))

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    zone_annotator = sv.PolygonZoneAnnotator(zone=zona, color=sv.Color.YELLOW, thickness=2)

    CAPTURAS.mkdir(exist_ok=True)
    ultima_alerta = 0.0
    ids_avisados: set[int] = set()

    print("Vigilando el portón... (q para salir)")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model(frame, conf=args.conf, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[np.isin(detections.class_id, list(CLASES))]
        detections = tracker.update_with_detections(detections)

        en_zona = detections[zona.trigger(detections)]

        # Alerta: hay una persona nueva dentro de la zona y pasó el cooldown
        personas = en_zona[en_zona.class_id == 0]
        nuevos = [tid for tid in (personas.tracker_id or []) if tid not in ids_avisados]
        if len(nuevos) and time.time() - ultima_alerta > args.cooldown:
            ultima_alerta = time.time()
            ids_avisados.update(nuevos)
            nombre = CAPTURAS / f"alerta_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(str(nombre), frame)
            print(f"[ALERTA] Persona cerca del portón -> {nombre}")

        labels = [
            f"#{tid} {CLASES.get(cid, '?')} {conf:.0%}"
            for tid, cid, conf in zip(detections.tracker_id, detections.class_id, detections.confidence)
        ]
        frame = box_annotator.annotate(frame, detections)
        frame = label_annotator.annotate(frame, detections, labels=labels)
        frame = zone_annotator.annotate(frame)
        cv2.putText(frame, f"en zona: {len(en_zona)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.imshow("porton-cam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
