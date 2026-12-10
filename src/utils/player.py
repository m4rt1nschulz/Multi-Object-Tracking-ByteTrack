"""Reproductor de frames con navegación por teclado, para las demos (Kalman, húngaro en modo
tracker, run_tracker.py --show y track_video.py --review).

Las demos precalculan todo antes de mostrar (el Kalman y el tracker son secuenciales: un paso no
se puede "deshacer"); el reproductor solo recorre imágenes ya calculables por índice.

Teclas: espacio reproducir / pausar (al final: repetir), flechas izquierda / derecha (o A / D)
retroceder / avanzar un frame (pausa la reproducción; manteniendo apretado sigue avanzando gracias
a la repetición del teclado), q / ESC salir.
"""

import cv2

# cv2.waitKeyEx entrega códigos distintos para las flechas según el sistema operativo
KEYS_LEFT = {2424832, 65361, 63234, ord("a")}   # flecha izquierda (Windows, Linux, macOS) o A
KEYS_RIGHT = {2555904, 65363, 63235, ord("d")}  # flecha derecha (Windows, Linux, macOS) o D
KEYS_QUIT = {ord("q"), 27}                      # q o ESC
KEY_PLAY = ord(" ")


def navigate(k, paused, key, n_frames):
    """Siguiente (frame, pausado, salir) según la tecla presionada (-1 = ninguna)."""
    last = n_frames - 1
    if key in KEYS_QUIT:
        return k, paused, True
    if key in KEYS_LEFT:
        return max(k - 1, 0), True, False
    if key in KEYS_RIGHT:
        return min(k + 1, last), True, False
    if key == KEY_PLAY:
        if paused and k == last:     # al final, espacio vuelve a reproducir desde el inicio
            return 0, False, False
        return k, not paused, False
    if not paused:                   # reproducción normal; al final queda en pausa
        return (k, True, False) if k == last else (k + 1, False, False)
    return k, paused, False


def status_text(k, paused, n_frames):
    if paused and k == n_frames - 1:
        return "FIN | flechas: frame a frame | espacio: repetir | q: salir"
    if paused:
        return "PAUSA | flechas: frame a frame | espacio: reproducir | q: salir"
    return "espacio: pausa | flechas: frame a frame | q: salir"


def play(render, n_frames, window, delay=33):
    """Muestra render(k, status) para k = 0..n_frames-1 y deja navegar con el teclado."""
    k, paused = 0, False
    while True:
        cv2.imshow(window, render(k, status_text(k, paused, n_frames)))
        key = cv2.waitKeyEx(0 if paused else delay)
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:  # se cerró con la X
            break
        k, paused, quit_ = navigate(k, paused, key, n_frames)
        if quit_:
            break
    cv2.destroyAllWindows()
