"""Tests de comportamiento de SORT y BYTE con escenarios sintéticos."""

import numpy as np
import pytest

from src.tracker.byte_tracker import BYTETracker
from src.tracker.sort import SORTTracker
from src.tracker.track import Track, TrackState
from src.tracker.kalman_filter import KalmanFilter


def caja(frame, x0=100.0, y0=100.0, vx=3.0, w=40.0, h=100.0):
    """Caja xyxy de un objeto que se mueve a velocidad constante en x."""
    x = x0 + vx * frame
    return [x, y0, x + w, y0 + h]


def det(frame, score=0.9, **kw):
    return np.array([[*caja(frame, **kw), score]])


def sin_dets():
    return np.empty((0, 5))


def correr(tracker, detecciones_por_frame):
    """Devuelve la salida del tracker en cada frame."""
    return [tracker.update(d) for d in detecciones_por_frame]


def ids(salida):
    return sorted(int(i) for i in salida[:, 4])


TRACKERS = [SORTTracker, BYTETracker]


# ------------------------------------------------------------ ciclo de vida
@pytest.mark.parametrize("Tracker", TRACKERS)
def test_un_objeto_conserva_su_id(Tracker):
    salidas = correr(Tracker(), [det(f) for f in range(50)])
    assert all(ids(s) == [1] for s in salidas)


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_dos_objetos_tienen_ids_distintos_y_estables(Tracker):
    frames = [np.vstack([det(f), det(f, y0=400)]) for f in range(50)]
    salidas = correr(Tracker(), frames)
    assert all(ids(s) == [1, 2] for s in salidas)
    # el id 1 sigue siendo el objeto de arriba al final
    arriba = salidas[-1][salidas[-1][:, 1] < 200]
    assert int(arriba[0, 4]) == 1


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_oclusion_corta_conserva_el_id(Tracker):
    frames = [det(f) for f in range(30)] + [sin_dets()] * 10 + [det(f) for f in range(40, 60)]
    salidas = correr(Tracker(), frames)
    assert all(len(s) == 0 for s in salidas[30:40])   # perdido: no se reporta
    assert all(ids(s) == [1] for s in salidas[40:])   # reaparece con el mismo id


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_oclusion_larga_genera_id_nuevo(Tracker):
    frames = [det(f) for f in range(30)] + [sin_dets()] * 40 + [det(f) for f in range(70, 80)]
    salidas = correr(Tracker(), frames)
    assert ids(salidas[-1]) == [2]


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_track_nuevo_se_reporta_desde_su_segunda_deteccion(Tracker):
    # frame 1 vacío para que no aplique la regla del primer frame
    salidas = correr(Tracker(), [sin_dets(), det(1), det(2), det(3)])
    assert len(salidas[1]) == 0          # primera aparición: NEW, no se reporta
    assert ids(salidas[2]) == [1]        # confirmado


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_falso_positivo_de_un_frame_no_se_reporta_nunca(Tracker):
    salidas = correr(Tracker(), [sin_dets(), det(1), sin_dets(), sin_dets()])
    assert all(len(s) == 0 for s in salidas)


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_en_el_primer_frame_los_tracks_se_reportan_de_inmediato(Tracker):
    assert ids(Tracker().update(det(0))) == [1]


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_detecciones_bajo_el_umbral_no_crean_tracks(Tracker):
    salidas = correr(Tracker(), [det(f, score=0.4) for f in range(20)])
    assert all(len(s) == 0 for s in salidas)


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_formato_de_salida(Tracker):
    salida = Tracker().update(det(0, score=0.9))
    assert salida.shape == (1, 6)
    np.testing.assert_allclose(salida[0, :4], caja(0), atol=1e-6)
    assert salida[0, 5] == pytest.approx(0.9)


# ------------------------------------------------ diferencia SORT vs BYTE
def escenario_figura_2():
    """Fig. 2 del paper: la detección de un objeto baja a score 0.4 por oclusión."""
    return [det(f, 0.9) for f in range(10)] + [det(f, 0.4) for f in range(10, 15)] + \
           [det(f, 0.9) for f in range(15, 25)]


def test_byte_mantiene_el_track_con_detecciones_bajas():
    salidas = correr(BYTETracker(), escenario_figura_2())
    assert all(ids(s) == [1] for s in salidas)  # nunca se pierde


def test_sort_pierde_el_track_con_detecciones_bajas():
    salidas = correr(SORTTracker(), escenario_figura_2())
    assert all(len(s) == 0 for s in salidas[10:15])  # descarta las de score 0.4
    assert ids(salidas[-1]) == [1]                    # lo recupera después (< 30 frames)


def test_byte_registra_las_detecciones_bajas_que_usa():
    tracker = BYTETracker()
    for f in range(10):
        tracker.update(det(f, 0.9))
    assert len(tracker.last_used_low) == 0
    lejana = np.array([[*caja(10, y0=600), 0.3]])            # baja y lejos: no se usa
    tracker.update(np.vstack([det(10, 0.4), lejana]))
    assert len(tracker.last_used_low) == 1
    assert tracker.last_used_low[0, 4] == pytest.approx(0.4)


def test_byte_deteccion_baja_sin_track_no_crea_track():
    salidas = correr(BYTETracker(), [sin_dets()] + [det(f, score=0.4) for f in range(1, 20)])
    assert all(len(s) == 0 for s in salidas)


def test_byte_ignora_detecciones_bajo_tau_low():
    frames = [det(f, 0.9) for f in range(10)] + [det(f, 0.05) for f in range(10, 15)]
    salidas = correr(BYTETracker(low_thresh=0.1), frames)
    assert all(len(s) == 0 for s in salidas[10:15])  # 0.05 < τ_low: se descarta como fondo


def escenario_track_perdido_y_deteccion_baja():
    """El objeto desaparece 5 frames (track LOST) y luego solo aparece una detección baja."""
    return [det(f, 0.9) for f in range(10)] + [sin_dets()] * 5 + [det(f, 0.4) for f in range(15, 18)]


def test_byte_no_revive_tracks_perdidos_con_detecciones_bajas():
    salidas = correr(BYTETracker(), escenario_track_perdido_y_deteccion_baja())
    assert all(len(s) == 0 for s in salidas[15:])


def test_byte_con_second_assoc_lost_si_los_revive():
    salidas = correr(BYTETracker(second_assoc_lost=True), escenario_track_perdido_y_deteccion_baja())
    assert all(ids(s) == [1] for s in salidas[15:])


def test_byte_deteccion_baja_no_confirma_un_track_nuevo():
    # track NEW (creado en el frame 1) seguido solo por detecciones bajas: no se confirma
    salidas = correr(BYTETracker(), [sin_dets(), det(1, 0.9)] + [det(f, 0.4) for f in range(2, 6)])
    assert all(len(s) == 0 for s in salidas)


def test_byte_deteccion_baja_lejana_no_se_asocia():
    frames = [det(f, 0.9) for f in range(10)] + [det(f, 0.4, y0=600) for f in range(10, 15)]
    salidas = correr(BYTETracker(), frames)
    assert all(len(s) == 0 for s in salidas[10:15])  # la baja está lejos: el track queda LOST


# ------------------------------------------------------------------ Track
def test_track_perdido_mucho_tiempo_no_llega_a_altura_negativa():
    kf = KalmanFilter()
    track = Track(1, [100, 100, 140, 200], 0.9, 1, kf, confirmed=True)
    track.mean[7] = -20.0  # el alto venía bajando rápido
    track.mark_missed(2, max_lost=1000)
    assert track.state == TrackState.LOST
    for _ in range(200):
        track.predict()
    assert track.mean[3] >= Track.MIN_HEIGHT


# ------------------------------------------- registro de asociaciones (visualización)
def test_sort_registra_una_asociacion_con_la_caja_predicha():
    tracker = SORTTracker()
    for f in range(10):
        tracker.update(det(f, 0.9))
    prediccion = tracker.tracks[0].kalman.predict(tracker.tracks[0].mean, tracker.tracks[0].cov)[0]
    tracker.update(det(10, 0.9))
    assert len(tracker.last_associations) == 1
    a = tracker.last_associations[0]
    assert a["track_ids"] == [1] and a["matches"].tolist() == [[0, 0]]
    # la caja registrada es la predicha (antes de corregir con la detección)
    from src.utils.boxes import xyah_to_xyxy
    np.testing.assert_allclose(a["track_boxes"][0], xyah_to_xyxy(prediccion[:4]))


def test_byte_registra_las_dos_asociaciones():
    tracker = BYTETracker()
    for f in range(10):
        tracker.update(det(f, 0.9))
    tracker.update(det(10, 0.4))                 # el objeto queda con detección baja
    primera, segunda = tracker.last_associations
    assert len(primera["matches"]) == 0 and primera["unmatched_tracks"] == [0]
    assert segunda["matches"].tolist() == [[0, 0]]
    assert segunda["detections"][0, 4] == pytest.approx(0.4)



# ------------------------------------------------------------- casos borde (revisión final)
@pytest.mark.parametrize("Tracker", TRACKERS)
def test_frame_sin_detecciones_con_apariencia_no_falla(Tracker):
    tracker = Tracker(use_appearance=True)
    emb = np.ones((1, 8)) / np.sqrt(8)
    for f in range(5):
        tracker.update(det(f), embeddings=emb)
    salida = tracker.update(sin_dets(), embeddings=np.empty((0, 8)))   # antes: ValueError
    assert len(salida) == 0                                             # el track pasa a LOST
    assert ids(tracker.update(det(6), embeddings=emb)) == [1]           # y se recupera


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_detecciones_degeneradas_se_ignoran(Tracker):
    tracker = Tracker()
    plana = np.array([[100.0, 100.0, 140.0, 100.0, 0.95]])             # alto 0
    assert len(tracker.update(plana)) == 0
    assert len(tracker.tracks) == 0                                     # no crea un track con NaN
    salidas = correr(tracker, [det(f) for f in range(1, 10)])
    assert ids(salidas[-1]) == [1] and np.isfinite(salidas[-1]).all()


def test_embeddings_desalineados_dan_error_claro():
    tracker = SORTTracker(use_appearance=True)
    with pytest.raises(ValueError):
        tracker.update(det(0), embeddings=np.ones((2, 8)))
