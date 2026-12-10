"""Tests de las extensiones de la Parte 2 en los trackers: CMC y apariencia."""

import numpy as np
import pytest

from src.tracker.byte_tracker import BYTETracker
from src.tracker.sort import SORTTracker

TRACKERS = [SORTTracker, BYTETracker]


def caja(x, y=100.0, w=40.0, h=100.0, score=0.9):
    return [x, y, x + w, y + h, score]


def traslacion(dx, dy=0.0):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


# ------------------------------------------------------------------ CMC
@pytest.mark.parametrize("Tracker", TRACKERS)
def test_sin_cmc_un_movimiento_brusco_de_camara_cambia_el_id(Tracker):
    tracker = Tracker()
    for _ in range(20):
        tracker.update(np.array([caja(300)]))   # persona quieta
    # la cámara gira de golpe: la persona aparece 60 px a la izquierda (IoU = 0 con la predicción)
    tracker.update(np.array([caja(240)]))
    salida = tracker.update(np.array([caja(240)]))
    assert int(salida[0, 4]) != 1


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_con_cmc_el_movimiento_de_camara_conserva_el_id(Tracker):
    tracker = Tracker()
    for _ in range(20):
        tracker.update(np.array([caja(300)]), H=np.eye(3))
    salida = tracker.update(np.array([caja(240)]), H=traslacion(-60))
    assert len(salida) == 1 and int(salida[0, 4]) == 1


# ----------------------------------------------------------- apariencia
def escenario_cruce():
    """Dos personas lado a lado (A a la izquierda, B a la derecha) que se cruzan.

    Cada una avanza 25 px hacia la otra (quedan cruzadas: A en x=125, B en x=115) y se quedan
    ahí. En el frame del cruce el IoU prefiere el intercambio (A-dB = B-dA = 0.45 >
    A-dA = B-dB = 0.23): sin apariencia hay un cambio de identidad. Los embeddings de A y B son
    distintos y lo evitan.
    """
    e_a, e_b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    frames = [(np.array([caja(100), caja(140)]), np.array([e_a, e_b])) for _ in range(10)]
    frames += [(np.array([caja(125), caja(115)]), np.array([e_a, e_b])) for _ in range(6)]
    return frames


def id_del_objeto_de_la_derecha(salida):
    """Al final A está a la derecha (x=125 > 115): su id debería seguir siendo 1."""
    return int(salida[np.argmax(salida[:, 0]), 4])


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_sin_apariencia_el_cruce_produce_cambio_de_identidad(Tracker):
    tracker = Tracker()
    for dets, emb in escenario_cruce():
        salida = tracker.update(dets, embeddings=emb)  # use_appearance=False: se ignoran
    assert len(salida) == 2
    assert id_del_objeto_de_la_derecha(salida) == 2  # A terminó con el id de B


@pytest.mark.parametrize("Tracker", TRACKERS)
def test_con_apariencia_el_cruce_conserva_las_identidades(Tracker):
    tracker = Tracker(use_appearance=True, appearance_weight=0.5)
    for dets, emb in escenario_cruce():
        salida = tracker.update(dets, embeddings=emb)
    assert len(salida) == 2
    assert id_del_objeto_de_la_derecha(salida) == 1


def test_byte_segunda_asociacion_ignora_la_apariencia():
    """Una detección baja con embedding muy distinto igual se asocia en la 2ª etapa (solo IoU)."""
    tracker = BYTETracker(use_appearance=True)
    for _ in range(10):
        tracker.update(np.array([caja(100)]), embeddings=np.array([[1.0, 0.0]]))
    salida = tracker.update(np.array([caja(101, score=0.4)]), embeddings=np.array([[0.0, 1.0]]))
    assert len(salida) == 1 and int(salida[0, 4]) == 1
