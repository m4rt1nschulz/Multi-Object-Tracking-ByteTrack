import cv2
import numpy as np

from src.cmc.camera_motion import CameraMotionEstimator, warp_state
from src.tracker.kalman_filter import KalmanFilter


def estado_ejemplo():
    kf = KalmanFilter()
    mean, cov = kf.initiate([500.0, 300.0, 0.4, 150.0])
    mean[4:] = [3.0, -1.0, 0.0, 0.5]
    return mean, cov


def test_homografia_identidad_no_cambia_el_estado():
    mean, cov = estado_ejemplo()
    new_mean, new_cov = warp_state(mean, cov, np.eye(3))
    np.testing.assert_allclose(new_mean, mean)
    np.testing.assert_allclose(new_cov, cov)


def test_traslacion_mueve_el_centro_y_no_cambia_velocidad_ni_alto():
    mean, cov = estado_ejemplo()
    H = np.array([[1, 0, 25], [0, 1, -10], [0, 0, 1]], float)
    new_mean, _ = warp_state(mean, cov, H)
    np.testing.assert_allclose(new_mean[:2], [525.0, 290.0])
    np.testing.assert_allclose(new_mean[2:], mean[2:])


def test_zoom_escala_alto_y_velocidades():
    mean, cov = estado_ejemplo()
    H = np.diag([2.0, 2.0, 1.0])  # la cámara se acerca: todo se ve el doble de grande
    new_mean, new_cov = warp_state(mean, cov, H)
    np.testing.assert_allclose(new_mean[:2], [1000.0, 600.0])
    assert new_mean[2] == mean[2]                       # la razón de aspecto no cambia
    np.testing.assert_allclose(new_mean[3], 300.0)      # alto x2
    np.testing.assert_allclose(new_mean[4:6], [6.0, -2.0])
    np.testing.assert_allclose(new_cov[0, 0], 4 * cov[0, 0])


def imagen_texturada(seed=0, size=(480, 640)):
    rng = np.random.default_rng(seed)
    img = (rng.random(size) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_estimador_recupera_una_traslacion_conocida():
    img = imagen_texturada()
    M = np.float32([[1, 0, 12], [0, 1, -7]])  # la cámara se mueve: la imagen se corre (12, -7) px
    img2 = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)

    est = CameraMotionEstimator(downscale=1.0)
    np.testing.assert_allclose(est.estimate(img), np.eye(3))  # primer frame: identidad
    H = est.estimate(img2)
    punto = H @ np.array([320.0, 240.0, 1.0])
    np.testing.assert_allclose(punto[:2] / punto[2], [332.0, 233.0], atol=1.0)


def test_estimador_devuelve_identidad_si_no_hay_textura():
    plano = np.full((240, 320, 3), 128, np.uint8)
    est = CameraMotionEstimator()
    est.estimate(plano)
    np.testing.assert_allclose(est.estimate(plano), np.eye(3))


def test_estimador_guarda_los_puntos_emparejados_para_visualizar():
    img = imagen_texturada()
    M = np.float32([[1, 0, 12], [0, 1, -7]])
    img2 = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
    est = CameraMotionEstimator(downscale=2.0)
    est.estimate(img)
    assert est.last_match is None                      # primer frame: no hay con qué emparejar
    est.estimate(img2)
    m = est.last_match
    assert m["src"].shape == m["dst"].shape and len(m["inliers"]) == len(m["src"])
    # los puntos aceptados por RANSAC siguen la traslación, en píxeles de la imagen original
    desplazamiento = np.median(m["dst"][m["inliers"]] - m["src"][m["inliers"]], axis=0)
    np.testing.assert_allclose(desplazamiento, [12, -7], atol=1.5)
