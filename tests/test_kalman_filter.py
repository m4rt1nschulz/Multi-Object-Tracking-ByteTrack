import numpy as np

from src.tracker.kalman_filter import KalmanFilter


def trayectoria_velocidad_constante(n, z0=(100.0, 200.0, 0.4, 150.0), v=(5.0, 1.0, 0.0, 0.2)):
    """Observaciones exactas [cx, cy, a, h] de un objeto con velocidad constante."""
    t = np.arange(n)[:, None]
    return np.asarray(z0) + t * np.asarray(v)


def correr_filtro(kf, observaciones):
    """Inicia con la primera observación y luego hace predict + update en cada frame."""
    mean, cov = kf.initiate(observaciones[0])
    estimaciones = [mean.copy()]
    for z in observaciones[1:]:
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, z)
        estimaciones.append(mean.copy())
    return np.array(estimaciones), cov


def test_dimensiones_de_las_matrices():
    kf = KalmanFilter()
    assert kf.F.shape == (8, 8)
    assert kf.H.shape == (4, 8)


def test_initiate_posicion_igual_a_la_deteccion_y_velocidad_cero():
    kf = KalmanFilter()
    z = np.array([100.0, 200.0, 0.4, 150.0])
    mean, cov = kf.initiate(z)
    np.testing.assert_allclose(mean[:4], z)
    np.testing.assert_allclose(mean[4:], 0.0)
    assert cov.shape == (8, 8)
    np.testing.assert_allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)  # definida positiva


def test_predict_avanza_la_posicion_segun_la_velocidad():
    kf = KalmanFilter()
    mean, cov = kf.initiate([100.0, 200.0, 0.4, 150.0])
    mean[4:] = [5.0, -2.0, 0.0, 1.0]
    nuevo_mean, _ = kf.predict(mean, cov)
    np.testing.assert_allclose(nuevo_mean[:4], [105.0, 198.0, 0.4, 151.0])
    np.testing.assert_allclose(nuevo_mean[4:], mean[4:])  # la velocidad no cambia


def test_predict_aumenta_y_update_reduce_la_incertidumbre():
    kf = KalmanFilter()
    z = np.array([100.0, 200.0, 0.4, 150.0])
    mean, cov = kf.initiate(z)
    traza_inicial = np.trace(cov[:4, :4])

    mean_p, cov_p = kf.predict(mean, cov)
    assert np.trace(cov_p[:4, :4]) > traza_inicial

    _, cov_u = kf.update(mean_p, cov_p, z)
    assert np.trace(cov_u[:4, :4]) < np.trace(cov_p[:4, :4])


def test_update_queda_entre_la_prediccion_y_la_deteccion():
    kf = KalmanFilter()
    mean, cov = kf.initiate([100.0, 200.0, 0.4, 150.0])
    mean, cov = kf.predict(mean, cov)
    z = np.array([110.0, 200.0, 0.4, 150.0])  # la detección está 10 px a la derecha
    nuevo_mean, _ = kf.update(mean, cov, z)
    assert 100.0 < nuevo_mean[0] < 110.0


def test_converge_a_la_velocidad_real_sin_ruido():
    # Con poco ruido de proceso en la velocidad la convergencia es lenta (más suave, pero
    # reacciona más tarde): por eso se dan 150 frames de historia.
    kf = KalmanFilter()
    obs = trayectoria_velocidad_constante(150)
    estimaciones, _ = correr_filtro(kf, obs)
    np.testing.assert_allclose(estimaciones[-1, 4:], [5.0, 1.0, 0.0, 0.2], atol=0.05)
    np.testing.assert_allclose(estimaciones[-1, :4], obs[-1], atol=0.5)


def test_filtra_el_ruido_de_las_observaciones():
    rng = np.random.default_rng(42)
    reales = trayectoria_velocidad_constante(200)
    ruido = rng.normal(0.0, 1.0, reales.shape) * [8.0, 8.0, 0.02, 8.0]
    observaciones = reales + ruido

    estimaciones, _ = correr_filtro(KalmanFilter(), observaciones)

    # Se compara el centro (cx, cy) descartando los primeros frames (transiente)
    error_obs = np.sqrt(np.mean((observaciones[20:, :2] - reales[20:, :2]) ** 2))
    error_kf = np.sqrt(np.mean((estimaciones[20:, :2] - reales[20:, :2]) ** 2))
    assert error_kf < error_obs


def test_solo_prediccion_sigue_al_objeto_durante_una_oclusion():
    """Sin detecciones (oclusión), predict extrapola con la velocidad estimada."""
    kf = KalmanFilter()
    obs = trayectoria_velocidad_constante(170)
    estimaciones, cov = correr_filtro(kf, obs[:150])  # 150 frames con detección
    mean = estimaciones[-1]
    for _ in range(20):                               # 20 frames sin detección
        mean, cov = kf.predict(mean, cov)
    np.testing.assert_allclose(mean[:2], obs[169, :2], atol=2.0)
