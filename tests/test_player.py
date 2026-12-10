from src.utils.player import navigate

IZQ, DER, ESPACIO, Q = 2424832, 2555904, ord(" "), ord("q")
N = 5


def test_reproduce_solo_y_se_pausa_al_final():
    assert navigate(0, False, -1, N) == (1, False, False)
    assert navigate(4, False, -1, N) == (4, True, False)


def test_flechas_pausan_y_mueven_un_frame():
    assert navigate(2, False, DER, N) == (3, True, False)
    assert navigate(2, False, IZQ, N) == (1, True, False)
    assert navigate(2, True, ord("d"), N) == (3, True, False)   # A / D como respaldo
    assert navigate(2, True, ord("a"), N) == (1, True, False)


def test_no_se_sale_de_los_bordes():
    assert navigate(0, True, IZQ, N) == (0, True, False)
    assert navigate(4, True, DER, N) == (4, True, False)


def test_mantener_apretado_sigue_avanzando():
    k, paused = 0, True
    for _ in range(3):                      # la repetición del teclado = eventos repetidos
        k, paused, _ = navigate(k, paused, DER, N)
    assert (k, paused) == (3, True)


def test_espacio_reanuda_y_al_final_repite():
    assert navigate(2, True, ESPACIO, N) == (2, False, False)
    assert navigate(4, True, ESPACIO, N) == (0, False, False)
    assert navigate(2, True, -1, N) == (2, True, False)         # en pausa sin tecla no cambia


def test_q_y_esc_salen():
    assert navigate(2, False, Q, N)[2] and navigate(2, False, 27, N)[2]
