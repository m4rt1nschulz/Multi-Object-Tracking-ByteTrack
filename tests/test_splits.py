from src.utils.splits import frames_for_split, half_train_frames, half_val_frames


def test_half_val_ejemplo_n_100():
    assert list(half_train_frames(100)) == list(range(1, 52))   # 1 .. 51
    assert list(half_val_frames(100)) == list(range(52, 101))   # 52 .. 100


def test_half_val_mot17_04():
    val = half_val_frames(1050)
    assert val[0] == 527 and val[-1] == 1050 and len(val) == 524


def test_las_mitades_no_se_solapan_y_cubren_todo():
    for n in [525, 600, 654, 837, 900, 1050]:
        train, val = set(half_train_frames(n)), set(half_val_frames(n))
        assert not train & val
        assert train | val == set(range(1, n + 1))


def test_full():
    assert list(frames_for_split(5, "full")) == [1, 2, 3, 4, 5]
