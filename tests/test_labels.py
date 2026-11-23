from citrus.labels import append_label, check, done_indices, image_name, read_labels
from citrus.spec import sample_scene


def test_labels_append_and_resume(tmp_path):
    for i in range(3):
        scene = sample_scene(i, 1)
        (tmp_path / image_name(scene)).write_bytes(b"png")
        append_label(tmp_path, scene)
    assert [r["index"] for r in read_labels(tmp_path)] == [0, 1, 2]
    assert done_indices(tmp_path) == {0, 1, 2}


def test_a_label_without_its_image_is_not_counted_as_done(tmp_path):
    append_label(tmp_path, sample_scene(0, 1))
    assert done_indices(tmp_path) == set()
    assert check(tmp_path)["problems"] == ["missing image 000000.png"]


def test_check_reports_counts(tmp_path):
    for i in range(6):
        scene = sample_scene(i, 1)
        (tmp_path / image_name(scene)).write_bytes(b"png")
        append_label(tmp_path, scene)
    summary = check(tmp_path)
    assert summary["images"] == 6
    assert summary["by_grade"] == {"class_1": 2, "class_2": 2, "reject": 2}
    assert summary["problems"] == []


def test_empty_folder(tmp_path):
    assert read_labels(tmp_path) == []
    assert check(tmp_path)["images"] == 0
