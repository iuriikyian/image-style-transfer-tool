from unittest.mock import patch

import pytest

from task_utils import (
    ImageType,
    TaskData,
    find_image,
    get_session_dir,
    load_task_data,
    load_task_status,
    run_task,
    save_image,
    save_task_data,
    save_task_status,
)


def test_get_session_dir():
    assert get_session_dir("session-1", "data") == "data/session-1"


def test_save_and_load_task_data(tmp_path):
    session_dir = str(tmp_path)
    params = dict(
        model="vgg19",
        epochs=10,
        epoch_size=100,
        content_weight=1,
        style_weight=1_000_000,
    )

    save_task_data(session_dir, params)

    assert load_task_data(session_dir) == TaskData(**params)


def test_save_task_data_creates_session_dir(tmp_path):
    session_dir = str(tmp_path / "new-session")

    save_task_data(session_dir, dict(model="vgg19", epochs=1, epoch_size=1, content_weight=1, style_weight=1))

    assert (tmp_path / "new-session" / "task.json").exists()


def test_load_task_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_task_data(str(tmp_path))


def test_save_and_load_task_status(tmp_path):
    session_dir = str(tmp_path)
    status = dict(state="running", progress="1 / 10", metrics=[])

    save_task_status(session_dir, status)

    assert load_task_status(session_dir) == status


def test_load_task_status_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_task_status(str(tmp_path))


@pytest.mark.parametrize(
    "img_type,mime,extension",
    [
        (ImageType.CONTENT_IMG, "image/png", "png"),
        (ImageType.STYLE_IMG, "image/jpeg", "jpg"),
    ],
)
def test_save_and_find_image(tmp_path, img_type, mime, extension):
    session_dir = str(tmp_path)
    img_data = b"fake-image-bytes"

    saved_path = save_image(img_data, mime, img_type, session_dir)

    assert saved_path == str(tmp_path / f"{img_type.value}.{extension}")
    assert find_image(session_dir, img_type) == saved_path
    with open(saved_path, "rb") as f:
        assert f.read() == img_data


def test_find_image_returns_none_when_missing(tmp_path):
    assert find_image(str(tmp_path), ImageType.CONTENT_IMG) is None


def test_run_task_invokes_processor_with_args():
    with patch("task_utils.subprocess.Popen") as mock_popen:
        run_task("session-1", "data")

    mock_popen.assert_called_once()
    args = mock_popen.call_args[0][0]
    assert args[1:] == ["processor.py", "--session_id", "session-1", "--data_dir", "data"]
