import sys
from unittest.mock import patch

from processor import main, parse_args, run_processing


def test_parse_args():
    argv = ["processor.py", "--session_id", "session-1", "--data_dir", "data"]
    with patch.object(sys, "argv", argv):
        args = parse_args()

    assert args.session_id == "session-1"
    assert args.data_dir == "data"


def test_run_processing_calls_process():
    with patch("processor.process") as mock_process:
        run_processing("session-1", "data/session-1")

    mock_process.assert_called_once_with("data/session-1", "session-1")


def test_main_builds_session_dir_and_runs_processing():
    argv = ["processor.py", "--session_id", "session-1", "--data_dir", "data"]
    with patch.object(sys, "argv", argv), patch("processor.run_processing") as mock_run_processing:
        main()

    mock_run_processing.assert_called_once_with("session-1", "data/session-1")
