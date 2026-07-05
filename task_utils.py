from dataclasses import dataclass
from enum import Enum
import json
import glob
import os
import subprocess
import sys
from typing import Any

TASK_FILE = "task.json"
STATUS_FILE = "status.json"

def get_session_dir(session_id: str, data_dir:str) -> str:
    return os.path.join(data_dir, session_id)

# -- task data ---
@dataclass
class TaskData:
    model:str
    epochs:int
    epoch_size:int
    content_weight: int
    style_weight: int

def load_task_data(session_dir) -> TaskData:
    """Load the task parameters (task.json) for a session."""
    task_path = os.path.join(session_dir, TASK_FILE)
    with open(task_path) as f:
        data = json.load(f)
    return TaskData(**data)

def save_task_data(session_dir, params:dict) -> str:
    os.makedirs(session_dir, exist_ok=True)

    task_path = os.path.join(session_dir, TASK_FILE)
    with open(task_path, "w") as f:
        json.dump(params, f)

    return task_path

# -- start task
def run_task(session_id:str, data_dir:str):
    PROCESSOR_SCRIPT = "processor.py"
    return subprocess.Popen([
        sys.executable, PROCESSOR_SCRIPT,
        "--session_id", session_id,
        "--data_dir", data_dir,
    ])

# -- task status ---
def save_task_status(session_dir, data:dict[str, Any]):
    """Write the task's status (status.json) for a session."""
    status_path = os.path.join(session_dir, STATUS_FILE)
    with open(status_path, "w") as f:
        json.dump(data, f)

def load_task_status(session_dir):
    """Load the task's status (status.json) for a session."""
    status_path = os.path.join(session_dir, STATUS_FILE)
    with open(status_path) as f:
        return json.load(f)

# -- task images ---
MIME_TO_EXTENSION = {
    "image/png": "png",
    "image/jpeg": "jpg",
}

class ImageType(Enum):
    CONTENT_IMG = "content"
    STYLE_IMG = "style"
    RESULT_IMG = "result"

def save_image(img_data, img_mime:str, img_type:ImageType, session_dir:str):
    os.makedirs(session_dir, exist_ok=True)

    extension = MIME_TO_EXTENSION[img_mime]
    img_path = os.path.join(session_dir, f"{img_type.value}.{extension}")
    with open(img_path, "wb") as f:
        f.write(img_data)
    return img_path

def find_image(session_dir, img_type):
    """Find the path of the session's image file matching img_type (e.g. "content", "style")."""
    matches = glob.glob(os.path.join(session_dir, f"{img_type.value}.*"))
    return matches[0] if matches else None


