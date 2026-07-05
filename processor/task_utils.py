import os
import json
import glob
from typing import Any


def load_task(session_dir):
    task_path = os.path.join(session_dir, "task.json")
    with open(task_path) as f:
        return json.load(f)

def find_image(session_dir, img_type):
    matches = glob.glob(os.path.join(session_dir, f"{img_type}.*"))
    return matches[0]

def save_task_status(session_dir, data:dict[str, Any]):
    status_path = os.path.join(session_dir, "status.json")
    with open(status_path, "w") as f:
        json.dump(data, f)

def load_task_status(session_dir):
    status_path = os.path.join(session_dir, "status.json")
    with open(status_path) as f:
        return json.load(f)
