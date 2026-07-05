import json
import os
import subprocess
import sys

PROCESSOR_SCRIPT = os.path.join("processor", "main.py")

def save_task_data(session_id:str, params:dict, data_dir:str):
    session_dir = os.path.join(data_dir, session_id)
    os.makedirs(session_dir, exist_ok=True)

    task_path = os.path.join(session_dir, "task.json")
    with open(task_path, "w") as f:
        json.dump(params, f)

    return task_path

def run_task(session_id:str, data_dir:str):
    return subprocess.Popen([
        sys.executable, PROCESSOR_SCRIPT,
        "--session_id", session_id,
        "--data_dir", data_dir,
    ])
    
def get_task_status(session_id: str, data_dir:str):
    status_path = os.path.join(data_dir, session_id, "status.json")
    with open(status_path) as f:
        return json.load(f)