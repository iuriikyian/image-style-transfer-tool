import numpy as np
from time import sleep
from task_utils import save_task_status

def process(session_dir, session_id):
    """test dummy processing"""
    records = []
    for i in range(10):
        records.append(dict(
            epoch=i+1,
            content_loss=np.random.normal(),
            style_loss=np.random.normal(),
            loss=np.random.normal()
        ))
        save_task_status(session_dir, dict(
            session_id = session_id,
            state="running",
            progress=f"{i+1} / 10",
            metrics=records
        ))
        sleep(5)
