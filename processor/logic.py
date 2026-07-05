import numpy as np
import pandas as pd
from time import sleep
from task_utils import save_task_status

def dummy_processing(session_dir, session_id):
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
