import argparse
import os
from time import sleep

from task_utils import load_task_data, find_image, save_task_status, load_task_status
from style_transfer.dummy import process as dummy_processing

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_id", required=True)
    parser.add_argument("--data_dir", required=True)
    return parser.parse_args()

def run_processing(session_id, content_path, style_path, params, session_dir):
    save_task_status(session_dir, dict(
        session_id = session_id,
        state="running",
        metrics=[]
    ))
    dummy_processing(session_dir, session_id)
    sleep(5)
    status = load_task_status(session_dir)
    status["state"]="finished"
    save_task_status(session_dir, status)

def main():
    args = parse_args()
    session_dir = os.path.join(args.data_dir, args.session_id)

    params = load_task_data(session_dir)
    content_path = find_image(session_dir, "content")
    style_path = find_image(session_dir, "style")

    run_processing(args.session_id, content_path, style_path, params, session_dir)


if __name__ == "__main__":
    main()
