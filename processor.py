import argparse
import os

from style_transfer.vgg19_model import process

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_id", required=True)
    parser.add_argument("--data_dir", required=True)
    return parser.parse_args()

def run_processing(session_id, session_dir:str):
    process(session_dir, session_id)

def main():
    args = parse_args()
    session_dir = os.path.join(args.data_dir, args.session_id)
    run_processing(args.session_id, session_dir)

if __name__ == "__main__":
    main()
