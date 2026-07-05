#!/bin/bash
# test script to run prosessing manually
export SESSION_ID="2026-07-05_13-42-21"
export DATA_DIR=data
cd ..
python processor.py --session_id $SESSION_ID --data_dir data