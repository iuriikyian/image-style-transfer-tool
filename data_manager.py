import glob
import json
import os
from enum import Enum

MIME_TO_EXTENSION = {
    "image/png": "png",
    "image/jpeg": "jpg",
}

class ImageType(Enum):
    CONTENT_IMG = "content"
    STYLE_IMG = "style"
    RESULT_IMG = "result"

def save_image(img_data, img_mime:str, img_type:ImageType, session_id:str, data_dir:str):
    session_dir = os.path.join(data_dir, session_id)
    os.makedirs(session_dir, exist_ok=True)

    extension = MIME_TO_EXTENSION[img_mime]
    img_path = os.path.join(session_dir, f"{img_type.value}.{extension}")
    with open(img_path, "wb") as f:
        f.write(img_data)

    return img_path

def find_image(img_type:ImageType, session_id:str, data_dir:str):
    session_dir = os.path.join(data_dir, session_id)
    matches = glob.glob(os.path.join(session_dir, f"{img_type.value}.*"))
    return matches[0] if matches else None

