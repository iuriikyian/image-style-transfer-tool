import os
import pandas as pd
from datetime import datetime
import streamlit as st
from streamlit_local_storage import LocalStorage
import dataclasses

from task_utils import (
    load_task_status, 
    get_session_dir,
    save_task_data,
    run_task,
    ImageType,
    save_image,
    find_image,
    TaskData
)

DATA_DIR = "data"
SESSION_ID_KEY = "style-transfer-session-id"

localStorage = LocalStorage()

if "session_id" not in st.session_state:
    session_id = localStorage.getItem(SESSION_ID_KEY)
    if session_id is None:
        session_id = datetime.strftime(datetime.now(), "%Y-%m-%d_%H-%M-%S")
        print(f"created session id: {session_id}")
        localStorage.setItem(SESSION_ID_KEY, session_id)
    st.session_state.session_id = session_id

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

def start_new_session():
    new_session_id = datetime.strftime(datetime.now(), "%Y-%m-%d_%H-%M-%S")
    localStorage.setItem(SESSION_ID_KEY, new_session_id)
    st.session_state.session_id = new_session_id
    st.session_state.task_is_running = False
    st.session_state.uploader_key += 1

session_id = st.session_state.session_id

session_dir = get_session_dir(session_id, DATA_DIR)

st.set_page_config(page_title="Image Style Transfer", layout="wide")
st.title("Image Style Transfer")

with st.container():
    session_col, new_session_col = st.columns([4, 1])
    with session_col:
        st.write(f"session_id: {session_id}")
    with new_session_col:
        st.button("Start new session", on_click=start_new_session)

    st.subheader("Images")

    content_img_col, style_img_col, result_img_col = st.columns(3)
    with content_img_col:
        content_file = st.file_uploader("Content image", type=["png", "jpg", "jpeg"], key=f"content_{st.session_state.uploader_key}")
        if content_file is not None:
            st.image(content_file, width="stretch")
            save_image(content_file.read(), content_file.type, ImageType.CONTENT_IMG, session_dir)
        else:
            existing_content_path = find_image(session_dir, ImageType.CONTENT_IMG)
            if existing_content_path:
                st.image(existing_content_path, width="stretch")

    with style_img_col:
        style_file = st.file_uploader("Style image", type=["png", "jpg", "jpeg"], key=f"style_{st.session_state.uploader_key}")
        if style_file is not None:
            st.image(style_file, width="stretch")
            save_image(style_file.read(), style_file.type, ImageType.STYLE_IMG, session_dir)
        else:
            existing_style_path = find_image(session_dir, ImageType.STYLE_IMG)
            if existing_style_path:
                st.image(existing_style_path, width="stretch")
            
    with result_img_col:
        st.text("Result image")
        result_placeholder = st.empty()

        @st.fragment(run_every=2)
        def render_task_status():
            try:
                status = load_task_status(session_dir)
            except FileNotFoundError:
                result_placeholder.info("Result image will appear here.")
                return

            state = status.get("state")
            progress = status.get("progress")
            metrics = status.get("metrics")

            if state in ("finished", "error"):
                st.session_state.task_is_running = False

            if metrics:
                last_epoch = metrics[-1]
                img_path = os.path.join(session_dir, last_epoch["target_image"])
                caption = "Style transfer complete." if state == "finished" else f"Processing: {progress} ({state})"
                result_placeholder.image(img_path, caption=caption, width="stretch")
                with open(img_path, "rb") as f:
                    st.download_button(
                        "Download result image",
                        data=f.read(),
                        file_name=os.path.basename(img_path),
                        mime="image/png",
                        key=f"download_{last_epoch['epoch']}",
                    )
            elif state == "error":
                result_placeholder.error(status.get("message", "Style transfer failed."))
            else:
                result_placeholder.info(f"Processing: {progress} ({state})")

        render_task_status()

with st.container():
    st.subheader("Parameters")
    parameters_col1, parameters_col2 = st.columns(2)
    with parameters_col1:
        pretrained_model = st.selectbox("Pretrained model", ["vgg19",])
        epochs = st.number_input("Transfer epochs", min_value=1, max_value=100, value=10, step=1)
        epoch_size = st.number_input("Epoch size", min_value=10, max_value=500, value=100, step=10)
    with parameters_col2:
        content_weight = int(st.number_input("Content weight", min_value=1, value=1, step=1))
        style_weight = int(st.number_input("Style weight", min_value=1, value=1000000, step=1, format="%d"))

    has_content_image = content_file is not None or find_image(session_dir, ImageType.CONTENT_IMG) is not None
    has_style_image = style_file is not None or find_image(session_dir, ImageType.STYLE_IMG) is not None
    run = st.button("Run style transfer", disabled=not (has_content_image and has_style_image))
    if run:
        save_task_data(
            session_dir,
            params=dataclasses.asdict(TaskData(
                model = pretrained_model,
                epochs = epochs,
                epoch_size=epoch_size,
                content_weight = content_weight,
                style_weight = style_weight
            ))
        )
        run_task(session_id, data_dir=DATA_DIR)
        st.session_state.task_is_running = True

with st.container():
    st.subheader("Metrics")
    
    @st.fragment(run_every=2)
    def render_metrics():
        try:
            status = load_task_status(session_dir)
        except FileNotFoundError:
            return
        metrics = status.get("metrics")
        data_col, chart_col = st.columns(2)
        if metrics:
            dfMetrics = pd.DataFrame.from_records(metrics)
            with data_col:
                st.dataframe(dfMetrics)
            
            with chart_col:
                st.line_chart(dfMetrics, x="epoch", y="loss")
                st.line_chart(dfMetrics, x="epoch", y="content_loss")
                st.line_chart(dfMetrics, x="epoch", y="style_loss")

    render_metrics()            

