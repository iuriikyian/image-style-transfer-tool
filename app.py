import pandas as pd
from datetime import datetime
import streamlit as st
from streamlit_local_storage import LocalStorage


from data_manager import (
    ImageType,
    save_image,
    find_image,
)
from task_manager import save_task_data, run_task, get_task_status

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
            save_image(content_file.read(), content_file.type, ImageType.CONTENT_IMG, session_id, data_dir=DATA_DIR)
        else:
            existing_content_path = find_image(ImageType.CONTENT_IMG, session_id, DATA_DIR)
            if existing_content_path:
                st.image(existing_content_path, width="stretch")

    with style_img_col:
        style_file = st.file_uploader("Style image", type=["png", "jpg", "jpeg"], key=f"style_{st.session_state.uploader_key}")
        if style_file is not None:
            st.image(style_file, width="stretch")
            save_image(style_file.read(), style_file.type, ImageType.STYLE_IMG, session_id, data_dir=DATA_DIR)
        else:
            existing_style_path = find_image(ImageType.STYLE_IMG, session_id, DATA_DIR)
            if existing_style_path:
                st.image(existing_style_path, width="stretch")
            
    with result_img_col:
        st.text("Result image")
        result_placeholder = st.empty()
        download_placeholder = st.empty()

        @st.fragment(run_every=2)
        def render_task_status():
            if not st.session_state.get("task_is_running"):
                result_placeholder.info("Result image will appear here.")
                return

            try:
                status = get_task_status(session_id, data_dir=DATA_DIR)
            except FileNotFoundError:
                result_placeholder.info("Task starting...")
                return

            state = status.get("state")
            progress = status.get("progress")
            if state == "finished":
                st.session_state.task_is_running = False
                result_placeholder.success("Style transfer complete.")
            elif state == "error":
                st.session_state.task_is_running = False
                result_placeholder.error(status.get("message", "Style transfer failed."))
            else:
                result_placeholder.info(f"Processing: {progress} ({state})")

        render_task_status()

with st.container():
    st.subheader("Parameters")
    parameters_col1, parameters_col2 = st.columns(2)
    with parameters_col1:
        pretrained_model = st.selectbox("Pretrained model", ["vgg19", "vgg16"])
        epochs = st.number_input("Transfer epochs", min_value=1, max_value=1000, value=100, step=1)
    with parameters_col2:
        content_weight = st.number_input("Content weight", min_value=0.0, value=1.0, step=0.1)
        style_weight = st.number_input("Style weight", min_value=0.0, value=1e6, step=1.0, format="%.2f")

    has_content_image = content_file is not None or find_image(ImageType.CONTENT_IMG, session_id, DATA_DIR) is not None
    has_style_image = style_file is not None or find_image(ImageType.STYLE_IMG, session_id, DATA_DIR) is not None
    run = st.button("Run style transfer", disabled=not (has_content_image and has_style_image))
    if run:
        save_task_data(
            session_id=session_id,
            params=dict(
                pretrained_model = pretrained_model,
                epochs = epochs,
                content_weight = content_weight,
                style_weight = style_weight
            ),
            data_dir=DATA_DIR
        )
        run_task(session_id, data_dir=DATA_DIR)
        st.session_state.task_is_running = True

with st.container():
    st.subheader("Metrics")
    
    @st.fragment(run_every=2)
    def render_metrics():
        try:
            status = get_task_status(session_id, data_dir=DATA_DIR)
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

