#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""
TrustRAG Studio: Gradio UI for document upload and RAG chat.

Everything machine-specific (models, endpoints, keys, paths, host/port) comes
from a config file plus environment variables; see ``configs/`` and
``.env.example``.

    python app.py                              # configs/online.json (default)
    python app.py --config configs/local.json  # local models
    TRUSTRAG_CONFIG=my.json python app.py
"""
import argparse
import inspect
import os
import shutil
from datetime import datetime
from typing import List, Optional

import gradio as gr
import pandas as pd
from loguru import logger

from trustrag.applications.rag_app import RagApplication
from trustrag.config import Settings, load_settings

# Gradio 4/5 need type="messages" for OpenAI-style history; Gradio 6 made it the only format.
_CHATBOT_KWARGS = {"type": "messages"} if "type" in inspect.signature(gr.Chatbot.__init__).parameters else {}

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "online.json")
IGNORE_FILE_LIST = {".DS_Store"}
MAX_JUDGE_CHECKBOXES = 5


def shorten_label(text: str, max_length: int = 10) -> str:
    if len(text) > 2 * max_length:
        return text[:max_length] + "..." + text[-max_length:]
    return text


def _tz(settings: Settings):
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(settings.app.timezone)
    except Exception:
        return None


def build_demo(application: RagApplication) -> gr.Blocks:
    settings = application.settings
    tz = _tz(settings)
    docs_dir = settings.paths.docs_dir

    # Model selector: label -> profile name ("default" is settings.llm).
    model_choices = {settings.llm.label or settings.llm.model: "default"}
    for name, profile in settings.llm_profiles.items():
        model_choices[profile.label or name] = name

    # ------------------------------------------------------------- corpus tab
    def now() -> str:
        return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")

    def upload_knowledge(files, chunk_size):
        if not files:
            yield [gr.update(visible=False),
                   gr.update(visible=True, value="No file selected. Please choose at least one file.")]
            return
        os.makedirs(docs_dir, exist_ok=True)
        result = {"Info": ["StartTime", "EndTime", "Status", "Chunks"]}
        failures = []
        for file in files:
            file_name = os.path.basename(file.name)
            if file_name in IGNORE_FILE_LIST:
                continue
            start = now()
            dest_path = os.path.join(docs_dir, file_name)
            try:
                shutil.copy2(file.name, dest_path)
                response = application.add_document(dest_path, chunk_size=int(chunk_size))
            except Exception as e:  # copying failed
                response = {"status": "failed", "error": str(e)}
            if response["status"] != "completed":
                failures.append(f"{file_name}: {response.get('error', 'unknown error')}")
            result[file_name] = [start, now(), response["status"], response.get("chunks", 0)]
            yield [gr.update(visible=True, value=pd.DataFrame(result)), gr.update(visible=False)]
        message = "Upload failed: " + "; ".join(failures) if failures else "Upload success"
        yield [gr.update(visible=True, value=pd.DataFrame(result)), gr.update(visible=True, value=message)]

    def clear_files():
        return [gr.update(visible=False, value=pd.DataFrame()), gr.update(visible=False, value="")]

    def list_documents() -> pd.DataFrame:
        rows = []
        for path in application.list_document_files():
            stats = os.stat(path)
            rows.append({
                "Filename": os.path.basename(path),
                "Size(KB)": round(stats.st_size / 1024, 2),
                "CreateTime": datetime.fromtimestamp(stats.st_ctime, tz).strftime("%Y-%m-%d %H:%M:%S"),
                "UpdateTime": datetime.fromtimestamp(stats.st_mtime, tz).strftime("%Y-%m-%d %H:%M:%S"),
                "FileType": os.path.splitext(path)[1].lower(),
            })
        return pd.DataFrame(rows)

    def refresh_file_list():
        return gr.update(value=list_documents())

    def delete_selected_file(selected_file_name):
        if not selected_file_name:
            gr.Info("Please select a file first")
            return gr.update(value=list_documents()), gr.update(visible=False)
        file_path = os.path.join(docs_dir, os.path.basename(selected_file_name))
        if not os.path.exists(file_path):
            gr.Warning(f"File not found: {selected_file_name}")
            return gr.update(value=list_documents()), gr.update(visible=False)
        try:
            os.remove(file_path)
            application.init_vector_store()
            gr.Info(f"Deleted {selected_file_name} and rebuilt the index")
        except Exception as e:
            gr.Warning(f"Error deleting file: {e}")
        return gr.update(value=list_documents()), gr.update(visible=False)

    def get_file_chunks(file_path, chunk_size) -> pd.DataFrame:
        try:
            chunks = application.chunk_file(file_path, int(chunk_size))
        except Exception as e:
            logger.warning(f"Could not chunk {file_path}: {e}")
            return pd.DataFrame()
        return pd.DataFrame([{"Chunk ID": i, "Content": c, "Length": len(c)} for i, c in enumerate(chunks, 1)])

    def on_file_select(files_df, chunk_size, evt: gr.SelectData):
        try:
            selected_filename = files_df.to_dict('records')[evt.index[0]]['Filename']
        except (KeyError, IndexError, TypeError):
            return None, None, gr.update(visible=False), gr.update(visible=False)
        chunks_df = get_file_chunks(os.path.join(docs_dir, selected_filename), chunk_size)
        return (selected_filename, f"Selected file: {selected_filename}", gr.update(visible=True),
                gr.update(visible=True, value=chunks_df))

    # --------------------------------------------------------------- chat tab
    def predict(question, model_label, top_k, use_web, use_pattern, history: Optional[List[dict]] = None):
        history = list(history or [])
        if not question or not question.strip():
            hidden = [gr.update(visible=False)] * MAX_JUDGE_CHECKBOXES
            return ['', history, history, '', ''] + hidden
        logger.info("User question: " + question)
        profile = model_choices.get(model_label, "default")

        web_content = ''
        if use_web == 'Use':
            try:
                for r in application.web_searcher.retrieve(query=question, top_k=5):
                    web_content += f"{r.get('title', '')} {r.get('body', '')}\n"
            except Exception as e:
                logger.warning(f"Web search failed: {e}")

        if use_pattern == 'Only LLM':
            answer, history = application.llm_chat(question, history, llm_profile=profile)
            checkboxes = [gr.update(value=False, visible=False)] * MAX_JUDGE_CHECKBOXES
            return ['', history, history, web_content, ''] + checkboxes

        response, history, contents, rewrite_query = application.chat(
            question=question, top_k=int(top_k), history=history, llm_profile=profile)
        search_text = ''
        for idx, source in enumerate(contents):
            search_text += f'----------【搜索结果{idx + 1}：】---------------\n\n{source["text"]}\n' \
                           f'分数：{float(source["score"]):.2f}\n\n'
        if web_content:
            search_text += "----------【网络检索内容】-----------\n" + web_content
        checkboxes = []
        for idx in range(MAX_JUDGE_CHECKBOXES):
            if idx < len(contents):
                item = contents[idx]
                checkboxes.append(gr.update(value=bool(item.get('label', 0)), visible=True,
                                            label=f"{idx + 1}.{shorten_label(item.get('text', ''))}"))
            else:
                checkboxes.append(gr.update(value=False, visible=False))
        return ['', history, history, search_text, rewrite_query] + checkboxes

    def clear_session():
        return [], []

    # ----------------------------------------------------------------- layout
    with gr.Blocks(theme="soft", title=settings.app.title) as demo:
        gr.Markdown(f"<h1><center>{settings.app.title}</center></h1>")
        with gr.Tab("\N{rocket} Corpus"):
            with gr.Row():
                with gr.Column(scale=2):
                    chunk_size = gr.Slider(
                        minimum=64, maximum=1024, value=settings.retrieval.chunk_size, step=64,
                        label="\N{GEAR} Chunk Size", info="Split documents into chunks of this many tokens",
                        interactive=True)
                    gr.Markdown(f"**Docs:** `{docs_dir}`  \n**Index:** `{settings.paths.index_dir}`  \n"
                                f"**Embedding:** `{settings.embedding.backend}:{settings.embedding.model}`")
                with gr.Column(scale=8):
                    selected_file = gr.State(None)
                    files_df = gr.DataFrame(value=list_documents(), label="Current Documents", interactive=False)
                    selected_file_info = gr.Markdown(visible=True)
                    with gr.Row():
                        refresh_btn = gr.Button("Refresh Files List")
                        delete_btn = gr.Button("Delete Selected File", visible=False)
                    with gr.Row():
                        chunks_display = gr.DataFrame(label="Document Chunks", value=pd.DataFrame(),
                                                      visible=False, interactive=False)
                    refresh_btn.click(fn=refresh_file_list, outputs=[files_df])
                    files_df.select(fn=on_file_select, inputs=[files_df, chunk_size],
                                    outputs=[selected_file, selected_file_info, delete_btn, chunks_display])
                    delete_btn.click(fn=delete_selected_file, inputs=[selected_file], outputs=[files_df, delete_btn])

                    with gr.Tab("Files"):
                        upload_file = gr.File(label="Upload a knowledge file.", file_count="multiple")
                        upload_file_state_df = gr.DataFrame(label="Upload Status Info", visible=False)
                        upload_file_state = gr.Textbox(label="Upload Status", visible=False)
                    with gr.Tab("Directory"):
                        upload_file_dir = gr.File(label="Upload a knowledge directory.", file_count="directory")
                        upload_dir_state_df = gr.DataFrame(label="Upload Status Info", visible=False)
                        upload_dir_state = gr.Textbox(label="Upload Status", visible=False)

                    upload_file.upload(fn=upload_knowledge, inputs=[upload_file, chunk_size],
                                       outputs=[upload_file_state_df, upload_file_state], api_name="upload_knowledge")
                    upload_file.clear(fn=clear_files, outputs=[upload_file_state_df, upload_file_state],
                                      api_name="clear_file")
                    upload_file_dir.upload(fn=upload_knowledge, inputs=[upload_file_dir, chunk_size],
                                           outputs=[upload_dir_state_df, upload_dir_state],
                                           api_name="upload_knowledge_dir")
                    upload_file_dir.clear(fn=clear_files, outputs=[upload_dir_state_df, upload_dir_state],
                                          api_name="clear_file_dir")

        with gr.Tab("\N{fire} Chat"):
            state = gr.State([])
            with gr.Row():
                with gr.Column(scale=1):
                    large_language_model = gr.Dropdown(choices=list(model_choices), value=next(iter(model_choices)),
                                                       label="Large Language model")
                    top_k = gr.Slider(minimum=1, maximum=20, value=settings.retrieval.top_k, step=1,
                                      label="Retrieve Top-k Documents", interactive=True)
                    use_web = gr.Radio(choices=["Use", "Not used"], label="Web Search",
                                       info="Add DuckDuckGo results (requires network access).",
                                       value="Use" if settings.pipeline.use_web_search else "Not used",
                                       interactive=True)
                    use_pattern = gr.Radio(choices=['Only LLM', 'RAG'], label="Chat Mode", value='RAG',
                                           interactive=True)
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(
                        [{"role": "assistant", "content": "Hi~ I am your assistant. I'm glad to serve you."}],
                        label='TrustRAG Application', height=650, **_CHATBOT_KWARGS)
                    message = gr.Textbox(label='Please enter a question')
                    with gr.Row():
                        clear_history = gr.Button("Clear")
                        send = gr.Button("Send")
                    gr.Markdown(">If you have any questions, please open a "
                                "[GitHub issue](https://github.com/gomate-community/TrustRAG/issues).")
                with gr.Column(scale=2):
                    rewrite = gr.Textbox(label='Query Reformulate')
                    with gr.Column():
                        checkbox_outputs = [gr.Checkbox(visible=False, interactive=False)
                                            for _ in range(MAX_JUDGE_CHECKBOXES)]
                    search = gr.Textbox(label='Claim Attribute', lines=6)

            inputs = [message, large_language_model, top_k, use_web, use_pattern, state]
            outputs = [message, chatbot, state, search, rewrite] + checkbox_outputs
            send.click(predict, inputs=inputs, outputs=outputs)
            message.submit(predict, inputs=inputs, outputs=outputs)
            clear_history.click(fn=clear_session, outputs=[chatbot, state], queue=False)
    return demo


def parse_args(argv=None, default_config: str = DEFAULT_CONFIG):
    parser = argparse.ArgumentParser(description="TrustRAG Studio")
    parser.add_argument("--config", default=os.getenv("TRUSTRAG_CONFIG") or default_config,
                        help="JSON/YAML config file (default: %(default)s)")
    parser.add_argument("--host", help="override app.host")
    parser.add_argument("--port", type=int, help="override app.port")
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link")
    parser.add_argument("--rebuild-index", action="store_true", help="re-index paths.docs_dir at start-up")
    return parser.parse_args(argv)


def main(argv=None, default_config: str = DEFAULT_CONFIG):
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    args = parse_args(argv, default_config)
    settings = load_settings(args.config)
    if args.host:
        settings.app.host = args.host
    if args.port:
        settings.app.port = args.port
    if args.share:
        settings.app.share = True
    logger.info(f"Loaded config {args.config}: {settings.to_dict()}")

    application = RagApplication(settings)
    application.load_or_build_vector_store(rebuild=args.rebuild_index or settings.app.rebuild_index_on_start)
    demo = build_demo(application)
    demo.queue(max_size=settings.app.queue_size).launch(
        server_name=settings.app.host,
        server_port=settings.app.port,
        share=settings.app.share,
        show_error=True,
        inbrowser=False,
    )


if __name__ == "__main__":
    main()
