import gradio as gr
from datasets import load_dataset
import json
from dotenv import load_dotenv
import os

load_dotenv()

# === Configuración ===
DATASET_NAME = ""
dataset = load_dataset(DATASET_NAME, token=os.getenv("HF_TOKEN"))
splits = list(dataset.keys())

# === Estado global ===
state = {
    "split": splits[0],
    "index": 0
}

# === Función para obtener registro JSON ===
def get_record_json(split, index):
    data = dataset[split]
    index = max(0, min(index, len(data) - 1))  # clamp
    sample = data[index]
    return json.dumps(sample, indent=2, ensure_ascii=False), f"Registro {index + 1} de {len(data)}"

# === Acciones de UI ===
def update_display(split, step):
    state["split"] = split
    state["index"] = max(0, min(state["index"] + step, len(dataset[split]) - 1))
    return get_record_json(split, state["index"])

def change_split(split):
    state["split"] = split
    state["index"] = 0
    return get_record_json(split, 0)

# === Interfaz Gradio ===
with gr.Blocks() as demo:
    gr.Markdown("# 📄 Visor de Dataset (JSON completo por registro)")

    with gr.Row():
        split_selector = gr.Dropdown(choices=splits, value=state["split"], label="Split")
        position_label = gr.Label()

    record_display = gr.Textbox(label="Registro (JSON)", lines=20, interactive=False)

    with gr.Row():
        prev_btn = gr.Button("⬅️ Anterior")
        next_btn = gr.Button("Siguiente ➡️")

    # Acciones
    split_selector.change(fn=change_split, inputs=split_selector, outputs=[record_display, position_label])
    prev_btn.click(fn=update_display, inputs=[split_selector, gr.State(-1)], outputs=[record_display, position_label])
    next_btn.click(fn=update_display, inputs=[split_selector, gr.State(1)], outputs=[record_display, position_label])

# Ejecutar
demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

# === Cargar dataset ===
dataset = load_dataset(DATASET_NAME)
splits = list(dataset.keys())

# === Estado global ===
state = {
    "split": splits[0],
    "index": 0
}

# === Función para obtener registro ===
def get_record(split, index):
    data = dataset[split]
    index = max(0, min(index, len(data) - 1))  # clamp
    sample = data[index]
    values = [str(sample.get(field, "")) for field in TEXT_FIELDS]
    return *values, f"Registro {index + 1} de {len(data)}"

# === Funciones de interfaz ===
def update_display(split, step):
    state["split"] = split
    state["index"] = max(0, min(state["index"] + step, len(dataset[split]) - 1))
    return get_record(split, state["index"])

def change_split(split):
    state["split"] = split
    state["index"] = 0
    return get_record(split, 0)

# === Interfaz Gradio ===
with gr.Blocks() as demo:
    gr.Markdown("# 👁️ Visor de Dataset Hugging Face")

    with gr.Row():
        split_selector = gr.Dropdown(choices=splits, value=state["split"], label="Split")
        position_label = gr.Label()

    # Campos de texto dinámicos
    text_boxes = [gr.Textbox(label=field, lines=3, interactive=False) for field in TEXT_FIELDS]

    with gr.Row():
        prev_btn = gr.Button("⬅️ Anterior")
        next_btn = gr.Button("Siguiente ➡️")

    # Acciones
    split_selector.change(fn=change_split, inputs=split_selector, outputs=[*text_boxes, position_label])
    prev_btn.click(fn=update_display, inputs=[split_selector, gr.State(-1)], outputs=[*text_boxes, position_label])
    next_btn.click(fn=update_display, inputs=[split_selector, gr.State(1)], outputs=[*text_boxes, position_label])

# Ejecutar
demo.launch()
