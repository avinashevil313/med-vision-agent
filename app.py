import os
import tempfile
import gradio as gr
from PIL import Image
from google import genai
from google.genai import errors, types

# Import your existing OpenCV tools and system prompt
from med_vision import (
    SYSTEM_INSTRUCTION,
    analyze_image_quality,
    enhance_medical_scan,
    segment_anomalous_regions,
)

client = genai.Client()

def process_uploaded_scan(uploaded_image_path: str, user_goal: str):
    if not uploaded_image_path:
        return None, None, "Please upload a medical scan image first."

    # Create an isolated temp folder so multiple uploads never overwrite each other
    with tempfile.TemporaryDirectory() as work_dir:
        enhanced_path = os.path.join(work_dir, "enhanced.png")
        segmented_path = os.path.join(work_dir, "segmented.png")

        tools = [analyze_image_quality, enhance_medical_scan, segment_anomalous_regions]
        func_map = {fn.__name__: fn for fn in tools}
        raw_pil = Image.open(uploaded_image_path)

        scoped_instructions = (
            f"{SYSTEM_INSTRUCTION}\n"
            f"IMPORTANT: Always save the enhanced image to '{enhanced_path}' "
            f"and the segmented image to '{segmented_path}'."
        )

        # Automatic fallback if a model experiences temporary 503 high demand
        candidate_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]
        final_report = ""

        for model_name in candidate_models:
            try:
                chat = client.chats.create(
                    model=model_name,
                    config=types.GenerateContentConfig(
                        system_instruction=scoped_instructions,
                        tools=tools,
                    ),
                )

                response = chat.send_message([
                    raw_pil,
                    f"Image path on disk: '{uploaded_image_path}'. Task: {user_goal}",
                ])

                while response.function_calls:
                    tool_responses = []
                    for call in response.function_calls:
                        result_str = func_map[call.name](**call.args)
                        tool_responses.append(
                            types.Part.from_function_response(
                                name=call.name,
                                response={"result": result_str},
                            )
                        )
                    response = chat.send_message(tool_responses)

                final_report = response.text
                break
            except errors.ServerError as e:
                if e.code == 503:
                    continue
                raise

        # Load the resulting images into memory before the temp folder cleans up
        enh_img = Image.open(enhanced_path).copy() if os.path.exists(enhanced_path) else raw_pil
        seg_img = Image.open(segmented_path).copy() if os.path.exists(segmented_path) else raw_pil

        return enh_img, seg_img, final_report

# Build the Teacher-Friendly Web UI
with gr.Blocks(title="Medical Vision AI Agent") as demo:
    gr.Markdown("# 🏥 Medical Image Processing AI Agent (OpenCV + Gemini)")
    gr.Markdown("Upload any X-ray, MRI, or ultrasound image below. The AI agent will inspect its contrast/noise, tune OpenCV filters, isolate high-density regions, and generate an analysis report.")

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="filepath", label="1. Upload Medical Scan (PNG/JPG)")
            goal_box = gr.Textbox(
                value="Preprocess this medical scan to improve contrast and highlight dense anomalous regions.",
                label="2. Processing Instruction (Optional)",
                lines=2,
            )
            run_btn = gr.Button("Analyze Scan", variant="primary")

        with gr.Column(scale=1):
            out_enhanced = gr.Image(label="CLAHE Enhanced & Denoised Scan")
            out_segmented = gr.Image(label="Segmented Regions of Interest (Contours)")

    out_report = gr.Markdown(label="Agent Engineering Report")

    run_btn.click(
        fn=process_uploaded_scan,
        inputs=[input_img, goal_box],
        outputs=[out_enhanced, out_segmented, out_report],
    )

# share=True creates a public URL valid for 7 days so your teacher can open it on his own device
demo.launch(share=True)
import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)