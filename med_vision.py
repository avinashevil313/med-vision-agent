import os
import json
import cv2
import numpy as np
from PIL import Image
from google import genai
from google.genai import types

# Initialize the Gemini client (requires GEMINI_API_KEY env variable)
client = genai.Client()

# =====================================================================
# 1. OPENCV MEDICAL IMAGE PROCESSING TOOLS
# =====================================================================

def analyze_image_quality(image_path: str) -> str:
    """Inspects resolution, bit-depth, contrast, and noise levels of a medical scan."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return json.dumps({"error": f"Could not load image at {image_path}"})

    mean_intensity = float(np.mean(img))
    std_contrast = float(np.std(img))
    # Laplacian variance estimates sharpness vs. blur
    sharpness = float(cv2.Laplacian(img, cv2.CV_64F).var())

    return json.dumps({
        "dimensions": f"{img.shape[1]}x{img.shape[0]}",
        "mean_intensity": round(mean_intensity, 2),
        "contrast_std": round(std_contrast, 2),
        "sharpness_score": round(sharpness, 2),
        "recommendation": "Apply CLAHE if contrast_std < 45; apply denoising if sharpness > 500 with grainy artifacts."
    })

def enhance_medical_scan(
    image_path: str,
    output_path: str = "enhanced_scan.png",
    clip_limit: float = 2.5,
    denoise_strength: int = 7
) -> str:
    """Applies Non-Local Means Denoising and CLAHE contrast enhancement for radiographs/CT."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return json.dumps({"error": "Image not found"})

    # 1. Edge-preserving denoising
    denoised = cv2.fastNlMeansDenoising(img, None, h=denoise_strength, templateWindowSize=7, searchWindowSize=21)

    # 2. CLAHE (Standard in chest X-ray & mammography preprocessing)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    cv2.imwrite(output_path, enhanced)
    return json.dumps({
        "status": "success",
        "saved_to": output_path,
        "applied_clip_limit": clip_limit,
        "applied_denoise_h": denoise_strength
    })

def segment_anomalous_regions(
    image_path: str,
    output_path: str = "segmented_roi.png",
    min_area_px: int = 400
) -> str:
    """Uses Otsu thresholding and morphological operations to isolate high-density ROIs."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return json.dumps({"error": "Image not found"})

    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    # Otsu's automatic thresholding
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological closing to fill small holes inside tissue structures
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area_px]

    # Overlay contours on RGB copy for visual inspection
    annotated = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(annotated, valid_contours, -1, (0, 255, 0), 2)
    cv2.imwrite(output_path, annotated)

    regions = [
        {"region_id": i + 1, "area_px": round(cv2.contourArea(c), 1), "bbox": cv2.boundingRect(c)}
        for i, c in enumerate(sorted(valid_contours, key=cv2.contourArea, reverse=True)[:5])
    ]

    return json.dumps({
        "status": "success",
        "annotated_image": output_path,
        "detected_regions_count": len(valid_contours),
        "top_5_regions": regions
    })

# =====================================================================
# 2. AGENT REASONING & EXECUTION LOOP
# =====================================================================

SYSTEM_INSTRUCTION = """
You are an expert Medical Computer Vision Engineering Agent.
Your workflow when given a medical image:
1. Always call `analyze_image_quality` first to inspect contrast and noise metrics.
2. Based on the metrics, call `enhance_medical_scan` with tuned parameters (e.g., higher clip_limit for low-contrast X-rays).
3. Call `segment_anomalous_regions` on the enhanced image to isolate key anatomical structures or high-density regions.
4. Summarize the quantitative OpenCV pipeline results, explain why each filter was chosen, and include a clear disclaimer that outputs are for research/engineering decision support only, not clinical diagnosis.
"""

def run_medical_cv_agent(image_path: str, user_goal: str):
    tools = [analyze_image_quality, enhance_medical_scan, segment_anomalous_regions]
    
    # Provide both the user prompt and the initial image to the multimodal agent
    raw_pil_image = Image.open(image_path)
    
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=tools,
            
        )
    )

    print(f"[*] Starting Agent on: {image_path}\n")
    response = chat.send_message([
        raw_pil_image,
        f"Image path on disk: '{image_path}'. Task: {user_goal}"
    ])

    # Tool-calling loop
    while response.function_calls:
        tool_responses = []
        for call in response.function_calls:
            print(f" -> Agent executing tool: {call.name}({call.args})")
            
            # Map function call to local Python function
            func_map = {fn.__name__: fn for fn in tools}
            result_str = func_map[call.name](**call.args)
            print(f"    Result: {result_str}")

            tool_responses.append(
                types.Part.from_function_response(
                    name=call.name,
                    response={"result": result_str}
                )
            )
        
        # Send tool outputs back to the agent so it can decide the next step
        response = chat.send_message(tool_responses)

    print("\n=== Final Agent Report ===\n")
    print(response.text)

if __name__ == "__main__":
    # Example usage: replace 'sample_xray.png' with your local scan path
    if os.path.exists("sample_xray.png"):
        run_medical_cv_agent(
            image_path="sample_xray.png",
            user_goal="Preprocess this chest radiograph to improve bone/soft-tissue contrast and highlight dense regions."
        )
    else:
        print("Place a 'sample_xray.png' in the directory to run the agent.")
