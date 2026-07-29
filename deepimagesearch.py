import os
import json
import sqlite3
import tempfile
import webbrowser
from datetime import datetime
from pathlib import Path

import requests
import gradio as gr
import numpy as np
from PIL import Image
from bs4 import BeautifulSoup
import cloudscraper
import cv2  # for video processing
from deepface import DeepFace  # fallback if CompreFace is unavailable

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
COMPREFACE_URL = "http://localhost:api/v1/recognition"  # adjust if needed
COMPREFACE_API_KEY = "your-api-key"  # replace with your key
DB_PATH = "faces.db"
YANDEX_SEARCH_URL = "https://yandex.com/images/search?rpt=imageview&img_url={}"
SEARCH4FACES_URL = "https://search4faces.com/?img_url={}"

# ------------------------------------------------------------
# Database helpers
# ------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS faces
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  label TEXT,
                  embedding BLOB,
                  created_at TIMESTAMP,
                  source_image TEXT,
                  metadata TEXT)''')
    conn.commit()
    conn.close()

def save_face(label, embedding, source_image, metadata=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO faces (label, embedding, created_at, source_image, metadata) VALUES (?, ?, ?, ?, ?)",
              (label, embedding.tobytes(), datetime.now(), source_image, json.dumps(metadata)))
    conn.commit()
    conn.close()

def get_all_embeddings():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT label, embedding, metadata FROM faces")
    rows = c.fetchall()
    conn.close()
    result = []
    for label, emb_bytes, meta in rows:
        emb = np.frombuffer(emb_bytes, dtype=np.float64)  # adjust dtype as needed
        result.append((label, emb, json.loads(meta)))
    return result

# ------------------------------------------------------------
# Face recognition (CompreFace + fallback)
# ------------------------------------------------------------
def get_face_embedding_compreface(image_path):
    # Using CompreFace REST API
    with open(image_path, 'rb') as f:
        files = {'file': f}
        headers = {'x-api-key': COMPREFACE_API_KEY}
        try:
            resp = requests.post(f"{COMPREFACE_URL}/faces", files=files, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                if data.get('result') and len(data['result']) > 0:
                    # return the first detected face embedding
                    emb = np.array(data['result'][0]['embedding'], dtype=np.float64)
                    return emb
            return None
        except Exception as e:
            print(f"CompreFace error: {e}")
            return None

def get_face_embedding_fallback(image_path):
    # Use DeepFace as fallback (requires deepface and tensorflow)
    try:
        emb = DeepFace.represent(img_path=image_path, model_name='Facenet', enforce_detection=False)[0]['embedding']
        return np.array(emb, dtype=np.float64)
    except Exception as e:
        print(f"DeepFace error: {e}")
        return None

def get_face_embedding(image_path):
    emb = get_face_embedding_compreface(image_path)
    if emb is None:
        emb = get_face_embedding_fallback(image_path)
    return emb

def match_face(embedding, threshold=0.6):
    # Compare with all stored embeddings using cosine similarity
    stored = get_all_embeddings()
    best_label = None
    best_score = 0.0
    for label, stored_emb, meta in stored:
        # cosine similarity
        sim = np.dot(embedding, stored_emb) / (np.linalg.norm(embedding) * np.linalg.norm(stored_emb) + 1e-8)
        if sim > best_score:
            best_score = sim
            best_label = label
    if best_score > threshold:
        return best_label, best_score
    return None, 0.0

# ------------------------------------------------------------
# Video face extraction
# ------------------------------------------------------------
def extract_faces_from_video(video_path, max_frames=50):
    """Extract faces from video, returns list of (image_path, confidence)."""
    cap = cv2.VideoCapture(video_path)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    face_images = []
    frame_count = 0

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        # sample every 5th frame to speed up
        if frame_count % 5 != 0:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            # save to temp file
            temp_img = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
            cv2.imwrite(temp_img.name, face_roi)
            face_images.append(temp_img.name)
            break  # only take first face per frame

    cap.release()
    return face_images

# ------------------------------------------------------------
# Crawler (fixed multipart POST)
# ------------------------------------------------------------
def search_site_with_cloudscraper(site_name, base_url, image_path):
    """
    Performs a reverse image search by uploading the file directly (multipart/form-data).
    """
    scraper = cloudscraper.create_scraper()
    results = []

    search_configs = {
        "EroThots": {"url": f"{base_url}/search", "field": "image"},
        "Thothub": {"url": f"{base_url}/search", "field": "image"},
    }

    if site_name not in search_configs:
        return ["Site not supported for direct file upload."]

    config = search_configs[site_name]

    try:
        with open(image_path, 'rb') as f:
            files = {config["field"]: f}
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
                'Origin': base_url,
                'Referer': base_url + '/'
            }
            response = scraper.post(config["url"], files=files, headers=headers, timeout=30)

            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                for link in soup.find_all('a', href=True):
                    href = link['href']
                    if '/posts/' in href or '/view/' in href:
                        results.append(base_url + href)
                if not results:
                    results.append("Search completed, but no matching posts found (or Cloudflare blocked).")
            else:
                results.append(f"HTTP {response.status_code} - Cloudflare may be blocking this automated POST.")
    except Exception as e:
        results.append(f"Upload error: {e}")

    return results[:5]

# ------------------------------------------------------------
# Gradio interface functions
# ------------------------------------------------------------
def process_image(image):
    # image is a PIL Image
    if image is None:
        return "No image uploaded", None, None

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        image.save(f.name)
        image_path = f.name

    # Get embedding
    emb = get_face_embedding(image_path)
    if emb is None:
        return "No face detected", None, None

    # Match against DB
    label, score = match_face(emb)
    if label:
        result_text = f"✅ Match found: {label} (score: {score:.2f})"
    else:
        result_text = "❌ No match in database. You can save this face with a label."

    # Optionally save (user will need to call save function)
    return result_text, emb.tolist(), image_path

def save_face_with_label(label, embedding_list, image_path):
    if not label or embedding_list is None:
        return "Please provide a label and upload a face first."
    emb = np.array(embedding_list, dtype=np.float64)
    save_face(label, emb, image_path)
    return f"Face saved as '{label}'"

def process_video(video):
    if video is None:
        return "No video uploaded", None
    face_paths = extract_faces_from_video(video)
    if not face_paths:
        return "No faces found in video.", None
    # Use the first extracted face for matching
    first_face = face_paths[0]
    emb = get_face_embedding(first_face)
    if emb is None:
        return "No face detected in extracted frames.", None
    label, score = match_face(emb)
    if label:
        result = f"✅ Match found: {label} (score: {score:.2f})"
    else:
        result = "❌ No match in database."
    return result, first_face

def open_search_engines(image_path):
    # For Yandex and Search4Faces, we need to upload the image to a public URL or use a temporary hosting.
    # Since we cannot host publicly, we'll just open the search page with a placeholder.
    # Alternatively, we can open the local file via a data URL (not supported by Yandex).
    # So we inform the user to manually upload.
    webbrowser.open(YANDEX_SEARCH_URL.format(""))
    webbrowser.open(SEARCH4FACES_URL.format(""))
    return "Opened Yandex and Search4Faces in your browser. Please upload the image manually."

# ------------------------------------------------------------
# Build Gradio UI
# ------------------------------------------------------------
def create_ui():
    with gr.Blocks(title="OSINT Facial Recognition Toolkit") as demo:
        gr.Markdown("## 🔍 OSINT Facial Recognition Pipeline")
        gr.Markdown("Upload an image or video to perform facial recognition and reverse image search.")

        with gr.Tabs():
            with gr.TabItem("Image Analysis"):
                with gr.Row():
                    with gr.Column():
                        img_input = gr.Image(type="pil", label="Upload Face Image")
                        analyze_btn = gr.Button("Analyze Face")
                        save_label = gr.Textbox(label="Label to save (if new face)")
                        save_btn = gr.Button("Save Face to DB")
                        search_btn = gr.Button("Open Yandex/Search4Faces")
                    with gr.Column():
                        result_text = gr.Textbox(label="Result", lines=4)
                        embedding_output = gr.State()  # store embedding
                        temp_image_path = gr.State()   # store image path

                analyze_btn.click(
                    fn=process_image,
                    inputs=img_input,
                    outputs=[result_text, embedding_output, temp_image_path]
                )
                save_btn.click(
                    fn=save_face_with_label,
                    inputs=[save_label, embedding_output, temp_image_path],
                    outputs=result_text
                )
                search_btn.click(
                    fn=open_search_engines,
                    inputs=temp_image_path,
                    outputs=result_text
                )

            with gr.TabItem("Video Analysis"):
                with gr.Row():
                    with gr.Column():
                        vid_input = gr.Video(label="Upload Video")
                        vid_btn = gr.Button("Extract & Match")
                    with gr.Column():
                        vid_result = gr.Textbox(label="Result", lines=4)
                        vid_face_output = gr.Image(label="Extracted Face")

                vid_btn.click(
                    fn=process_video,
                    inputs=vid_input,
                    outputs=[vid_result, vid_face_output]
                )

            with gr.TabItem("NSFW Crawler (experimental)"):
                with gr.Row():
                    site_choice = gr.Dropdown(choices=["EroThots", "Thothub"], label="Select Site")
                    base_url = gr.Textbox(label="Base URL", placeholder="https://example.com")
                    crawler_img = gr.Image(type="pil", label="Upload Image for Search")
                    crawler_btn = gr.Button("Search Site")
                    crawler_results = gr.Textbox(label="Results", lines=10)

                crawler_btn.click(
                    fn=lambda site, url, img: search_site_with_cloudscraper(site, url, img) if img else ["No image"],
                    inputs=[site_choice, base_url, crawler_img],
                    outputs=crawler_results
                )

        gr.Markdown("### How to use")
        gr.Markdown("1. **Image Analysis**: Upload a face, click 'Analyze Face'. If a match is found, it will show the label. Otherwise, you can save it with a new label.")
        gr.Markdown("2. **Video Analysis**: Upload a video; the tool extracts faces from frames and attempts to match against the database.")
        gr.Markdown("3. **NSFW Crawler**: Select site and base URL, upload an image, and it will attempt to find posts containing that image (may be blocked by Cloudflare).")

    return demo

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    demo = create_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)