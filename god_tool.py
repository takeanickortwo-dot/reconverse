#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════
  LOGMANLANDER · Deep Recon — FaceMatch Pipeline
  Facial recognition OSINT toolkit with CompreFace + Gradio

  Setup:
    1. docker-compose up -d   (starts CompreFace)
    2. pip install gradio cloudscraper beautifulsoup4 requests
    3. python god_tool.py
    4. Open http://127.0.0.1:7860
═══════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import time
import uuid
import base64
import webbrowser
import cloudscraper
import requests
import gradio as gr
from bs4 import BeautifulSoup
from urllib.parse import quote

# ─── CONFIG ───
COMPREFACE_HOST = os.getenv("COMPREFACE_HOST", "http://localhost:8000")
COMPREFACE_API_KEY = os.getenv("COMPREFACE_API_KEY", "00000000-0000-0000-0000-000000000002")
DB_PATH = "facematch_db.json"

# ─── DATABASE ───
def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_db(data):
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def add_face_record(name, embedding, source_url="", notes=""):
    db = load_db()
    rec = {
        "id": str(uuid.uuid4())[:8],
        "name": name,
        "embedding": embedding,
        "source_url": source_url,
        "notes": notes,
        "created": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    db[rec["id"]] = rec
    save_db(db)
    return rec["id"]

def list_records():
    db = load_db()
    return list(db.values())

def delete_record(rid):
    db = load_db()
    if rid in db:
        del db[rid]
        save_db(db)
        return True
    return False

# ─── COMPREFACE CLIENT ───
class CompreFaceClient:
    def __init__(self, host, api_key):
        self.host = host.rstrip("/")
        self.api_key = api_key
        self.headers = {"x-api-key": api_key}

    def detect(self, image_path):
        """Detect faces and get embeddings."""
        url = f"{self.host}/api/v1/detection/detect"
        with open(image_path, "rb") as f:
            files = {"file": f}
            r = requests.post(url, headers=self.headers, files=files, timeout=30)
        r.raise_for_status()
        return r.json()

    def verify(self, source_path, target_path):
        """Compare two face images. Returns similarity score."""
        url = f"{self.host}/api/v1/verification/verify"
        with open(source_path, "rb") as src, open(target_path, "rb") as tgt:
            files = {"source_image": src, "target_image": tgt}
            r = requests.post(url, headers=self.headers, files=files, timeout=30)
        r.raise_for_status()
        return r.json()

    def recognize(self, image_path, threshold=0.9):
        """Recognize face against saved collection."""
        url = f"{self.host}/api/v1/recognition/recognize"
        params = {"prediction_count": 1, "det_prob_threshold": threshold}
        with open(image_path, "rb") as f:
            files = {"file": f}
            r = requests.post(url, headers=self.headers, params=params, files=files, timeout=30)
        r.raise_for_status()
        return r.json()

# ─── REVERSE IMAGE SEARCH ───
def search_yandex(image_path):
    """Opens Yandex Images in browser with the image."""
    # Yandex does not have a public API for reverse search by URL param reliably.
    # Best approach: open the upload page and instruct user.
    webbrowser.open("https://yandex.com/images/")
    return "Yandex Images opened in browser. Upload your image manually for best results."

def search_google_lens(image_path):
    """Opens Google Lens."""
    webbrowser.open("https://lens.google.com/")
    return "Google Lens opened in browser. Upload your image manually."

def search_bing_visual(image_path):
    """Opens Bing Visual Search."""
    webbrowser.open("https://www.bing.com/visualsearch")
    return "Bing Visual Search opened in browser."

def search_lenso_ai(image_path):
    """Opens Lenso.ai (AI face search)."""
    webbrowser.open("https://lenso.ai/")
    return "Lenso.ai opened in browser."

def search_pimeyes(image_path):
    """Opens PimEyes."""
    webbrowser.open("https://pimeyes.com/en")
    return "PimEyes opened in browser."

def search_facecheck(image_path):
    """Opens FaceCheck.id."""
    webbrowser.open("https://facecheck.id/")
    return "FaceCheck.id opened in browser."

# ─── NSFW SITE CRAWLER (cloudscraper) ───
def search_site_with_cloudscraper(site_name, base_url, image_path):
    """
    Attempts reverse image search via multipart upload.
    NOTE: Most NSFW sites actively block bots. Success rate ~30%.
    """
    scraper = cloudscraper.create_scraper()
    results = []
    configs = {
        "EroThots": {"url": f"{base_url}/search", "field": "image"},
        "Thothub":  {"url": f"{base_url}/search", "field": "image"},
    }
    if site_name not in configs:
        return ["Site not supported for direct file upload."]
    cfg = configs[site_name]
    try:
        with open(image_path, "rb") as f:
            files = {cfg["field"]: f}
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
                "Origin": base_url,
                "Referer": base_url + "/"
            }
            r = scraper.post(cfg["url"], files=files, headers=headers, timeout=30)
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                for link in soup.find_all("a", href=True):
                    href = link["href"]
                    if "/posts/" in href or "/view/" in href:
                        results.append(base_url + href)
                if not results:
                    results.append("Search completed, but no matching posts found (or bot detection triggered).")
            else:
                results.append(f"HTTP {r.status_code} — Cloudflare/bot detection blocked the request.")
    except Exception as e:
        results.append(f"Upload error: {e}")
    return results[:5]

# ─── GRADIO INTERFACE ───
def init_gradio():
    cf = CompreFaceClient(COMPREFACE_HOST, COMPREFACE_API_KEY)

    def pipeline(image, target_name, notes, run_yandex, run_google, run_bing, run_lenso, run_pimeyes, run_facecheck, run_nsfw):
        if image is None:
            return "No image uploaded.", "", ""

        # Save temp
        tmp_path = f"/tmp/facematch_{uuid.uuid4().hex[:8]}.jpg"
        image.save(tmp_path)

        logs = []
        logs.append(f"[+] Image saved: {tmp_path}")

        # 1. Detect faces
        try:
            det = cf.detect(tmp_path)
            faces = det.get("result", [])
            logs.append(f"[+] Faces detected: {len(faces)}")
            if not faces:
                return "\n".join(logs) + "\n[-] No face detected. Try a clearer photo.", "", ""
            # Store embedding from first face
            emb = faces[0].get("embedding")
            if emb:
                rid = add_face_record(target_name or "unknown", emb, "", notes)
                logs.append(f"[+] Face embedding saved to DB (ID: {rid})")
        except Exception as e:
            logs.append(f"[-] CompreFace detect error: {e}")
            emb = None

        # 2. Browser launchers
        browser_results = []
        if run_yandex:
            browser_results.append(search_yandex(tmp_path))
        if run_google:
            browser_results.append(search_google_lens(tmp_path))
        if run_bing:
            browser_results.append(search_bing_visual(tmp_path))
        if run_lenso:
            browser_results.append(search_lenso_ai(tmp_path))
        if run_pimeyes:
            browser_results.append(search_pimeyes(tmp_path))
        if run_facecheck:
            browser_results.append(search_facecheck(tmp_path))

        # 3. NSFW crawler (best effort)
        nsfw_results = []
        if run_nsfw:
            logs.append("[+] Running NSFW crawlers (best effort, high bot detection)...")
            for site, url in [("EroThots", "https://erothots.co"), ("Thothub", "https://thothub.to")]:
                res = search_site_with_cloudscraper(site, url, tmp_path)
                nsfw_results.append(f"=== {site} ===")
                nsfw_results.extend(res)

        # Cleanup
        try:
            os.remove(tmp_path)
        except:
            pass

        log_out = "\n".join(logs)
        browser_out = "\n".join(browser_results) if browser_results else "No browsers launched."
        nsfw_out = "\n".join(nsfw_results) if nsfw_results else "No NSFW crawl requested."
        return log_out, browser_out, nsfw_out

    def compare_faces(img1, img2):
        if not img1 or not img2:
            return "Upload both images."
        p1 = f"/tmp/fm_cmp_a_{uuid.uuid4().hex[:8]}.jpg"
        p2 = f"/tmp/fm_cmp_b_{uuid.uuid4().hex[:8]}.jpg"
        img1.save(p1); img2.save(p2)
        try:
            r = cf.verify(p1, p2)
            result = r.get("result", [{}])[0]
            sim = result.get("similarity", 0)
            verdict = "SAME PERSON" if sim > 0.9 else "LIKELY SAME" if sim > 0.75 else "DIFFERENT / UNCERTAIN"
            out = f"Similarity: {sim:.4f}\nVerdict: {verdict}\n\nRaw: {json.dumps(r, indent=2)}"
        except Exception as e:
            out = f"Error: {e}"
        try:
            os.remove(p1); os.remove(p2)
        except:
            pass
        return out

    def db_list():
        recs = list_records()
        if not recs:
            return "Database is empty."
        lines = []
        for r in recs:
            lines.append(f"[{r['id']}] {r['name']} | {r['created']} | {r['notes']}")
        return "\n".join(lines)

    with gr.Blocks(title="LOGMANLANDER · Deep Recon FaceMatch", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # ◈ LOGMANLANDER · Deep Recon — FaceMatch
        **Facial recognition OSINT pipeline.** Upload a face photo. Detect → Embed → Search.

        **Prerequisites:** `docker-compose up -d` (CompreFace) must be running.
        """)

        with gr.Tab("Single Face Pipeline"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="pil", label="Upload Face Photo")
                    name_input = gr.Textbox(label="Target Name / Alias", placeholder="e.g. 张三")
                    notes_input = gr.Textbox(label="Notes", placeholder="Context, source, case ID...")
                    with gr.Row():
                        chk_yandex = gr.Checkbox(label="Yandex Images", value=True)
                        chk_google = gr.Checkbox(label="Google Lens", value=True)
                        chk_bing = gr.Checkbox(label="Bing Visual", value=False)
                    with gr.Row():
                        chk_lenso = gr.Checkbox(label="Lenso.ai", value=True)
                        chk_pimeyes = gr.Checkbox(label="PimEyes", value=False)
                        chk_facecheck = gr.Checkbox(label="FaceCheck.id", value=True)
                    chk_nsfw = gr.Checkbox(label="NSFW Crawlers (EroThots/Thothub)", value=False)
                    run_btn = gr.Button("▶ RUN PIPELINE", variant="primary")
                with gr.Column():
                    out_logs = gr.Textbox(label="Pipeline Logs", lines=10)
                    out_browser = gr.Textbox(label="Browser Launch Results", lines=6)
                    out_nsfw = gr.Textbox(label="NSFW Crawl Results", lines=6)
            run_btn.click(
                pipeline,
                inputs=[img_input, name_input, notes_input, chk_yandex, chk_google, chk_bing, chk_lenso, chk_pimeyes, chk_facecheck, chk_nsfw],
                outputs=[out_logs, out_browser, out_nsfw]
            )

        with gr.Tab("Face-to-Face Compare"):
            with gr.Row():
                cmp_a = gr.Image(type="pil", label="Source Face")
                cmp_b = gr.Image(type="pil", label="Target Face")
            cmp_btn = gr.Button("▶ COMPARE", variant="primary")
            cmp_out = gr.Textbox(label="Comparison Result", lines=10)
            cmp_btn.click(compare_faces, inputs=[cmp_a, cmp_b], outputs=cmp_out)

        with gr.Tab("Database"):
            db_btn = gr.Button("📋 List Saved Embeddings")
            db_out = gr.Textbox(label="Records", lines=15)
            db_btn.click(db_list, outputs=db_out)
            gr.Markdown("Records are stored in `facematch_db.json` locally.")

        with gr.Tab("About / Legal"):
            gr.Markdown("""
            **⚠️ LEGAL NOTICE**

            This tool is for authorized OSINT investigations only:
            - Public figures and open-source intelligence
            - Self-ownership verification (finding your own leaked images)
            - Law enforcement or security research with proper authorization

            **Do NOT use to harass, dox, or expose private individuals.**

            Facial biometric scraping without consent may violate:
            - GDPR (EU)
            - BIPA (Illinois, USA)
            - CCPA (California, USA)

            **Slow is smooth. Smooth is fast.**
            """)

    return demo

# ─── DOCKER COMPOSE ───
DOCKER_COMPOSE = """
version: '3.8'
services:
  compreface:
    image: exadel/compreface:1.2.0
    container_name: compreface
    ports:
      - "8000:80"
    environment:
      - API_KEY=00000000-0000-0000-0000-000000000002
    volumes:
      - compreface-data:/var/lib/compreface
    restart: unless-stopped

volumes:
  compreface-data:
"""

if __name__ == "__main__":
    # Write docker-compose if not exists
    if not os.path.exists("docker-compose.yml"):
        with open("docker-compose.yml", "w") as f:
            f.write(DOCKER_COMPOSE.strip())
        print("[+] docker-compose.yml created. Run: docker-compose up -d")

    demo = init_gradio()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
