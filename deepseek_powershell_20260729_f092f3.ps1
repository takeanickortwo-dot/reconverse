Set-ExecutionPolicy Bypass -Scope Process -Force; [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; $token = Read-Host -Prompt "Paste your Telegram Bot Token (or press Enter to skip)"; New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\Desktop\osint_tool" | Out-Null; Set-Location "$env:USERPROFILE\Desktop\osint_tool"; @"
version: '3.8'
services:
  compreface:
    image: exadel/compreface:latest
    container_name: compreface
    ports:
      - "8000:80"
    environment:
      - COMPREFACE_API_KEY=your-api-key
    volumes:
      - compreface_data:/data
    restart: unless-stopped
  app:
    build: .
    container_name: osint_app
    ports:
      - "7860:8000"
    environment:
      - COMPREFACE_URL=http://compreface:80/api/v1/recognition
      - COMPREFACE_API_KEY=your-api-key
      - TELEGRAM_BOT_TOKEN=$token
    depends_on:
      - compreface
    volumes:
      - ./faces.db:/app/faces.db
    restart: unless-stopped
volumes:
  compreface_data:
"@ | Out-File -Encoding utf8 docker-compose.yml; @"
FROM python:3.10-slim
WORKDIR /app
RUN apt-get update && apt-get install -y wget gnupg unzip && wget -q -O - https://dl-ssl.google.com/linux/linux_signing_key.pub | apt-key add - && echo "deb http://dl.google.com/linux/chrome/deb/ stable main" >> /etc/apt/sources.list.d/google.list && apt-get update && apt-get install -y google-chrome-stable && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 8000
CMD ["python", "app.py"]
"@ | Out-File -Encoding utf8 Dockerfile; @"
fastapi
uvicorn
python-multipart
aiofiles
python-telegram-bot==20.7
pillow
numpy
opencv-python
cloudscraper
beautifulsoup4
selenium
webdriver-manager
requests
"@ | Out-File -Encoding utf8 requirements.txt; Invoke-WebRequest -Uri "https://gist.githubusercontent.com/your-gist-url/raw/app.py" -OutFile app.py; docker-compose up -d