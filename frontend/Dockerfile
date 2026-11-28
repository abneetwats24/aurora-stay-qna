
FROM python:3.13.15-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# BACKEND_URL can be overridden at run time: docker run -e BACKEND_URL=https://<backend-url> ...
ENV BACKEND_URL=http://localhost:7860

EXPOSE 8501
# XSRF protection is disabled for easier external access (POC only)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
