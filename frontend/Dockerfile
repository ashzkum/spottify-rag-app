FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install frontend dependencies
RUN pip install --no-cache-dir streamlit requests

# Copy frontend application
COPY frontend/ ./frontend/

# Copy Streamlit theme configuration
COPY .streamlit/ ./.streamlit/

# Streamlit port
EXPOSE 8501

# Start Streamlit application
CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
