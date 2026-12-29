FROM python:3.10-slim
WORKDIR /app
COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY backend ./backend
COPY frontend ./frontend
COPY data ./data
COPY models ./models
COPY reports ./reports
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
