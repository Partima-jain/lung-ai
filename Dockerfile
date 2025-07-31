FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Install required system packages (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
#RUN pip install modeling
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    apt-get purge -y build-essential

# Copy project files
COPY . .

# Set environment variable for OpenAI API key
# (override at runtime with `-e` if needed)

ENV MODEL_PATH=/app/lungai_multiclass.pth
ENV PYTHONPATH=/app/src
ENV SERVICE_API_KEY="key"
ENV OPENAI_API_KEY="key"
#ENV MODEL_PATH=./lungai_multiclass.pth
#ENV CUDA_DEVICE=0
# Expose port FastAPI will run on
EXPOSE 8000

# Command to run the FastAPI server
#CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
CMD sh -c "pwd && ls -la &&uvicorn src.app:app --host 0.0.0.0 --port 8000 --log-level info"