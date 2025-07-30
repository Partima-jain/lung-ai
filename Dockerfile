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
#ENV OPENAI_API_KEY="key"
#ENV SERVICE_API_KEY="key"

ENV MODEL_PATH=/app/lungai_multiclass.pth
ENV PYTHONPATH=/app/src
ENV SERVICE_API_KEY=4C409CDC-1355-475F-AB1B-FB400DB4FDE5
ENV OPENAI_API_KEY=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
#ENV MODEL_PATH=./lungai_multiclass.pth
#ENV CUDA_DEVICE=0
# Expose port FastAPI will run on
EXPOSE 8000

# Command to run the FastAPI server
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
