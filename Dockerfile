FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Install required system packages (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . .

# Install dependencies
RUN pip install --upgrade pip && \
    pip install \
    fastapi \
    uvicorn \
    openai \
    faiss-cpu \
    numpy \
    Pillow \
    torch \
    torchvision \
    imageio \
    torchxrayvision \
    python-multipart

# Set environment variable for OpenAI API key
# (override at runtime with `-e` if needed)
ENV OPENAI_API_KEY="key"
ENV SERVICE_API_KEY="key"

# Expose port FastAPI will run on
EXPOSE 8000

# Start FastAPI server
# Command to run your application
CMD ["uvicorn", "app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
