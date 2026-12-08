# Reproducible environment for ThresholdML.
#   docker build -t threshold-ml .
#   docker run --rm threshold-ml                      # run the test suite
#   docker run --rm threshold-ml threshold-ml run --source synthetic --output /tmp/results
FROM python:3.12-slim

# No .pyc files, unbuffered logs, quieter pip, and a writable matplotlib cache for the non-root user
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Install pinned dependencies first, in their own layer, so code changes don't force a reinstall
COPY requirements-lock.txt .
RUN pip install -r requirements-lock.txt

# Then install the package itself (dependencies are already pinned above)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# Tests and the published example outputs they check against
COPY tests ./tests
COPY examples ./examples

# Run as an unprivileged user rather than root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

CMD ["pytest"]
