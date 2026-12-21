FROM python:3.11-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
# agent_app reuses the validator (src/) and feedback/retry helpers (runner/)
COPY src/ src/
COPY runner/ runner/
COPY agent_app/ agent_app/
ENV AGENT_VAR_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "agent_app.api:app", "--host", "0.0.0.0", "--port", "8000"]
