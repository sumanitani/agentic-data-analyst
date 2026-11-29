FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e . && python -m data_analyst_agent build-warehouse
ENV MPLBACKEND=Agg
EXPOSE 8501
# Pass your key at run time: docker run -p 8501:8501 --env-file .env agentic-data-analyst
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
