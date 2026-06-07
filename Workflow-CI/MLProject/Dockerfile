FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install mlflow==2.19.0 scikit-learn pandas numpy
EXPOSE 5002
CMD ["python", "modelling.py"]
