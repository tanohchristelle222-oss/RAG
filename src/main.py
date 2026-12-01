from fastapi import FastAPI

app = FastAPI(
    title="Givaudan AI Assistant",
    description="Intelligent Fragrance Ordering API",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Givaudan AI Assistant API"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok"
    }