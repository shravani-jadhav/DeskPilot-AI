from fastapi import FastAPI
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.audit import init_db


# Application Setup ----------

configure_logging()

settings = get_settings()

# Initialize SQLite audit database
init_db()


# FastAPI Application ----------

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="IT Support Agentic RAG Copilot"
)


# Register API Routes ----------

app.include_router(router)


# Root Endpoint ----------

@app.get("/")
def home():
    return {
        "message": "Welcome to IT Support Agentic RAG Copilot",
        "app_name": settings.app_name,
        "status": "running",
        "documentation": "/docs",
        "health_check": "/api/health"
    }
