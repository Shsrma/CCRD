"""FastAPI application entry point.

Run from the repository root with ``uvicorn app.main:app --app-dir backend``.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import PROJECT_ROOT
from app.api.routes import alerts, analytics, auth, organizations
from app.api.routes import settings as settings_routes
from app.api.routes import system, transactions
from app.core.config import get_settings
from app.core.errors import install_error_handlers
from app.core.logger import logger
from app.database.engine import engine as db_engine
from app.database.migrate import ensure_schema_ready
from app.fraud_engine import FraudDecisionEngine

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_schema_ready(db_engine)
    logger.info("CCRD API %s started (%s)", settings.api_version, settings.environment)
    yield


app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="Hybrid rules and ML credit card fraud scoring. Demonstration on synthetic data.",
    lifespan=lifespan,
)
app.state.fraud_engine = FraudDecisionEngine()
install_error_handlers(app)

_APP_CSP = (
    "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
# Swagger UI and ReDoc load their assets from a CDN and start from an inline script.
_DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; worker-src blob:; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly; "
    "object-src 'none'; frame-ancestors 'none'"
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    headers = response.headers
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    headers["Content-Security-Policy"] = (
        _DOCS_CSP if path.startswith(("/docs", "/redoc")) else _APP_CSP
    )
    if path.startswith("/api/"):
        headers["Cache-Control"] = "no-store"
    if settings.environment == "production":
        headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    # Authentication uses headers, never cookies, so credentialed requests are not needed.
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Organization-Id"],
)

app.include_router(system.router)
app.include_router(auth.router, prefix="/api/v1/auth", tags=["Authentication"])
app.include_router(organizations.router, prefix="/api/v1/organizations", tags=["Organizations"])
app.include_router(transactions.router, prefix="/api/v1/transactions", tags=["Transactions"])
app.include_router(alerts.router, prefix="/api/v1/alerts", tags=["Alerts"])
app.include_router(analytics.router, prefix="/api/v1/analytics", tags=["Analytics"])
app.include_router(settings_routes.router, prefix="/api/v1/settings", tags=["Settings"])


@app.get("/api/info", tags=["System"])
def api_info():
    """Name, version and whether the ML model is loaded."""
    return {
        "name": settings.api_title,
        "version": settings.api_version,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "ml_model_loaded": app.state.fraud_engine.is_operational(),
    }


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

if settings.serve_frontend and FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    app.get("/", tags=["System"])(api_info)
