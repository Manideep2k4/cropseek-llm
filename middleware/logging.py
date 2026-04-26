"""
middleware/logging.py — Request/response logging
Logs every request with method, path, status, and duration.
"""
import time
import logging
from fastapi import Request

logger = logging.getLogger("agri_api")


async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = (time.perf_counter() - start) * 1000

    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} "
        f"[{duration:.1f}ms] "
        f"client={request.client.host if request.client else 'unknown'}"
    )
    return response