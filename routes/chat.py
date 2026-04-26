"""
routes/chat.py  — FIXED VERSION
=================================
[FIX #7] SlowAPI rate limiting applied to /api/chat
[FIX #9] ML calls inside engine use run_in_executor (handled at tool level)
"""

import logging
import asyncio
from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address
from schemas.requests import ChatRequest
from llm.llm_engine import get_engine

logger  = logging.getLogger(__name__)
router  = APIRouter(prefix="/api", tags=["LLM Chat"])
limiter = Limiter(key_func=get_remote_address)


@router.post(
    "/chat",
    summary="Natural language agricultural assistant (LLM-powered)",
    response_description="Human-readable explanation with tool result",
)
@limiter.limit("20/minute")   # [FIX #7] Rate limit: 20 requests/min per IP
async def chat(request: Request, req: ChatRequest):
    """
    **Input:** Natural language query

    **How it works:**
    - With `llm_provider = "ollama"`: Uses llama3.1 via Ollama for tool calling
    - With `llm_provider = "openai"`: Uses GPT function-calling
    - With `llm_provider = "mock"`:   Rule-based extraction (offline)
    """
    try:
        logger.info(f"Chat request: query={req.query[:100] if req.query else '(empty)'}..., session={req.session_id}")
        engine = get_engine()

        # [FIX #8] Use asyncio.get_running_loop() instead of get_event_loop()
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: engine.chat(
                query=req.query,
                session_id=req.session_id,
                pre_parsed_params=req.parameters,
            )
        )

        if response is None:
            logger.error("Engine returned None response")
            raise HTTPException(
                status_code=500,
                detail="Chat engine returned no response",
            )

        if not response.get("success", True):
            detail = response.get("error") or response.get("explanation") or "Chat processing failed"
            llm_mode = response.get("llm_mode", "")
            
            # [FIX #8] 400 for malformed tool output, 500 for real server errors
            if llm_mode.startswith("ollama_tool"):
                logger.warning(f"Tool parse error: {detail}")
                status_code = 400
            else:
                logger.error(f"Chat processing error: {detail}")
                status_code = 500
            
            raise HTTPException(
                status_code=status_code,
                detail=detail,
            )

        logger.info(f"Chat success: tool_used={response.get('tool_used')}, mode={response.get('llm_mode')}")
        return response

    except HTTPException:
        raise
    except asyncio.CancelledError:
        logger.warning("Chat request cancelled")
        raise HTTPException(status_code=499, detail="Request cancelled")
    except Exception as e:
        logger.exception(f"[FIX #8] Unexpected error in chat endpoint: {type(e).__name__}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred. Please check server logs.",
        )


@router.delete(
    "/chat/session/{session_id}",
    summary="Clear chat memory for a session",
)
def clear_session(session_id: str):
    engine = get_engine()
    engine.clear_session(session_id)
    return {"success": True, "message": f"Session '{session_id}' cleared."}


@router.get(
    "/chat/session/{session_id}",
    summary="Retrieve chat history for a session",
)
def get_session(session_id: str):
    engine = get_engine()
    history = engine.get_session_history(session_id)
    return {
        "session_id":    session_id,
        "message_count": len(history),
        "history":       history,
    }