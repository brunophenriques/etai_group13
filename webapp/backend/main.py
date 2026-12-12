"""Phase 1 HTTP/static foundation. No ML imports, model loading, training or writes."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .capabilities import get_capabilities
from .schemas import (
    ApiError, CapabilitiesResponse, CapabilityState, ClassificationPrediction,
    ErrorResponse, HealthResponse, PredictionRequest, PredictionResponse,
    RegressionPrediction, UnavailableResponse,
)

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
app = FastAPI(title="Everything & Then Some — Customer Intelligence", version="1.0.0")
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exception: RequestValidationError):
    """Return field paths without echoing submitted customer or purchase values."""
    fields = {".".join(str(part) for part in e["loc"] if part != "body"): e["msg"]
              for e in exception.errors()}
    response = ErrorResponse(error=ApiError(
        code="INVALID_REQUEST", message="Review the highlighted purchase details.", fields=fields,
    ))
    return JSONResponse(status_code=422, content=response.model_dump(mode="json"))


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health():
    return HealthResponse()


@app.get("/api/capabilities", response_model=CapabilitiesResponse)
def capabilities():
    return get_capabilities()


@app.post("/api/predict", response_model=PredictionResponse, responses={
    422: {"model": ErrorResponse}, 503: {"model": UnavailableResponse},
})
def predict(purchase: PredictionRequest):
    """Validate the public envelope, then stop at the not-yet-built ML adapter.

    Phase 2 must map this envelope to the saved schema and call TaskPipeline.predict.
    It must not recreate preprocessing or fit anything. Unknown history remains
    unknown; request validation does not certify full model-input completeness.
    """
    response = UnavailableResponse(
        error=ApiError(code="CLASSIFIER_UNAVAILABLE", message=(
            "Purchase details validated. Saved-model inference is not connected in Phase 1. "
            "No prediction was generated."
        )),
        predictions=PredictionResponse(
            classification=ClassificationPrediction(status=CapabilityState.UNAVAILABLE),
            regression=RegressionPrediction(status=CapabilityState.NOT_IMPLEMENTED),
            diagnostics=["No fitted model was loaded or trained.",
                         "Validation does not establish historical-feature completeness."],
        ),
    )
    return JSONResponse(status_code=503, content=response.model_dump(mode="json"))
