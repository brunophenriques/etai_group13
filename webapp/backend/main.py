"""HTTP/static application; model initialization is read-only and never trains."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Query, Path as ApiPath
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .capabilities import get_capabilities
from .regression import RegressionService
from .regression_explanations import RegressionExplanationService, REFERENCE as REGRESSION_REFERENCE
from .combined import combined_prediction
from .inference import ClassificationService, InferenceFailed, InputError, ModelUnavailable, validate_purchase_context
from .explanations import (DEFAULT_REFERENCE, ClassificationExplanationService,
                           ExplanationFailed, ExplanationUnavailable)
from .scenarios import (ClassificationScenarioService, ScenarioConflict,
                        ScenarioFailed, ScenarioUnavailable)
from .customers import CustomerCatalogueService, CatalogueUnavailable, CustomerNotFound
from .schemas import (
    ApiError, CapabilitiesResponse, CapabilityState, ClassificationPrediction, CombinedPredictionResponse,
    ErrorResponse, HealthResponse, PredictionRequest, PredictionResponse,
    RegressionPrediction, UnavailableResponse, LocalExplanation, GlobalExplanation,
    ScenarioRequest, ScenarioComparison, ScenarioOptions,
    CustomerSearchResponse, CustomerProfileResponse, CustomerTerritories,
)

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def create_app(artifact_path=None, reference_path=DEFAULT_REFERENCE, catalogue_path=None, regression_path=None,
               regression_reference_path=REGRESSION_REFERENCE):
    """Create an isolated app. Artifact paths are operator configuration, never input."""
    service = ClassificationService(artifact_path)
    regression = RegressionService() if regression_path is None else RegressionService(regression_path)
    explanations = ClassificationExplanationService(service, reference_path)
    regression_explanations = RegressionExplanationService(regression, regression_reference_path)
    scenarios = ClassificationScenarioService(service)
    customers = CustomerCatalogueService(catalogue_path)

    @asynccontextmanager
    async def lifespan(_app):
        service.initialize()
        if service.available:
            regression.initialize()
        explanations.initialize()
        regression_explanations.initialize()
        scenarios.initialize()
        customers.initialize()
        yield

    application = FastAPI(title="Everything & Then Some - Customer Intelligence", version="2.0.0", lifespan=lifespan)
    application.state.classifier = service
    application.state.regressor = regression
    application.state.explanations = explanations
    application.state.regression_explanations = regression_explanations
    application.state.scenarios = scenarios
    application.state.customers = customers
    application.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exception: RequestValidationError):
        """Do not echo submitted customer/purchase values in validation errors."""
        fields = {".".join(str(part) for part in e["loc"] if part != "body"): e["msg"]
                  for e in exception.errors()}
        response = ErrorResponse(error=ApiError(
            code="INVALID_REQUEST", message="Review the highlighted purchase details.", fields=fields,
        ))
        return JSONResponse(status_code=422, content=response.model_dump(mode="json"))

    @application.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    @application.get("/api/health", response_model=HealthResponse)
    def health():
        return HealthResponse()

    @application.get("/api/capabilities", response_model=CapabilitiesResponse)
    def capabilities():
        return get_capabilities(service, explanations, scenarios, customers, regression, regression_explanations)

    @application.post("/api/predict", response_model=PredictionResponse, responses={
        422: {"model": ErrorResponse}, 503: {"model": UnavailableResponse},
        500: {"model": ErrorResponse},
    })
    def predict(purchase: PredictionRequest):
        try:
            validate_purchase_context(purchase)
            classification, diagnostics = service.predict(purchase)
            return PredictionResponse(classification=classification,
                regression=RegressionPrediction(status=CapabilityState.NOT_IMPLEMENTED), diagnostics=diagnostics)
        except InputError as error:
            response = ErrorResponse(error=ApiError(code=error.code,
                message="Review the required purchase-time information.", fields=error.fields))
            return JSONResponse(status_code=422, content=response.model_dump(mode="json"))
        except ModelUnavailable:
            response = UnavailableResponse(
                error=ApiError(code="CLASSIFIER_UNAVAILABLE", message=service.reason + " No prediction was generated."),
                predictions=PredictionResponse(
                    classification=ClassificationPrediction(status=CapabilityState.UNAVAILABLE),
                    regression=RegressionPrediction(status=CapabilityState.NOT_IMPLEMENTED),
                    diagnostics=[service.reason_code],
                ),
            )
            return JSONResponse(status_code=503, content=response.model_dump(mode="json"))
        except InferenceFailed:
            response = ErrorResponse(error=ApiError(code="INFERENCE_FAILED",
                message="The saved classifier could not process this purchase. No prediction was returned."))
            return JSONResponse(status_code=500, content=response.model_dump(mode="json"))

    @application.post("/api/predict/combined", response_model=CombinedPredictionResponse)
    def predict_combined(purchase: PredictionRequest):
        try:
            return combined_prediction(service, regression, purchase)
        except InputError as error:
            response = ErrorResponse(error=ApiError(code=error.code,
                message="Review the required purchase-time information.", fields=error.fields))
            return JSONResponse(status_code=422, content=response.model_dump(mode="json"))
        except ModelUnavailable:
            return JSONResponse(status_code=503, content={"error": {"code": "CLASSIFIER_UNAVAILABLE"}})
        except InferenceFailed:
            return JSONResponse(status_code=500, content={"error": {"code": "INFERENCE_FAILED"}})

    @application.post("/api/explain/classification", response_model=LocalExplanation,
                      responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def explain_classification(purchase: PredictionRequest):
        try:
            return explanations.explain(purchase)
        except InputError as error:
            response = ErrorResponse(error=ApiError(code=error.code,
                message="Review the required purchase-time information.", fields=error.fields))
            return JSONResponse(status_code=422, content=response.model_dump(mode="json"))
        except (ExplanationUnavailable, ModelUnavailable):
            response = ErrorResponse(error=ApiError(code="EXPLANATION_UNAVAILABLE", message=explanations.reason))
            return JSONResponse(status_code=503, content=response.model_dump(mode="json"))
        except ExplanationFailed:
            response = ErrorResponse(error=ApiError(code="EXPLANATION_FAILED",
                message="The explanation could not be verified. No contributions were returned."))
            return JSONResponse(status_code=500, content=response.model_dump(mode="json"))

    @application.post("/api/explain/regression")
    def explain_regression(purchase: PredictionRequest):
        try:
            validate_purchase_context(purchase)
            classification, _ = service.predict(purchase)
            result = {"classification": classification.model_dump(mode="json"), "explanation": None}
            if not classification.decision:
                result["status"] = "not_applicable"
            elif not regression_explanations.available:
                result["status"] = "unavailable"
            else:
                frame, _ = service.raw_frame(purchase)
                try:
                    result["explanation"] = regression_explanations.explain_frame(frame)[0]
                    result["status"] = "available"
                except Exception:
                    result["status"] = "unavailable"
            return result
        except InputError as error:
            response = ErrorResponse(error=ApiError(code=error.code,
                message="Review the required purchase-time information.", fields=error.fields))
            return JSONResponse(status_code=422, content=response.model_dump(mode="json"))
        except ModelUnavailable:
            return JSONResponse(status_code=503, content={"error": {"code": "CLASSIFIER_UNAVAILABLE"}})
        except InferenceFailed:
            return JSONResponse(status_code=500, content={"error": {"code": "INFERENCE_FAILED"}})

    @application.get("/api/explain/regression/global")
    def explain_regression_global():
        if not regression_explanations.available:
            return JSONResponse(status_code=503, content={"error": {"code": "REGRESSION_EXPLANATION_UNAVAILABLE"}})
        return regression_explanations.global_summary()

    @application.get("/api/explain/classification/global", response_model=GlobalExplanation,
                     responses={503: {"model": ErrorResponse}})
    def explain_classification_global():
        try:
            return explanations.global_summary()
        except ExplanationUnavailable:
            response = ErrorResponse(error=ApiError(code="EXPLANATION_UNAVAILABLE", message=explanations.reason))
            return JSONResponse(status_code=503, content=response.model_dump(mode="json"))

    @application.get("/api/scenarios/classification/options", response_model=ScenarioOptions,
                     responses={503: {"model": ErrorResponse}})
    def scenario_options():
        try:
            return scenarios.options()
        except ScenarioUnavailable:
            response = ErrorResponse(error=ApiError(code="SCENARIO_UNAVAILABLE", message=scenarios.reason))
            return JSONResponse(status_code=503, content=response.model_dump(mode="json"))

    @application.post("/api/scenarios/classification", response_model=ScenarioComparison,
                      responses={422: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
                                 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def scenario_comparison(request: ScenarioRequest):
        try:
            return scenarios.compare(request)
        except InputError as error:
            response = ErrorResponse(error=ApiError(code=error.code,
                message="Review the baseline and approved categorical change.", fields=error.fields))
            return JSONResponse(status_code=422, content=response.model_dump(mode="json"))
        except ScenarioConflict:
            response = ErrorResponse(error=ApiError(code="SCENARIO_MODEL_CONFLICT",
                message="The saved model identity differs from this snapshot. Run a fresh Predictor request."))
            return JSONResponse(status_code=409, content=response.model_dump(mode="json"))
        except (ScenarioUnavailable, ModelUnavailable):
            response = ErrorResponse(error=ApiError(code="SCENARIO_UNAVAILABLE", message=scenarios.reason))
            return JSONResponse(status_code=503, content=response.model_dump(mode="json"))
        except ScenarioFailed:
            response = ErrorResponse(error=ApiError(code="SCENARIO_FAILED",
                message="The comparison could not be verified. No scenario result was returned."))
            return JSONResponse(status_code=500, content=response.model_dump(mode="json"))

    def catalogue_error(status, code, message):
        return JSONResponse(status_code=status, content=ErrorResponse(
            error=ApiError(code=code, message=message)).model_dump(mode="json"))

    @application.get("/api/customers", response_model=CustomerSearchResponse,
                     responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def customer_search(query: str = Query(default="", max_length=120),
                        territory: str | None = Query(default=None, min_length=1, max_length=200),
                        missing_territory: bool = False,
                        limit: int = Query(default=20, ge=1, le=50),
                        offset: int = Query(default=0, ge=0, le=1000000)):
        try:
            return customers.search(query, territory, missing_territory, limit, offset)
        except CatalogueUnavailable:
            return catalogue_error(503, "CATALOGUE_UNAVAILABLE", customers.reason)
        except ValueError:
            return catalogue_error(422, "INVALID_CUSTOMER_FILTER", "Choose one commercial territory filter, including either a named territory or missing territory.")

    # Register the fixed path before the dynamic identifier route.
    @application.get("/api/customers/territories", response_model=CustomerTerritories,
                     responses={503: {"model": ErrorResponse}})
    def customer_territories():
        try:
            return customers.territories()
        except CatalogueUnavailable:
            return catalogue_error(503, "CATALOGUE_UNAVAILABLE", customers.reason)

    @application.get("/api/customers/{customer_id}", response_model=CustomerProfileResponse,
                     responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
    def customer_profile(customer_id: str = ApiPath(pattern=r"^[0-9]+$", min_length=1, max_length=19)):
        try:
            return customers.profile(customer_id)
        except CatalogueUnavailable:
            return catalogue_error(503, "CATALOGUE_UNAVAILABLE", customers.reason)
        except CustomerNotFound:
            return catalogue_error(404, "CUSTOMER_NOT_FOUND", "No catalogue profile matches this identifier. Unknown catalogue membership does not establish a first purchase.")

    return application


app = create_app()
