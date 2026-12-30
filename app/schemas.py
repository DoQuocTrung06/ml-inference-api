from pydantic import BaseModel, Field


class DryBeanFeatures(BaseModel):
    Area: float = Field(..., gt=0, allow_inf_nan=False)
    Perimeter: float = Field(..., gt=0, allow_inf_nan=False)
    MajorAxisLength: float = Field(..., gt=0, allow_inf_nan=False)
    MinorAxisLength: float = Field(..., gt=0, allow_inf_nan=False)
    AspectRatio: float = Field(..., gt=0, allow_inf_nan=False)
    Eccentricity: float = Field(..., ge=0, lt=1, allow_inf_nan=False)
    ConvexArea: float = Field(..., gt=0, allow_inf_nan=False)
    EquivDiameter: float = Field(..., gt=0, allow_inf_nan=False)
    Extent: float = Field(..., gt=0, le=1, allow_inf_nan=False)
    Solidity: float = Field(..., gt=0, le=1, allow_inf_nan=False)
    Roundness: float = Field(..., gt=0, le=1, allow_inf_nan=False)
    Compactness: float = Field(..., gt=0, allow_inf_nan=False)
    ShapeFactor1: float = Field(..., gt=0, allow_inf_nan=False)
    ShapeFactor2: float = Field(..., gt=0, allow_inf_nan=False)
    ShapeFactor3: float = Field(..., gt=0, allow_inf_nan=False)
    ShapeFactor4: float = Field(..., gt=0, allow_inf_nan=False)

    def to_feature_list(self) -> list[float]:
        return [
            self.Area,
            self.Perimeter,
            self.MajorAxisLength,
            self.MinorAxisLength,
            self.AspectRatio,
            self.Eccentricity,
            self.ConvexArea,
            self.EquivDiameter,
            self.Extent,
            self.Solidity,
            self.Roundness,
            self.Compactness,
            self.ShapeFactor1,
            self.ShapeFactor2,
            self.ShapeFactor3,
            self.ShapeFactor4,
        ]


class PredictionResponse(BaseModel):
    predicted_label: str
    confidence: float = Field(..., ge=0, le=1, allow_inf_nan=False)
    probabilities: dict[str, float]
    model_version: str
    latency_ms: float = Field(..., ge=0, allow_inf_nan=False)


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
