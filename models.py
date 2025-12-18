from typing import List, Optional, Any
from pydantic import BaseModel

class PredictRequest(BaseModel):
    text: str

class PredictResultRequest(BaseModel):
    entities: list
    count: int

class EntityResult(BaseModel):
    label: str
    text: str
    score: float
    start: int
    end: int

class PredictData(BaseModel):
    entities: List[EntityResult]
    count: int

class ErrorDetail(BaseModel):
    field: str
    message: str

class SuccessResponse(BaseModel):
    code: int
    message: str
    data: Optional[Any] = None

class ValidationErrorResponse(BaseModel):
    code: int
    message: str
    errors: List[ErrorDetail]

class GenericErrorResponse(BaseModel):
    code: int
    message: str
    error: str
