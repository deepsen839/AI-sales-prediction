from pydantic import BaseModel
from typing import List


class ForecastRequest(BaseModel):

    state: str

    weeks: int = 8


class ForecastResponse(BaseModel):

    state: str

    model_used: str

    forecast: List[float]