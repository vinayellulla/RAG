"""Request and response models for the API (validated by Pydantic)."""

from pydantic import BaseModel, ConfigDict, Field

from app.config import TOP_K


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)  # trim spaces before validating

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Your question about the research papers.",
        examples=["What is multi-head attention and why is it used?"],
    )
    top_k: int = Field(
        default=TOP_K,
        ge=1,
        le=10,
        description="How many chunks to retrieve (1 to 10).",
    )


class Source(BaseModel):
    id: int = Field(..., description="The [n] number the answer uses to cite this passage.")
    filename: str
    page: int | None = None
    distance: float = Field(..., description="Lower means a closer match.")


class QuestionResponse(BaseModel):
    answer: str
    grounded: bool = Field(
        ...,
        description="False when the papers did not contain enough information to answer.",
    )
    sources: list[Source]
    latency_s: float


class ErrorResponse(BaseModel):
    detail: str
    