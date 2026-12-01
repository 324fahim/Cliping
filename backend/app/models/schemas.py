"""Request / response schemas."""

from pydantic import BaseModel, Field, HttpUrl, model_validator


class ProcessOptions(BaseModel):
    num_clips: int = Field(default=5, ge=1, le=15)
    min_duration: int = Field(default=20, ge=5, le=180)
    max_duration: int = Field(default=60, ge=10, le=300)
    aspect_ratio: str = Field(default="9:16", pattern=r"^(9:16|1:1|16:9)$")
    captions: bool = True
    caption_style: str = Field(default="bold", pattern=r"^(bold|minimal|neon)$")
    face_tracking: bool = True
    language: str | None = Field(default=None, max_length=8)

    @model_validator(mode="after")
    def check_durations(self) -> "ProcessOptions":
        if self.min_duration >= self.max_duration:
            raise ValueError("min_duration must be smaller than max_duration")
        return self


class ImportRequest(BaseModel):
    url: HttpUrl
    options: ProcessOptions = Field(default_factory=ProcessOptions)
