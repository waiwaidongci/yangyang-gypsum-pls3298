from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.constants.workflow import Decision


class CorrectionCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    kind: str | None = Field(default=None, pattern='^(label|measurement|layout)$')
    row_id: str = Field(min_length=1, max_length=64)
    target_id: str | None = Field(default=None, max_length=64)
    flexural_mpa: float | None = Field(default=None, ge=0, le=30)
    allow: list[tuple[str, str]] = Field(default_factory=list, max_length=64)
    forbid: list[tuple[str, str]] = Field(default_factory=list, max_length=64)


class ReviewCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    decision: Decision
    note: str = Field(min_length=4, max_length=1000)
    correction: CorrectionCreate | None = None


class LabelLayout(BaseModel):
    model_config = ConfigDict(extra='forbid')
    unlabeled: list[str] = Field(default_factory=list)
    allowed: list[tuple[str, str]] = Field(default_factory=list)
    forbidden: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator('unlabeled')
    @classmethod
    def _strip_ids(cls, values):
        return [value.strip() for value in values]


class CorrectionInfo(BaseModel):
    id: int
    version: int
    kind: str
    row_id: str
    payload: dict
    run_id: int | None
    recompute_run_id: int | None = None
    created_at: str


class ReviewInfo(BaseModel):
    run_id: int
    decision: str
    note: str
    created_at: str
    stale: bool = False
    version: int | None = None
    recompute_run_id: int | None = None
