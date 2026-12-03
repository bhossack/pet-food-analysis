import json
import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, ValidationError


class Species(str, Enum):
    DOG = "dog"
    CAT = "cat"
    BOTH = "both"


LifeStage = Literal["puppy_kitten", "adult", "senior", "all_life_stages"]
ProteinQualityTier = Literal["whole_meat_first", "meal_first", "plant_heavy"]


class DietaryFlags(BaseModel):
    grain_free: bool
    contains_legumes_or_peas: bool
    limited_ingredient: bool
    novel_protein: bool


class RedFlag(str, Enum):
    UNSPECIFIED_MEAT_BYPRODUCT = "unspecified_meat_byproduct"
    ARTIFICIAL_PRESERVATIVE_BHA_BHT = "artificial_preservative_bha_bht"
    HIGH_GLYCEMIC_FILLERS = "high_glycemic_fillers"


class GuaranteedAnalysisEst(BaseModel):
    crude_protein_pct: float = Field(ge=0.0, le=100.0)
    crude_fat_pct: float = Field(ge=0.0, le=100.0)
    crude_fiber_pct: float = Field(ge=0.0, le=100.0)


class EvidenceSpan(BaseModel):
    claim: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class ExtractionResult(BaseModel):
    species: Species
    life_stage: list[LifeStage] = Field(min_length=1)
    primary_proteins: list[str] = Field(min_length=1)
    protein_quality_tier: ProteinQualityTier
    dietary_flags: DietaryFlags
    red_flags: list[RedFlag]
    guaranteed_analysis_est: GuaranteedAnalysisEst
    evidence_spans: list[EvidenceSpan]


def _extract_json_object(text: str) -> str:
    text = text.strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    raise ValueError("no JSON object found in text")


def schema_valid(text: str) -> bool:
    try:
        parse_extraction(text)
        return True
    except (ValueError, json.JSONDecodeError, ValidationError):
        return False


def parse_extraction(text: str) -> ExtractionResult:
    payload = json.loads(_extract_json_object(text))
    return ExtractionResult.model_validate(payload)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold().strip()


def quote_grounded(quote: str, source_text: str) -> bool:
    return _normalize(quote) in _normalize(source_text)


def evidence_grounding_rate(result: ExtractionResult, source_text: str) -> float:
    if not result.evidence_spans:
        return 1.0
    grounded = sum(1 for span in result.evidence_spans if quote_grounded(span.quote, source_text))
    return grounded / len(result.evidence_spans)
