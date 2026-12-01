"""Typed data model for the SOAP output (Part B).

Pydantic gives us two things: a JSON Schema we hand to the model so it is
*constrained* to produce this shape, and validation of what comes back.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # additionalProperties: false, which strict structured outputs require
    model_config = ConfigDict(extra="forbid")


class SoapItem(_Strict):
    statement: str = Field(description="Concise clinical statement.")
    evidence: str = Field(description="Short verbatim quote from the transcript supporting the statement.")


class PatientInfo(_Strict):
    identifier: str = Field(description="Name or identifier as dictated, or empty string.")
    age: str = Field(description="Age as dictated, e.g. '45', or empty string.")
    sex: str = Field(description="Sex/gender as dictated, or empty string.")


class SoapNote(_Strict):
    patient: PatientInfo
    encounter_summary: str = Field(description="One line: visit type and reason.")
    subjective: list[SoapItem]
    objective: list[SoapItem]
    assessment: list[SoapItem]
    plan: list[SoapItem]


class SoapDocument(_Strict):
    notes: list[SoapNote] = Field(description="One SOAP note per patient encounter, in dictation order.")


class ObjectiveVerdict(_Strict):
    index: int
    category: str = Field(description="Either 'objective' or 'subjective'.")
    reason: str = Field(description="One short sentence.")


class ValidationVerdicts(_Strict):
    verdicts: list[ObjectiveVerdict]


def coerce_root(data: Any, model: type[BaseModel]) -> Any:
    """Repair one common structured-output slip before validation.

    Some models (e.g. Qwen omni) return the inner list instead of the wrapping
    object, e.g. `[...]` instead of `{"verdicts": [...]}`, or a single note
    instead of `{"notes": [...]}`. If the root model has exactly one list
    field, wrap the payload into it. Anything else is left for Pydantic to
    reject.
    """
    fields = list(model.model_fields)
    if len(fields) != 1:
        return data
    # Correct object wrapped in a list: [{"verdicts": [...]}] -> {"verdicts": [...]}
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict) and fields[0] in data[0]:
        data = data[0]
    if isinstance(data, dict) and fields[0] in data:
        return data
    if isinstance(data, list):
        return {fields[0]: data}
    if isinstance(data, dict):
        # Right shape, wrong key name: {"results": [...]} -> {"verdicts": [...]}
        if len(data) == 1 and isinstance(next(iter(data.values())), list):
            return {fields[0]: next(iter(data.values()))}
        return {fields[0]: [data]}
    return data


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return the model's JSON Schema with `$ref`s inlined and titles removed.

    Not every provider behind OpenRouter resolves `$defs`/`$ref`, so we send a
    flat, self-contained schema.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)
