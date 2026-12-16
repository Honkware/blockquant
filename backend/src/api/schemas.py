"""Pydantic v2 request schemas for the FastAPI control plane."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from blockquant.catbench_store import norm_key
from blockquant.models import CODEBOOKS, validate_hf_org, validate_model_id
from blockquant.planner import MAX_VARIANTS, expand_variants

_VALID_PROVIDERS = ("auto", "colab", "runpod")


def _validate_donor_bpw(value: str | None) -> str | None:
    if value is None:
        return None
    clean = str(value).strip()
    if not clean:
        return None
    try:
        parsed = float(clean)
    except ValueError as exc:
        raise ValueError(f"donor_bpw must be a number between 1.0 and 8.0, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 1.0 or parsed > 8.0:
        raise ValueError(f"donor_bpw must be between 1.0 and 8.0, got {value!r}")
    return clean


def _validate_bit_setting(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    if value < 1 or value > 16 or (9 <= value <= 15):
        raise ValueError(f"{field_name} must be 1..8 or 16, got {value}")
    return value


class PreflightRequest(BaseModel):
    model_id: str
    subfolder: str = ""
    revision: str = ""
    hf_org: str = ""
    variants: list[str] | str | None = None
    sc: bool = False

    @field_validator("model_id")
    @classmethod
    def _v_model(cls, value: str) -> str:
        raw = value.strip()
        if raw.startswith(("http://", "https://")) or "@" in raw:
            from blockquant.preflight import parse_model_ref

            clean, _ = parse_model_ref(raw)
            return clean
        return validate_model_id(raw)

    @field_validator("hf_org")
    @classmethod
    def _v_org(cls, value: str) -> str:
        return validate_hf_org(value)

    @field_validator("variants")
    @classmethod
    def _v_variants(cls, value: list[str] | str | None) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, list) and len(value) == 0:
            return []
        return expand_variants(value, max_variants=MAX_VARIANTS)


class QuoteRequest(BaseModel):
    model_id: str
    variants: list[str] | str = Field(default_factory=lambda: ["4.0"])
    provider: Literal["auto", "colab", "runpod"] = "auto"
    size_gb: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    params_b: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    layers: int | None = Field(default=None, ge=1, le=512)
    hidden_size: int | None = Field(default=None, ge=64, le=131072)
    is_moe: bool | None = None
    sc: bool = False
    sc_lite: bool = False
    head_bits: int | None = None
    vision_bits: int | None = None
    mtp_bits: float | None = Field(default=None, allow_inf_nan=False)
    ngram_bits: int | None = None
    hq: int | None = None
    gpu_count: int = Field(default=1, ge=1, le=8)
    min_vram: int = Field(default=24, ge=8, le=192)
    kl_eval: bool | None = None
    kl_split: bool | None = None
    subfolder: str = ""
    hf_org: str = ""
    check_existing: bool | None = None
    needs_donor: bool = False
    donor_bpw: str | None = None
    max_price_per_hour: float | None = Field(default=None, gt=0.0, le=50.0, allow_inf_nan=False)
    max_price: float | None = Field(default=None, gt=0.0, le=50.0, allow_inf_nan=False)

    def resolved_max_price(self) -> float | None:
        return self.max_price_per_hour if self.max_price_per_hour is not None else self.max_price

    @field_validator("model_id")
    @classmethod
    def _v_model(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("hf_org")
    @classmethod
    def _v_org(cls, value: str) -> str:
        return validate_hf_org(value)

    @field_validator("donor_bpw")
    @classmethod
    def _v_donor_bpw(cls, value: str | None) -> str | None:
        return _validate_donor_bpw(value)

    @field_validator("head_bits")
    @classmethod
    def _v_head_bits(cls, value: int | None) -> int | None:
        return _validate_bit_setting(value, "head_bits")

    @field_validator("vision_bits")
    @classmethod
    def _v_vision_bits(cls, value: int | None) -> int | None:
        return _validate_bit_setting(value, "vision_bits")

    @model_validator(mode="after")
    def _v_combo(self) -> QuoteRequest:
        if self.sc_lite and not self.sc:
            raise ValueError("sc_lite requires sc=True")
        self.variants = expand_variants(self.variants, max_variants=MAX_VARIANTS)
        return self


class CreateJobRequest(BaseModel):
    kind: Literal["quant", "catbench"] = "quant"
    model_id: str
    variants: list[str] | str = Field(default_factory=lambda: ["4.0"])
    provider: Literal["auto", "colab", "runpod"] = "auto"
    requester_id: str = ""
    requester_name: str = ""
    role: Literal["user", "quanter", "admin"] | None = None
    is_quanter: bool = False
    is_admin: bool = False
    auto_start: bool = False
    ack_runpod_spend: bool = False
    subfolder: str = ""
    revision: str = ""
    hf_org: str = ""
    codebook: str = "auto"
    sc: bool = False
    sc_lite: bool = False
    head_bits: int | None = None
    vision_bits: int | None = None
    mtp_bits: float | None = Field(default=None, allow_inf_nan=False)
    ngram_bits: int | None = None
    hq: int | None = None
    draft_model: str | None = None
    needs_donor: bool | None = None
    donor_repo: str | None = None
    donor_bpw: str | None = None
    gpu_count: int = Field(default=1, ge=1, le=8)
    min_vram: int = Field(default=24, ge=8, le=192)
    max_price_per_hour: float | None = Field(default=None, gt=0.0, le=50.0, allow_inf_nan=False)
    max_price: float | None = Field(default=None, gt=0.0, le=50.0, allow_inf_nan=False)
    size_gb: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    params_b: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    layers: int | None = Field(default=None, ge=1, le=512)
    hidden_size: int | None = Field(default=None, ge=64, le=131072)
    is_moe: bool = False
    kl_eval: bool | None = None
    kl_rows: int = Field(default=40, ge=1, le=200)
    backfill_kl: bool = False
    test_prompt: str | None = None
    cal_rows: int | None = Field(default=None, ge=1, le=2048)
    cal_cols: int | None = Field(default=None, ge=256, le=8192)
    already_uploaded: list[str] = Field(default_factory=list)
    quote: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def resolved_max_price(self) -> float | None:
        return self.max_price_per_hour if self.max_price_per_hour is not None else self.max_price

    @field_validator("model_id")
    @classmethod
    def _v_model(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("hf_org")
    @classmethod
    def _v_org(cls, value: str) -> str:
        return validate_hf_org(value)

    @field_validator("donor_bpw")
    @classmethod
    def _v_donor_bpw(cls, value: str | None) -> str | None:
        return _validate_donor_bpw(value)

    @field_validator("requester_id")
    @classmethod
    def _v_requester_id(cls, value: str | None) -> str:
        return (value or "").strip()

    @field_validator("codebook")
    @classmethod
    def _v_codebook(cls, value: str) -> str:
        cb = value.strip().lower()
        if cb != "auto" and cb not in CODEBOOKS:
            raise ValueError(f"codebook must be 'auto' or one of {', '.join(CODEBOOKS)}")
        return cb

    @field_validator("head_bits")
    @classmethod
    def _v_head_bits(cls, value: int | None) -> int | None:
        return _validate_bit_setting(value, "head_bits")

    @field_validator("vision_bits")
    @classmethod
    def _v_vision_bits(cls, value: int | None) -> int | None:
        return _validate_bit_setting(value, "vision_bits")

    @field_validator("mtp_bits")
    @classmethod
    def _v_mtp_bits(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not (1.0 <= value <= 8.0 or value == 16.0):
            raise ValueError("mtp_bits must be between 1.0 and 8.0, or 16.0")
        return value

    @model_validator(mode="after")
    def _v_job(self) -> CreateJobRequest:
        if self.role == "admin":
            self.is_admin = True
        if self.sc_lite and not self.sc:
            raise ValueError("sc_lite requires sc=True")
        if self.sc and self.head_bits is None:
            raise ValueError("sc requires head_bits to be specified")
        if self.kind == "quant":
            self.variants = expand_variants(self.variants, max_variants=MAX_VARIANTS)
            if self.already_uploaded:
                self.already_uploaded = expand_variants(self.already_uploaded, max_variants=MAX_VARIANTS * 2)
        else:
            resolved_price = self.resolved_max_price()
            if resolved_price is not None and resolved_price > 20.0:
                raise ValueError("max_price for catbench jobs must be <= 20.0")
            if isinstance(self.variants, str):
                self.variants = [v.strip() for v in self.variants.split(",") if v.strip()] or ["4.0"]
        return self


class JobMetadataPatch(BaseModel):
    model_config = ConfigDict(extra="allow")

    channel_id: str | None = None
    card_message_id: str | None = None
    thread_id: str | None = None
    progress_message_id: str | None = None
    result_message_id: str | None = None
    reminded_at: float | None = None


class ApproveJobRequest(BaseModel):
    approved_by: str = ""
    ack_runpod_spend: bool = False


class DenyJobRequest(BaseModel):
    rejected_by: str = ""
    reason: str = ""


class CancelJobRequest(BaseModel):
    cancelled_by: str = ""
    reason: str = ""


class StopJobRequest(BaseModel):
    stopped_by: str = ""
    reason: str = ""


class RetryJobRequest(BaseModel):
    requester_id: str = ""
    requester_name: str = ""

    @field_validator("requester_id")
    @classmethod
    def _v_requester_id(cls, value: str | None) -> str:
        return (value or "").strip()


class SettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paused: bool | None = None
    quanter_role_id: str | None = None
    default_provider: Literal["auto", "colab", "runpod"] | None = None
    max_variants: int | None = Field(default=None, ge=1, le=MAX_VARIANTS)
    stale_pending_hours: int | None = Field(default=None, ge=1, le=168)
    reminder_interval_hours: int | None = Field(default=None, ge=1, le=168)
    kl_eval: bool | None = None
    kl_split: bool | None = None


class EnrollColabAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=120)
    refresh_token: str = Field(min_length=1)
    access_token: str | None = None
    token_expiry: float | None = None
    client_id: str | None = None
    client_secret: str | None = None
    email: str | None = None
    tier: Literal["pro", "pro_plus", "enterprise", "unknown"] = "pro"
    cu_balance: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    cu_burn_rate: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    max_concurrency: int = Field(default=1, ge=1, le=8)


class CatBenchPreflightRequest(BaseModel):
    model_id: str
    revision: str = ""
    max_gb: float = Field(default=64.0, gt=0.0, le=128.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _v_ref(self) -> CatBenchPreflightRequest:
        from blockquant.preflight import parse_model_ref

        clean, parsed_rev = parse_model_ref(self.model_id)
        self.model_id = clean
        if not self.revision.strip() and parsed_rev:
            self.revision = parsed_rev
        else:
            self.revision = self.revision.strip()
        return self


class CreateCatBenchRequest(BaseModel):
    model_id: str
    revision: str = ""
    provider: Literal["auto", "colab", "runpod"] = "auto"
    requester_id: str = ""
    requester_name: str = ""
    is_admin: bool = False
    ack_runpod_spend: bool = False
    max_gb: float = Field(default=64.0, gt=0.0, le=128.0, allow_inf_nan=False)
    min_vram: int | None = Field(default=None, ge=8, le=192)
    max_price: float | None = Field(default=None, gt=0.0, le=20.0, allow_inf_nan=False)
    size_gb: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    format: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("requester_id")
    @classmethod
    def _v_requester_id(cls, value: str | None) -> str:
        return (value or "").strip()

    @model_validator(mode="after")
    def _v_ref(self) -> CreateCatBenchRequest:
        from blockquant.preflight import parse_model_ref

        clean, parsed_rev = parse_model_ref(self.model_id)
        self.model_id = clean
        if not self.revision.strip() and parsed_rev:
            self.revision = parsed_rev
        else:
            self.revision = self.revision.strip()
        return self


class StoreCatBenchRequest(BaseModel):
    svg_png_b64: str = Field(min_length=1)
    python_png_b64: str | None = None
    display_name: str = ""
    dry_run: bool = False

    @field_validator("display_name")
    @classmethod
    def _v_display_name(cls, value: str | None) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        # Validate that display_name yields a path-safe manifest key.
        norm_key(raw)
        return raw


