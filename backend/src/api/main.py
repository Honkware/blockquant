"""FastAPI server: the Discord bot calls this instead of running locally.

SECURITY: this service intentionally has no authentication in this branch. It
is designed to bind to ``127.0.0.1`` (see docs/API.md) and be reached only
from the local Discord bot or the local CLI.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from blockquant.models import (
    DEFAULT_CODEBOOK,
    ProviderName,
    QuantFormat,
    RunPodCloudType,
    validate_codebook,
    validate_hf_org,
    validate_model_id,
    validate_variants,
)

CELERY_OK = False

app = FastAPI(title="BlockQuant API", version="0.1.0")


class QuantRequest(BaseModel):
    model_id: str
    format: QuantFormat = QuantFormat.EXL3
    variants: list[str] = Field(default_factory=lambda: ["4.0"])
    provider: ProviderName = ProviderName.LOCAL
    hf_org: str = ""
    workspace: str | None = None
    parallel_mode: bool = False
    high_quality_bpws: list[str] = Field(default_factory=list)
    head_bits_8_bpws: list[str] = Field(default_factory=list)
    verify_quality: bool = True
    codebook: str = DEFAULT_CODEBOOK
    # RunPod settings
    runpod_api_key: str = ""
    runpod_gpu_type: str = "NVIDIA H100 80GB HBM3"
    runpod_cloud_type: RunPodCloudType = RunPodCloudType.COMMUNITY
    runpod_container_disk_gb: int = 150
    runpod_volume_gb: int = 100
    runpod_ssh_key_path: str = "~/.ssh/id_rsa"

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return validate_model_id(value)

    @field_validator("hf_org")
    @classmethod
    def _validate_hf_org(cls, value: str) -> str:
        return validate_hf_org(value)

    @field_validator("codebook")
    @classmethod
    def _validate_codebook(cls, value: str) -> str:
        return validate_codebook(value)

    @field_validator("runpod_container_disk_gb", "runpod_volume_gb")
    @classmethod
    def _validate_positive_gb(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("RunPod disk sizes must be positive")
        return value

    @model_validator(mode="after")
    def _validate_variants(self):
        self.variants = validate_variants(self.format, self.variants)
        self.high_quality_bpws = validate_variants(QuantFormat.EXL3, self.high_quality_bpws) if self.high_quality_bpws else []
        self.head_bits_8_bpws = validate_variants(QuantFormat.EXL3, self.head_bits_8_bpws) if self.head_bits_8_bpws else []
        return self


@app.get("/health")
async def health():
    return {"status": "ok", "celery": CELERY_OK}


@app.post("/api/v1/quant")
async def submit_job(request: QuantRequest):
    """Submit a quantization job."""
    raise HTTPException(503, "Background job queue not configured")


@app.get("/api/v1/jobs/{job_id}")
async def get_job(job_id: str):
    """Poll job status."""
    raise HTTPException(503, "Background job queue not configured")
