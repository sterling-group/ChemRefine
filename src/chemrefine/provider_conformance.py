"""Check a trusted provider's read-only interface without submitting a workflow."""

from __future__ import annotations

import time
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

from chemrefine import remote_wire as wire
from chemrefine.broker import ResourceBroker
from chemrefine.errors import ConfigError
from chemrefine.provider_plugins import (
    API_VERSION,
    ComputeProvider,
    Quote,
    QuoteRequest,
    Receipt,
    provider_identity,
)
from chemrefine.providers import ProviderCapabilities, ProviderRegistry
from chemrefine.resources import ResourceName


class ConformanceReport(wire.Record):
    """Public metadata for one compatible request. No submission authority is issued."""

    api_version: str = API_VERSION
    identity: ResourceName
    provider_name: ResourceName
    capabilities_status: Literal["observed"] = "observed"
    partitions: tuple[ResourceName, ...]
    quote_id: ResourceName
    cost_usd: float | None = Field(ge=0, allow_inf_nan=False)
    currency: Literal["USD"] = "USD"
    expires_at: int = Field(gt=0)


_Model = TypeVar("_Model", bound=BaseModel)


def _fields(value: object, *, typed: bool = False) -> object:
    """Include excluded fields and nested models, which model_dump can silently drop."""
    content: object
    if isinstance(value, BaseModel):
        content = {key: _fields(v, typed=typed) for key, v in vars(value).items()}
    elif isinstance(value, tuple):
        content = tuple(_fields(v, typed=typed) for v in value)
    else:
        content = value
    return (type(value), content) if typed else content


def _validated(model: type[_Model], response: object) -> _Model:
    """Rebuild unchecked model copies and refuse coercions, subclasses and extra data."""
    try:
        if type(response) is not model:
            raise ValueError
        checked = model.model_validate(_fields(response), strict=True)
        if _fields(response, typed=True) != _fields(checked, typed=True):
            raise ValueError
        return checked
    except Exception:
        raise ConfigError(f"Invalid provider {model.__name__} record.") from None


def validate_capabilities(provider: ComputeProvider) -> ProviderCapabilities:
    """Require a current observation of the same deployment for conformance and discovery."""
    identity = provider_identity(provider)
    try:
        response = provider.capabilities()
    except Exception:
        raise ConfigError("Provider capability check failed.") from None
    row = _validated(ProviderCapabilities, response)
    if (
        row.controller is not None
        or provider_identity(provider) != identity
        or row.provider_identity not in (None, identity)
    ):
        raise ConfigError("Expected one stable provider deployment.")
    now = time.time()
    if row.observed is None or row.observed_at is None or not now - 900 < row.observed_at <= now:
        raise ConfigError("Provider did not supply a current observation.")
    return row


def validate_quote(request: QuoteRequest, quote: Quote) -> Quote:
    """Check the requested run, its input digest, USD terms and UTC expiration."""
    request = _validated(QuoteRequest, request)
    quote = _validated(Quote, quote)
    if quote.run_id != request.run_id or quote.payload_sha256 != request.payload_sha256:
        raise ConfigError("Provider quote does not match the requested run and payload.")
    if quote.expires_at <= time.time():
        raise ConfigError("Provider quote expired. Request a fresh quote.")
    return quote


def validate_receipt(
    request: QuoteRequest, receipt: Receipt, *, provider_job_id: str | None = None
) -> Receipt:
    """Bind every reply to the original workflow and any known provider job ID."""
    request = _validated(QuoteRequest, request)
    receipt = _validated(Receipt, receipt)
    if (
        receipt.run_id != request.run_id
        or receipt.payload_sha256 != request.payload_sha256
        or (provider_job_id is not None and receipt.provider_job_id != provider_job_id)
    ):
        raise ConfigError("Provider receipt does not match the requested run, payload or job.")
    return receipt


def check_provider(provider: ComputeProvider, request: QuoteRequest) -> ConformanceReport:
    """Read capabilities and request a single quote. No input bytes or jobs are sent.

    A successful check applies to the given requirements and selected partition.
    It does not test execution, collection or cancellation.
    """
    request = _validated(QuoteRequest, request)
    identity = provider_identity(provider)
    row = validate_capabilities(provider)
    offers = ResourceBroker(ProviderRegistry(providers=(row,))).find(request.requirements)
    if not offers:
        raise ConfigError("Provider cannot meet the requested resource requirements.")
    partitions = offers[0].partitions
    selected = request.partition or request.requirements.partition
    if (partitions and selected not in partitions) or (not partitions and selected is not None):
        raise ConfigError("Choose an exact matching partition only for a scheduler.")
    if request.requirements.needs_evidence and (
        not row.qualification or row.qualification.payload_sha256 != request.payload_sha256
    ):
        raise ConfigError("Provider qualification does not cover the requested payload.")
    try:
        response = provider.quote(request.model_copy(deep=True))
    except Exception:
        raise ConfigError("Provider quote request failed.") from None
    quote = validate_quote(request, response)
    if provider_identity(provider) != identity:
        raise ConfigError("Provider identity changed during quote review.")
    return ConformanceReport(
        identity=identity,
        provider_name=row.name,
        partitions=partitions,
        quote_id=quote.quote_id,
        cost_usd=quote.cost_usd,
        expires_at=quote.expires_at,
    )
