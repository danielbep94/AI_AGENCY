from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final

from dotenv import load_dotenv
from google.cloud import secretmanager

load_dotenv()

GCP_PROJECT_ID_ENV: Final[str] = "GCP_PROJECT_ID"
GOOGLE_CLOUD_PROJECT_ENV: Final[str] = "GOOGLE_CLOUD_PROJECT"


@dataclass(frozen=True)
class ProviderSecretSpec:
    provider: str
    secret_name_env: str
    target_env_vars: tuple[str, ...]
    default_secret_name: str


SECRET_SPECS: Final[tuple[ProviderSecretSpec, ...]] = (
    ProviderSecretSpec(
        provider="openai",
        secret_name_env="OPENAI_SECRET_NAME",
        target_env_vars=("OPENAI_API_KEY",),
        default_secret_name="openai-api-key",
    ),
    ProviderSecretSpec(
        provider="anthropic",
        secret_name_env="ANTHROPIC_SECRET_NAME",
        target_env_vars=("ANTHROPIC_API_KEY",),
        default_secret_name="anthropic-api-key",
    ),
    ProviderSecretSpec(
        provider="gemini",
        secret_name_env="GEMINI_SECRET_NAME",
        target_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        default_secret_name="gemini-api-key",
    ),
)


class SecretManagerConfigurationError(RuntimeError):
    """Raised when the Google Secret Manager configuration is incomplete."""


def _resolve_project_id(project_id: str | None) -> str:
    resolved = project_id or os.getenv(GCP_PROJECT_ID_ENV) or os.getenv(GOOGLE_CLOUD_PROJECT_ENV)
    if not resolved:
        raise SecretManagerConfigurationError(
            "Missing Google Cloud project id. Set GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT."
        )
    return resolved


def _access_secret_version(
    client: secretmanager.SecretManagerServiceClient,
    *,
    project_id: str,
    secret_name: str,
    version: str,
) -> str:
    secret_path = client.secret_version_path(project_id, secret_name, version)
    response = client.access_secret_version(request={"name": secret_path})
    return response.payload.data.decode("utf-8").strip()


def load_provider_api_keys(
    *,
    project_id: str | None = None,
    version: str = "latest",
    force_refresh: bool = False,
) -> dict[str, tuple[str, ...]]:
    """
    Load provider API keys from Google Secret Manager into process env vars.

    Authentication relies on Google Application Default Credentials.
    The function never logs or returns secret values.
    """

    resolved_project_id = _resolve_project_id(project_id)
    client = secretmanager.SecretManagerServiceClient()
    loaded_targets: dict[str, tuple[str, ...]] = {}

    for spec in SECRET_SPECS:
        if not force_refresh and all(os.getenv(var_name) for var_name in spec.target_env_vars):
            loaded_targets[spec.provider] = spec.target_env_vars
            continue

        secret_name = os.getenv(spec.secret_name_env, spec.default_secret_name)
        secret_value = _access_secret_version(
            client,
            project_id=resolved_project_id,
            secret_name=secret_name,
            version=version,
        )

        for target_env_var in spec.target_env_vars:
            os.environ[target_env_var] = secret_value

        loaded_targets[spec.provider] = spec.target_env_vars

    return loaded_targets


def require_env_var(env_var_name: str) -> str:
    """Return an environment variable or raise a clear error if it is missing."""

    value = os.getenv(env_var_name)
    if not value:
        raise SecretManagerConfigurationError(
            f"Environment variable {env_var_name} is not set. "
            "Load secrets first or check the secret name configuration."
        )
    return value
