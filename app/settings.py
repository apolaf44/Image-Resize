from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # App
    RUNS_DIR: str = "runs"

    # Provider selector: "fal" | "replicate"
    PROVIDER: str = "fal"
    ALLOW_FALLBACK: bool = False  # si True: intenta provider alternativo

    # ----- replicate (opcional) -----
    REPLICATE_API_TOKEN: str | None = None
    REPLICATE_MODEL: str | None = None
    REPLICATE_MODEL_VERSION: str | None = None
    REPLICATE_TIMEOUT: int = 240

    # ----- FAL -----
    FAL_API_KEY: str | None = None
    FAL_MODEL: str = "fal-ai/flux-pro/v1/fill"  # endpoint: https://fal.run/<FAL_MODEL>

    # LLM keys
    OPENAI_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None

    # Net
    HTTP_TIMEOUT: int = 120

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
