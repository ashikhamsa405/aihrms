from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / '.env', extra='ignore')

    azure_openai_endpoint: str = ''
    azure_openai_api_key: str = ''
    azure_openai_api_version: str = '2024-08-01-preview'
    azure_openai_chat_deployment: str = ''
    azure_openai_embedding_deployment: str = ''

    azure_search_endpoint: str = ''
    azure_search_api_key: str = ''
    azure_search_index_name: str = 'policy-rag-index'

    policies_pdf_path: Path = BASE_DIR / 'data' / 'Company_Policy_Handbook_Sample.pdf'


settings = Settings()
