from starlette.config import Config


env = Config()


AGENT_SERVICE_URL = env("AGENT_SERVICE_URL", cast=str, default="http://localhost:2024")
