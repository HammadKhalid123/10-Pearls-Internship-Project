import os
from dotenv import load_dotenv

load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_API_KEY = os.getenv("AQICN_API_KEY")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT")
HOPSWORKS_HOST = os.getenv("HOPSWORKS_HOST", "eu-west.cloud.hopsworks.ai")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("weatheragent_GM")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY")

CITY_NAME = os.getenv("CITY_NAME", "Lahore")
CITY_LAT = float(os.getenv("CITY_LAT", 31.5204))
CITY_LON = float(os.getenv("CITY_LON", 74.3587))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", 15))
BACKFILL_DAYS = int(os.getenv("BACKFILL_DAYS", 60))
