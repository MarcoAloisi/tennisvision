"""Web app. Run it with: uvicorn tennisvision.web:app"""

from tennisvision.web.api import create_app

app = create_app()
