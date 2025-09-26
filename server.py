from waitress import serve
from app import app  # your Flask app

serve(app, host="0.0.0.0", port=8080)
