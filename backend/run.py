"""Local development entry point for the PromptShield Flask application."""

from backend.app import create_app
from backend.app.config import load_dotenv_file

load_dotenv_file()
app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
