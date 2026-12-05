"""Register the Flask route blueprints."""

from flask import Flask

from backend.app.routes.analytics_routes import analytics
from backend.app.routes.detection_routes import detection
from backend.app.routes.history_routes import history
from backend.app.routes.main_routes import main


def register_blueprints(app: Flask) -> None:
    app.register_blueprint(main)
    app.register_blueprint(detection)
    app.register_blueprint(analytics)
    app.register_blueprint(history)
