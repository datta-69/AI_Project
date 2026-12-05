"""Server-rendered frontend routes."""

from __future__ import annotations

from pathlib import PurePosixPath

from flask import Blueprint, abort, current_app, render_template, send_from_directory

main = Blueprint("main", __name__)


@main.get("/")
def dashboard():
    return render_template("dashboard.html")


@main.get("/assets/<path:asset_path>")
def frontend_asset(asset_path: str):
    if PurePosixPath(asset_path).suffix not in {".css", ".js"}:
        abort(404)
    return send_from_directory(
        current_app.config["FRONTEND_SRC_DIR"],
        asset_path,
        max_age=0,
    )
