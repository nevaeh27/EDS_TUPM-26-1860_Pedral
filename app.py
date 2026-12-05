import json
import os
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from flask_wtf.csrf import CSRFProtect
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from analysis.pipeline import DataPipelineError, run_full_pipeline
from forms import LoginForm, RegisterForm
from models import User, db

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
SUMMARY_FILE = OUTPUTS_DIR / "tables" / "analysis_summary.json"

app = Flask(__name__, instance_relative_config=True)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-in-env")
csrf = CSRFProtect(app)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + str(
    Path(app.instance_path) / "app.db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"


@login_manager.user_loader
def load_user(user_id: str):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def load_or_run_analysis(force_refresh: bool = False) -> dict:
    if SUMMARY_FILE.exists() and not force_refresh:
        with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_full_pipeline(
        csv_path=BASE_DIR / "data" / "PV_EV_Charging_Dataset.csv",
        output_dir=OUTPUTS_DIR,
    )


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.strip().lower()
        existing = User.query.filter_by(email=normalized_email).first()
        if existing:
            flash("An account with that email already exists.")
            return render_template("register.html", form=form)

        new_user = User(
            email=normalized_email,
            password=generate_password_hash(form.password.data),
        )
        db.session.add(new_user)
        db.session.commit()
        flash("Account created successfully. Please sign in.")
        return redirect(url_for("login"))

    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.strip().lower()
        user = User.query.filter_by(email=normalized_email).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash("Signed in successfully.")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.")

    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return render_template("logout_confirm.html")


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    force_refresh = request.method == "POST"
    try:
        report = load_or_run_analysis(force_refresh=force_refresh)
        if force_refresh:
            flash("Pipeline re-executed and dashboard outputs refreshed.")
    except DataPipelineError as exc:
        flash(f"Pipeline error: {exc}")
        return render_template("dashboard.html", report=None)

    return render_template("dashboard.html", report=report)


@app.route("/analysis")
@login_required
def dataset_analysis():
    try:
        report = load_or_run_analysis(force_refresh=False)
    except DataPipelineError as exc:
        flash(f"Analysis view error: {exc}")
        report = None
    return render_template("dataset_analysis.html", report=report)


@app.route("/protected-outputs/static/<path:filename>")
@login_required
def protected_static_output(filename: str):
    target = OUTPUTS_DIR / "static"
    if not (target / filename).is_file():
        abort(404)
    return send_from_directory(target, filename)


@app.route("/protected-outputs/animations/<path:filename>")
@login_required
def protected_animation_output(filename: str):
    target = OUTPUTS_DIR / "animations"
    if not (target / filename).is_file():
        abort(404)
    return send_from_directory(target, filename)


@app.errorhandler(404)
def not_found(error):
    return render_template("base.html"), 404


with app.app_context():
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    db.create_all()

if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_enabled)