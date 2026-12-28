"""
HTTP and WebSocket API for VPFS.

- Exposes REST endpoints for status, teams, fares, and position queries.
- Accepts real-time position updates via Socket.IO.
- Uses a shared match state in `fms` guarded by `fms.mutex`.
- Authenticates teams based on operating mode via `auth.authenticate`.
"""

import time
from pathlib import Path
import yaml
from collections import defaultdict
from threading import Lock

from functools import wraps

from flask import Flask, jsonify, request, render_template, send_from_directory, session, redirect, url_for
from flask_socketio import SocketIO, emit
from jsonschema.exceptions import ValidationError

from utils import Point
import fms
from jsonschema import validate
from threading import Thread
from auth import authenticate
from params import (MODE, OperatingMode, VIOLATION_STANDARD, VIOLATION_SEVERE, COLLISION_FINE,
                    IDLE_FINE, IDLE_REPUTATION,
                    TELEOP_FINE, TELEOP_REPUTATION, RESCUE_FINE, RESCUE_REPUTATION, ALPHA_MIN, ALPHA_MAX, ALPHA_DEFAULT, MIN_FARES_TO_RANK)
from team import Team

# fms.py already inserts Databases/ into sys.path, so recorder is importable here.
try:
    import recorder
except ImportError:
    recorder = None

# ---------------------------------------------------------------------------
# Per-IP token bucket rate limiter
# ---------------------------------------------------------------------------
class _TokenBucket:
    """Thread-safe token bucket for a single IP address."""
    __slots__ = ('_tokens', '_last', '_rate', '_capacity', '_lock')

    def __init__(self, rate: float, capacity: float):
        self._rate = rate          # tokens added per second
        self._capacity = capacity  # maximum token count
        self._tokens = capacity
        self._last = time.monotonic()
        self._lock = Lock()

    def consume(self) -> bool:
        """Try to consume one token. Returns True if allowed, False if rate-limited."""
        with self._lock:
            now = time.monotonic()
            self._tokens = min(
                self._capacity,
                self._tokens + (now - self._last) * self._rate
            )
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


class _RateLimiter:
    """Maps each remote IP to its own TokenBucket."""
    # Allow 10 req/s on average (2× the intended 5 Hz publish rate),
    # with a burst capacity of 15 tokens.
    RATE = 10.0
    CAPACITY = 15.0

    def __init__(self):
        self._buckets: dict[str, _TokenBucket] = defaultdict(
            lambda: _TokenBucket(self.RATE, self.CAPACITY)
        )
        self._lock = Lock()

    def is_allowed(self, ip: str) -> bool:
        with self._lock:
            bucket = self._buckets[ip]
        return bucket.consume()


_rate_limiter = _RateLimiter()

# ---------------------------------------------------------------------------
# Load admin credentials
# ---------------------------------------------------------------------------
_admin_config_path = Path(__file__).resolve().parents[1] / "Config" / "admin.yaml"
with open(_admin_config_path) as _f:
    _admin_cfg = yaml.safe_load(_f)

# Referee credentials: {ref_id: {"name": str, "code": str}}
_referees: dict = _admin_cfg.get("referees", {})

# Create Flask app and Socket.IO wrapper
# Configure template and static folders for map monitor
app = Flask(__name__,
            template_folder='../Dashboard/templates',
            static_folder='../Dashboard/static')
app.secret_key = _admin_cfg["secret_key"]
sock = SocketIO(app)

def require_admin(f):
    """Decorator that enforces admin session auth.
    API routes get a 401 JSON response; page routes redirect to login."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("admin_authenticated"):
            if request.path.startswith("/api/"):
                return jsonify({"success": False, "message": "Unauthorized"}), 401
            return redirect(url_for("serve_admin_login"))
        return f(*args, **kwargs)
    return decorated


def require_referee(f):
    """Decorator that enforces referee session auth.
    API routes get a 401 JSON response; page routes redirect to referee login."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("referee_authenticated"):
            if request.path.startswith("/api/"):
                return jsonify({"success": False, "message": "Unauthorized"}), 401
            return redirect(url_for("serve_referee_login"))
        return f(*args, **kwargs)
    return decorated

# Optionally initialize lab-specific modules
app.app_context().push()
if MODE == OperatingMode.LAB:
    # Lab-only support code (import side effects, config, etc.)
    import lab_tms
    lab_tms.IDK = ""

@app.route("/")
def serve_root():
    """Health check endpoint."""
    return "VPFS is alive!\n"

@app.route("/dashboard")
def serve_map_monitor():
    """Serve the map monitor interface."""
    return render_template('dashboard.html')

@app.route("/admin")
@require_admin
def serve_admin():
    """Serve the admin panel interface."""
    return render_template('admin.html')

@app.route("/admin/login", methods=["GET"])
def serve_admin_login():
    """Serve the admin login page."""
    if session.get("admin_authenticated"):
        return redirect(url_for("serve_admin"))
    return render_template('login.html', error=None)

@app.route("/admin/login", methods=["POST"])
def do_admin_login():
    """Validate the submitted admin code and create a session."""
    code = request.form.get("code", "")
    if code == _admin_cfg["code"]:
        session["admin_authenticated"] = True
        return redirect(url_for("serve_admin"))
    return render_template('login.html', error="Invalid code")

@app.route("/admin/logout", methods=["POST"])
def do_admin_logout():
    """Clear the admin session."""
    session.pop("admin_authenticated", None)
    return redirect(url_for("serve_admin_login"))


# ---------------------------------------------------------------------------
# Referee panel routes
# ---------------------------------------------------------------------------
@app.route("/referee")
@require_referee
def serve_referee():
    """Serve the referee judging interface."""
    return render_template("referee.html",
                           referee_name=session.get("referee_name", "Referee"),
                           referee_id=session.get("referee_id", ""))


@app.route("/referee/login", methods=["GET"])
def serve_referee_login():
    """Serve the referee login page."""
    if session.get("referee_authenticated"):
        return redirect(url_for("serve_referee"))
    return render_template("referee_login.html", error=None)


@app.route("/referee/login", methods=["POST"])
def do_referee_login():
    """Validate the submitted referee code and create a session."""
    code = request.form.get("code", "")
    for ref_id, ref_info in _referees.items():
        if code == ref_info.get("code", ""):
            session["referee_authenticated"] = True
            session["referee_id"] = ref_id
            session["referee_name"] = ref_info.get("name", ref_id)
            return redirect(url_for("serve_referee"))
    return render_template("referee_login.html", error="Invalid referee code")


@app.route("/referee/logout", methods=["POST"])
def do_referee_logout():
    """Clear the referee session."""
    session.pop("referee_authenticated", None)
    session.pop("referee_id", None)
    session.pop("referee_name", None)
    return redirect(url_for("serve_referee_login"))


# -- Referee API --------------------------------------------------------------

def _team_fare_state(team):
    """Return (fare_state, fare_uid, fare_type) for a team. Must be called under fms.mutex."""
    fare_state = fare_uid = fare_type = None
    if team.currentFare is not None:
        fare_idx = team.currentFare
        if 0 <= fare_idx < len(fms.fares):
            f = fms.fares[fare_idx]
            fare_uid = f.unique_id
            fare_type = f.type.name
            if f.pickedUp and f.inPosition:
                fare_state = "at_dropoff"
            elif f.pickedUp:
                fare_state = "to_dropoff"
            elif f.inPosition:
                fare_state = "at_pickup"
            else:
                fare_state = "to_pickup"
    return fare_state, fare_uid, fare_type


def _violation_counts(team):
    return {"STANDARD": team.standard_violations, "SEVERE": team.severe_violations,
            "COLLISION": team.collisions, "IDLE": team.idles, "RESCUE": team.rescues}


@app.route("/api/referee/teams")
@require_referee
def api_referee_teams():
    """Returns all active teams with their fare status and assigned referee."""
    with fms.mutex:
        match_id = fms.matchNum
        teams_data = []
        for team in sorted(fms.teams.values(), key=lambda t: t.number):
            fare_state, fare_uid, fare_type = _team_fare_state(team)
            teams_data.append({
                "number":    team.number,
                "name":      getattr(team, "name", f"Team {team.number}"),
                "fareState": fare_state,
                "fareUid":   fare_uid,
                "fareType":  fare_type,
            })

    assignments = {}
    if recorder and match_id:
        try:
            assignments = recorder.get_assignments(match_id)
        except Exception as exc:
            print(f"[referee] get_assignments error: {exc}")

    for t in teams_data:
        ref_id = assignments.get(t["number"])
        t["assignedReferee"] = ref_id
        t["assignedRefereeName"] = _referees.get(ref_id, {}).get("name", ref_id) if ref_id else None

    return jsonify({"teams": teams_data, "matchId": match_id})


@app.route("/api/referee/assign", methods=["POST"])
@require_referee
def api_referee_assign():
    """Assign the current referee to a team for this match.

    Clears any previous assignment for this referee first (one-team-at-a-time rule).
    """
    data = request.get_json(silent=True) or {}
    team_id = data.get("teamId")
    if team_id is None:
        return jsonify({"success": False, "message": "teamId required"}), 400

    referee_id = session["referee_id"]
    with fms.mutex:
        match_id = fms.matchNum
        if team_id not in fms.teams:
            return jsonify({"success": False, "message": "Team not found"}), 404

    if recorder and match_id:
        # record_assignment internally clears the old assignment first.
        recorder.record_assignment(match_id, team_id, referee_id)

    return jsonify({"success": True})


@app.route("/api/referee/unassign", methods=["POST"])
@require_referee
def api_referee_unassign():
    """Remove the current referee's assignment so the team becomes free."""
    referee_id = session["referee_id"]
    with fms.mutex:
        match_id = fms.matchNum

    if recorder and match_id:
        recorder.clear_referee_assignments(match_id, referee_id)

    return jsonify({"success": True})


@app.route("/api/referee/team/<int:team_id>/state")
@require_referee
def api_referee_team_state(team_id):
    """Returns live fare status, karma, and per-fare violation/achievement counts for a team."""
    with fms.mutex:
        match_id = fms.matchNum
        if team_id not in fms.teams:
            return jsonify({"success": False, "message": "Team not found"}), 404
        team = fms.teams[team_id]
        fare_state, fare_uid, fare_type = _team_fare_state(team)
        karma = team.karma

        # Show match-level totals in the counter; fare-level counters are for Safety First only
        violations = _violation_counts(team)
        achievements = {"ZERO_DUCKS_GIVEN": 0, "YOU_SPIN_ME_ROUND": 0}
        safety_first_on_track = False
        holding_out_on_track  = False
        look_ma_on_track      = False

        if team.currentFare is not None and 0 <= team.currentFare < len(fms.fares):
            f = fms.fares[team.currentFare]
            achievements = {
                "ZERO_DUCKS_GIVEN":  1 if "ZERO_DUCKS_GIVEN"  in f.achievements else 0,
                "YOU_SPIN_ME_ROUND": 1 if "YOU_SPIN_ME_ROUND" in f.achievements else 0,
            }
            safety_first_on_track = (f.standard_violations == 0 and f.severe_violations == 0)
            holding_out_on_track  = (f.type.name == "SPECIAL")
            look_ma_on_track      = (team.number not in f.dropped_teams
                                     and team.number not in f.teleop_teams)

    return jsonify({
        "success":             True,
        "matchRunning":        fms.matchRunning,
        "fareUid":             fare_uid,
        "fareState":           fare_state,
        "fareType":            fare_type,
        "karma":               karma,
        "violations":          violations,
        "teleop":              team.teleop,
        "teleops":             team.teleops,
        "sirenOk":             team.currentFare is None or fms.fares[team.currentFare].sirenOk,
        "achievements":        achievements,
        "safetyFirstOnTrack": safety_first_on_track,
        "holdingOutOnTrack":  holding_out_on_track,
        "lookMaOnTrack":      look_ma_on_track,
    })


@app.route("/api/referee/team/<int:team_id>/violation", methods=["POST"])
@require_referee
def api_referee_violation(team_id):
    """Add (delta=1) or undo (delta=-1) a violation, with immediate live karma impact.

    Violations can be applied at any time — no active fare required.
    When a fare is active its per-fare counter is also updated (used for Safety First).
    """
    data  = request.get_json(silent=True) or {}
    vtype = data.get("type", "").upper()
    delta = data.get("delta", 0)

    # (reputation lost, cash lost, team counters, per-fare counter)
    kinds = {
        "STANDARD":  (VIOLATION_STANDARD, 0, ("standard_violations",), "standard_violations"),
        "SEVERE":    (VIOLATION_SEVERE, 0, ("severe_violations",), "severe_violations"),
        "COLLISION": (VIOLATION_SEVERE, COLLISION_FINE, ("collisions",), "severe_violations"),
        "IDLE":      (IDLE_REPUTATION, IDLE_FINE, ("idles",), None),
        "RESCUE":    (RESCUE_REPUTATION, RESCUE_FINE, ("rescues",), None),
    }
    if vtype not in kinds:
        return jsonify({"success": False, "message": f"type must be one of {tuple(kinds)}"}), 400
    if delta not in (1, -1):
        return jsonify({"success": False, "message": "delta must be 1 or -1"}), 400

    penalty, cash_penalty, counters, fare_counter = kinds[vtype]
    referee_id = session["referee_id"]

    with fms.mutex:
        if not fms.matchRunning:
            return jsonify({"success": False, "message": "Match is not running"}), 409
        match_id = fms.matchNum
        if team_id not in fms.teams:
            return jsonify({"success": False, "message": "Team not found"}), 404
        team = fms.teams[team_id]

        fare_obj = None
        fare_uid = None
        if team.currentFare is not None and 0 <= team.currentFare < len(fms.fares):
            fare_obj = fms.fares[team.currentFare]
            fare_uid = fare_obj.unique_id

        # Nothing to undo if none has been recorded
        if delta == 1 or getattr(team, counters[0]) > 0:
            team.karma = max(-100, min(100, team.karma - delta * penalty))
            team.money -= delta * cash_penalty
            for name in counters:
                setattr(team, name, getattr(team, name) + delta)
            if fare_obj is not None and fare_counter:  # also track on the fare for Safety First
                setattr(fare_obj, fare_counter, max(0, getattr(fare_obj, fare_counter) + delta))
            # A manual rescue forfeits the held fare; undoing it does not restore the fare
            if vtype == "RESCUE" and delta == 1 and fare_obj is not None and not fare_obj.completed:
                fare_obj.isActive = False
                fare_obj.dropped_teams.add(team_id)
                team.currentFare = None

        violations_resp = _violation_counts(team)

    if recorder and match_id:
        if delta == 1:
            recorder.record_violation(match_id, team_id, fare_uid, vtype, referee_id)
        else:
            recorder.delete_latest_violation(match_id, team_id, vtype)

    return jsonify({"success": True, "violations": violations_resp})


@app.route("/api/referee/team/<int:team_id>/no_siren", methods=["POST"])
@require_referee
def api_referee_no_siren(team_id):
    """Toggle whether the siren ran for the whole of the team's emergency fare."""
    with fms.mutex:
        team = fms.teams.get(team_id)
        if team is None or team.currentFare is None:
            return jsonify({"success": False, "message": "Team has no active fare"}), 400
        fare_obj = fms.fares[team.currentFare]
        if not fare_obj.is_emergency:
            return jsonify({"success": False, "message": "Not an emergency fare"}), 400
        fare_obj.sirenOk = not fare_obj.sirenOk
        return jsonify({"success": True, "sirenOk": fare_obj.sirenOk})


@app.route("/api/referee/team/<int:team_id>/achievement", methods=["POST"])
@require_referee
def api_referee_achievement(team_id):
    """Grant a manual achievement for the team's current fare (one per fare per type).

    You Spin Me Round is limited to once per team per match.
    The bonus is applied at fare delivery inside pay_fare().
    """
    data  = request.get_json(silent=True) or {}
    atype = data.get("type", "").upper()

    _MANUAL_ACHIEVEMENTS = ("ZERO_DUCKS_GIVEN", "YOU_SPIN_ME_ROUND")
    if atype not in _MANUAL_ACHIEVEMENTS:
        return jsonify({"success": False,
                        "message": f"type must be one of {_MANUAL_ACHIEVEMENTS}"}), 400

    referee_id = session["referee_id"]

    with fms.mutex:
        if not fms.matchRunning:
            return jsonify({"success": False, "message": "Match is not running"}), 409
        match_id = fms.matchNum
        if team_id not in fms.teams:
            return jsonify({"success": False, "message": "Team not found"}), 404
        team = fms.teams[team_id]

        if team.currentFare is None or not (0 <= team.currentFare < len(fms.fares)):
            return jsonify({"success": False, "message": "Team has no active fare"}), 400
        fare_obj = fms.fares[team.currentFare]
        fare_uid = fare_obj.unique_id

        if fare_obj.is_emergency:
            return jsonify({"success": False,
                            "message": "This achievement does not apply to emergency fares"}), 400

        if atype in fare_obj.achievements:
            return jsonify({"success": False, "message": "Achievement already granted for this fare"}), 400

        if atype == "YOU_SPIN_ME_ROUND":
            if team_id in fms.spin_round_awarded:
                return jsonify({"success": False,
                                "message": "You Spin Me Round already awarded this match"}), 400
            fms.spin_round_awarded.add(team_id)

        fare_obj.achievements.add(atype)
        achievements_resp = {
            "ZERO_DUCKS_GIVEN":  1 if "ZERO_DUCKS_GIVEN"  in fare_obj.achievements else 0,
            "YOU_SPIN_ME_ROUND": 1 if "YOU_SPIN_ME_ROUND" in fare_obj.achievements else 0,
        }

    if recorder and match_id:
        recorder.record_achievement(match_id, team_id, fare_uid, atype, referee_id)

    return jsonify({"success": True, "achievements": achievements_resp})

@app.route('/assets/<path:filename>')
def serve_assets(filename):
    """Serve static assets (map and duck images)."""
    assets_path = Path(__file__).parent.parent / 'Assets'
    return send_from_directory(assets_path, filename)

@app.route("/match")
def serve_status():
    """
    Returns match/server status for the authenticated team.
    Query params:
      - auth: team code or team number depending on mode
    """
    auth_code = request.args.get("auth")  # None if missing
    team = authenticate(auth_code) if auth_code else -1

    # Update last poll time if team exists
    if team in fms.teams:
        fms.teams[team].lastStatus = time.time()

    # Return snapshot of match state (with lock)
    with fms.mutex:
        return jsonify({
            "mode": MODE.value,
            "match": fms.matchNum,
            "matchSeed": fms.matchSeed,
            "matchStart": fms.matchRunning,
            "matchPaused": fms.matchPaused,
            "timeRemain": fms.matchEndTime - time.time() if fms.matchRunning else fms.matchTimeRemain,
            "inMatch": team in fms.teams,
            "team": team,
        })

@app.route("/dashboard/teams")
def serve_teams():
    """
    Returns a list of teams with money, rep, current fare, and last update times.
    Intended for dashboard/monitoring use.
    """
    data = []
    try:
        alphas = _team_alphas()
    except OSError:  # Lab mode may run without teams.yaml
        alphas = {}
    with fms.mutex:
        for team in fms.teams.values():
            fare_state = None
            if team.currentFare is not None:
                fare_idx = team.currentFare
                if 0 <= fare_idx < len(fms.fares):
                    f = fms.fares[fare_idx]
                    if f.pickedUp and f.inPosition:
                        fare_state = "at_dropoff"
                    elif f.pickedUp:
                        fare_state = "to_dropoff"
                    elif f.inPosition:
                        fare_state = "at_pickup"
                    else:
                        fare_state = "to_pickup"
            data.append({
                "number": team.number,
                "money": team.money,
                "rep": team.karma,
                "currentFare": team.currentFare,
                "fareState": fare_state,
                "position": {
                    "x": team.pos.x,
                    "y": team.pos.y
                },
                "lastPosUpdate": team.lastPosUpdate,
                "lastStatus": team.lastStatus,
                "teleop": team.teleop,
                "alpha": alphas.get(team.number, ALPHA_DEFAULT)
            })
    return jsonify(data)

@app.route("/api/map/teams")
def serve_map_teams():
    """
    Returns team configuration for map monitor.
    Maps team numbers to duck colors.
    """
    # Duck color mapping (9 teams max)
    duck_colors = ["Blue.png", "Red.png", "Green.png", "Yellow.png", "Purple.png", "Brown.png", "Grey.png", "Violet.png", "Cyan.png"]
    
    teams_data = []
    with fms.mutex:
        for idx, team in enumerate(sorted(fms.teams.values(), key=lambda t: t.number)):
            teams_data.append({
                "id": team.number,
                "name": getattr(team, 'name', f"Team {team.number}"),
                "duck": duck_colors[idx % len(duck_colors)]
            })
    return jsonify(teams_data)

@app.route("/api/map/positions")
def serve_map_positions():
    """
    Returns current normalized positions (0-1 range) for all teams.
    """
    positions = {}
    with fms.mutex:
        for team in fms.teams.values():
            # Positions are already normalized in the system
            positions[team.number] = {
                "x": team.pos.x,
                "y": team.pos.y
            }
    return jsonify(positions)

@app.route("/api/admin/known-teams")
@require_admin
def serve_known_teams():
    """
    Returns all registered teams from teams.yaml as [{number, name}].
    Used by the admin UI to populate the team picker for a round.
    """
    try:
        yaml_path = Path(__file__).parent.parent / 'Config' / 'teams.yaml'
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        teams_list = [
            {"number": kit_id, "name": info["name"]}
            for kit_id, info in data["teams"].items()
        ]
        teams_list.sort(key=lambda t: t["number"])
        return jsonify(teams_list)
    except Exception as e:
        print(f"Error loading known teams: {e}")
        return jsonify([])

@app.route("/api/admin/current-teams")
@require_admin
def serve_current_teams():
    """
    Returns current teams with their names for admin panel.
    """
    teams_data = []
    with fms.mutex:
        for team in sorted(fms.teams.values(), key=lambda t: t.number):
            teams_data.append({
                "number": team.number,
                "name": getattr(team, 'name', f"Team {team.number}"),
                "money": team.money,
                "rep": team.karma
            })
    return jsonify(teams_data)

@app.route("/api/admin/auto-register-teams", methods=["POST"])
@require_admin
def auto_register_teams():
    """
    Register all teams from teams.yaml automatically.
    Clears any existing teams and populates fms.teams from the config file.
    """
    try:
        yaml_path = Path(__file__).parent.parent / 'Config' / 'teams.yaml'
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        teams_cfg = data.get('teams', {})

        with fms.mutex:
            fms.release_fares(set(fms.teams))
            fms.teams.clear()
            for kit_id, info in teams_cfg.items():
                check_fails = info.get('check_fails', 0)
                team = Team(kit_id, check_fails)
                team.name = info['name']
                fms.teams[kit_id] = team

        duck_colors = ["Blue.png", "Red.png", "Green.png", "Yellow.png", "Purple.png", "Brown.png", "Grey.png", "Violet.png", "Cyan.png"]
        with fms.mutex:
            teams_data = []
            positions = {}
            for idx, team in enumerate(sorted(fms.teams.values(), key=lambda t: t.number)):
                teams_data.append({
                    "id": team.number,
                    "name": getattr(team, 'name', f"Team {team.number}"),
                    "duck": duck_colors[idx % len(duck_colors)]
                })
                positions[team.number] = {
                    "x": team.pos.x,
                    "y": team.pos.y
                }

        sock.emit('initial_state', {
            'teams': teams_data,
            'positions': positions
        })

        return jsonify({
            "success": True,
            "message": f"Auto-registered {len(teams_cfg)} team(s) from teams.yaml",
            "teams": len(teams_cfg)
        })
    except Exception as e:
        print(f"Error auto-registering teams: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/admin/configure-teams", methods=["POST"])
@require_admin
def configure_teams():
    """
    Configure teams for the match.
    Expects JSON: {"teams": [{"number": int, "name": str}, ...]}
    """
    
    try:
        data = request.get_json()
        teams = data.get('teams', [])
        
        if not teams:
            return jsonify({"success": False, "message": "No teams provided"}), 400

        # Load check_fails for each kit from teams.yaml
        yaml_path = Path(__file__).parent.parent / 'Config' / 'teams.yaml'
        with open(yaml_path) as f:
            teams_cfg = yaml.safe_load(f)['teams']
        
        with fms.mutex:
            # Clear existing teams
            fms.release_fares(set(fms.teams))
            fms.teams.clear()
            
            # Add new teams
            for team_data in teams:
                team_number = team_data['number']
                team_name = team_data['name']
                check_fails = teams_cfg.get(team_number, {}).get('check_fails', 0)

                team = Team(team_number, check_fails)
                team.name = team_name
                fms.teams[team_number] = team
        
        # Broadcast update to map monitor clients
        duck_colors = ["Blue.png", "Red.png", "Green.png", "Yellow.png", "Purple.png", "Brown.png", "Grey.png", "Violet.png", "Cyan.png"]
        with fms.mutex:
            teams_data = []
            positions = {}
            for idx, team in enumerate(sorted(fms.teams.values(), key=lambda t: t.number)):
                teams_data.append({
                    "id": team.number,
                    "name": getattr(team, 'name', f"Team {team.number}"),
                    "duck": duck_colors[idx % len(duck_colors)]
                })
                positions[team.number] = {
                    "x": team.pos.x,
                    "y": team.pos.y
                }
        
        sock.emit('initial_state', {
            'teams': teams_data,
            'positions': positions
        })
        
        return jsonify({
            "success": True,
            "message": f"Successfully configured {len(teams)} team(s)",
            "teams": len(teams)
        })
    
    except Exception as e:
        print(f"Error configuring teams: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/admin/clear-teams", methods=["POST"])
@require_admin
def clear_teams():
    """
    Clear all teams from the match.
    """
    
    try:
        with fms.mutex:
            fms.release_fares(set(fms.teams))
            fms.teams.clear()
        
        # Broadcast update to map monitor
        sock.emit('initial_state', {
            'teams': [],
            'positions': {}
        })
        
        return jsonify({"success": True, "message": "All teams cleared"})
    except Exception as e:
        print(f"Error clearing teams: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route("/api/admin/remove-team/<int:team_number>", methods=["DELETE"])
@require_admin
def remove_team(team_number):
    """
    Remove a specific team from the match.
    """
    
    try:
        with fms.mutex:
            if team_number not in fms.teams:
                return jsonify({"success": False, "message": f"Team {team_number} not found"}), 404
            
            fms.release_fares({team_number})
            del fms.teams[team_number]
        
        # Broadcast update to map monitor
        duck_colors = ["Blue.png", "Red.png", "Green.png", "Yellow.png", "Purple.png", "Brown.png", "Grey.png", "Violet.png", "Cyan.png"]
        with fms.mutex:
            teams_data = []
            positions = {}
            for idx, team in enumerate(sorted(fms.teams.values(), key=lambda t: t.number)):
                teams_data.append({
                    "id": team.number,
                    "name": getattr(team, 'name', f"Team {team.number}"),
                    "duck": duck_colors[idx % len(duck_colors)]
                })
                positions[team.number] = {
                    "x": team.pos.x,
                    "y": team.pos.y
                }
        
        sock.emit('initial_state', {
            'teams': teams_data,
            'positions': positions
        })
        
        return jsonify({"success": True, "message": f"Team {team_number} removed"})
    except Exception as e:
        print(f"Error removing team: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

def serve_fares(extended: bool, include_expired: bool):
    """
    Helper to serialize fares.
    - extended: include internal fields for dashboard or current-fare views.
    - include_expired: include fares that are no longer active.
    """
    data = []
    with fms.mutex:
        for idx, fare in enumerate(fms.fares):
            if fare.isActive or include_expired:
                data.append(fare.to_json_dict(idx, extended))
        return jsonify(data)

@app.route("/fares")
def serve_fares_normal():
    """
    Client-visible fare list.
    Query params:
      - all=true|false to include expired fares.
    """
    return serve_fares(
        False,
        request.args.get("all", default=False, type=lambda st: st.lower() == "true"),
    )

@app.route("/fares/claim/<int:idx>")
def claim_fare(idx: int):
    """
    Claims a fare for the authenticated team.
    - Path: idx is the fare index.
    - Query: auth carries code/team depending on mode.
    Only allowed while the match is running.
    """
    team = authenticate(request.args.get("auth", default=""))
    with fms.mutex:
        success = False
        message = f"Team {team} has successfully claimed fare {idx}"
        if team == -1:
            message = "Authentication failed"
        elif not fms.matchRunning:
            message = "Match is not running"
        elif team in fms.teams.keys():
            if idx < len(fms.fares):
                claimant, new = fms.teams[team], fms.fares[idx]
                # A team may give up its current fare to take an emergency fare
                if (new.is_emergency and new.team is None and new.isActive
                        and claimant.currentFare is not None):
                    held = fms.fares[claimant.currentFare]
                    if not held.is_emergency and not held.completed:
                        held.abandon_for_emergency(claimant.currentFare, claimant)
                err = new.claim_fare(idx, claimant)
                if err is None:
                    success = True
                else:
                    message = err
            else:
                message = f"Could not find fare with ID {idx}"
        else:
            message = f"Team {team} not in this match"

        return jsonify({
            "success": success,
            "message": message
        })

@app.route("/fares/drop/<int:idx>")
def drop_fare(idx: int):
    """
    Drops a previously claimed fare, returning it to the pool.
    - Path: idx is the fare index.
    - Query: auth carries code/team depending on mode.
    Only the team that claimed the fare may drop it. If the fare has already been
    picked up, the fare's reputation value is deducted from the team's karma.
    Only allowed while the match is running.
    """
    team = authenticate(request.args.get("auth", default=""))
    with fms.mutex:
        success = False
        message = f"Team {team} has successfully dropped fare {idx}"
        if team == -1:
            message = "Authentication failed"
        elif not fms.matchRunning:
            message = "Match is not running"
        elif team in fms.teams.keys():
            if idx < len(fms.fares):
                err = fms.fares[idx].drop_fare(idx, fms.teams[team])
                if err is None:
                    success = True
                else:
                    message = err
            else:
                message = f"Could not find fare with ID {idx}"
        else:
            message = f"Team {team} not in this match"

        return jsonify({
            "success": success,
            "message": message
        })

@app.route("/teleop/<any(start, stop):action>")
def teleop(action: str):
    """
    Declares that a team is taking over (start) or handing back (stop) its vehicle.
    - Query: auth carries the team code.
    Each start during a running match costs cash and reputation; repeating it
    while already teleoperating is free.
    """
    team_id = authenticate(request.args.get("auth", default=""))
    if team_id == -1:
        return jsonify({"success": False, "message": "Authentication failed"}), 401

    charged, fare_uid = False, None
    with fms.mutex:
        team = fms.teams.get(team_id)
        if team is None:
            return jsonify({"success": False, "message": f"Team {team_id} not in this match"})
        if action == "stop":
            team.teleop = False
            return jsonify({"success": True, "message": f"Team {team_id} is autonomous again"})
        if not fms.matchRunning:
            return jsonify({"success": False, "message": "Match is not running"})
        if not team.teleop:
            charged = True
            team.teleop = True
            team.teleops += 1
            team.money -= TELEOP_FINE
            team.karma = max(-100, min(100, team.karma - TELEOP_REPUTATION))
            if team.currentFare is not None:
                fare = fms.fares[team.currentFare]
                fare.teleop_teams.add(team_id)
                fare_uid = fare.unique_id
        match_id = fms.matchNum

    if charged and recorder:
        recorder.record_violation(match_id, team_id, fare_uid, "TELEOP", "TEAM")

    return jsonify({"success": True, "message": f"Team {team_id} is teleoperating"})

@app.route("/fares/current/<int:team>")
def current_fare(team: int):
    """
    Returns the currently assigned fare (with extended info) for a team number.
    Requires authentication - teams can only query their own current fare.
    Query params:
      - auth: team code or team number depending on mode
    """
    authenticated_team = authenticate(request.args.get("auth", default=""))
    if authenticated_team == -1:
        return jsonify({"fare": None, "message": "Authentication failed"}), 401
    if authenticated_team != team:
        return jsonify({"fare": None, "message": f"Access denied: Team {authenticated_team} cannot view Team {team}'s fare"}), 403

    with fms.mutex:
        fare_dict = None
        message = ""
        if team in fms.teams.keys():
            fare_idx = fms.teams[team].currentFare
            if fare_idx is None:
                message = f"Team {team} does not have an active fare."
            else:
                fare = fms.fares[fare_idx]
                fare_dict = fare.to_json_dict(fare_idx, True)
        else:
            message = f"Team {team} not in this match."

        return jsonify({
            "fare": fare_dict,
            "message": message
        })

@app.route("/teams/status/<int:team>")
def team_status(team: int):
    """
    Returns the current status (money and reputation) for the authenticated team.
    Query params:
      - auth: team code or team number depending on mode
    """
    authenticated_team = authenticate(request.args.get("auth", default=""))
    if authenticated_team == -1:
        return jsonify({"status": None, "message": "Authentication failed"}), 401
    if authenticated_team != team:
        return jsonify({"status": None, "message": f"Access denied: Team {authenticated_team} cannot view Team {team}'s status"}), 403

    with fms.mutex:
        if team not in fms.teams:
            return jsonify({"status": None, "message": f"Team {team} not in this match"}), 404
        t = fms.teams[team]
        return jsonify({
            "status": {
                "team": team,
                "money": t.money,
                "reputation": t.karma,
            },
            "message": ""
        })

@app.route("/api/admin/match/configure", methods=["POST"])
@require_admin
def admin_configure_match():
    """
    Configure the next match number and duration.
    Expects JSON: {"match_number": int, "duration_minutes": float}
    """
    try:
        data = request.get_json()
        match_number     = int(data["match_number"])
        duration_seconds = int(float(data["duration_minutes"]) * 60)
        seed             = int(data["seed"]) if "seed" in data and data["seed"] != "" else None
        fms.config_match(match_number, duration_seconds, seed)
        used_seed = seed if seed is not None else match_number
        return jsonify({"success": True, "message": f"Match {match_number} configured ({duration_seconds}s, seed={used_seed})"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 400

@app.route("/api/admin/match/start", methods=["POST"])
@require_admin
def admin_start_match():
    """Start the configured match."""
    try:
        error = fms.start_match()
        if error:
            return jsonify({"success": False, "message": error}), 409
        return jsonify({"success": True, "message": "Match started"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 400

@app.route("/api/admin/match/stop", methods=["POST"])
@require_admin
def admin_stop_match():
    """Pause the running match, holding the remaining time."""
    try:
        fms.pause_match()
        return jsonify({"success": True, "message": "Match paused"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 400

# Whether database recording is enabled (toggled from admin panel)
_recording_enabled = True

# Whether fare route lines are shown on the map dashboard
_fare_lines_visible = True

# Whether spawn points are shown on the map dashboard
_spawn_points_visible = False

# Whether ranking only shows teams with completed fares (True) or all teams (False)
_ranking_completed_only = True

@app.route("/api/settings/recording", methods=["GET"])
def get_recording_setting():
    """Public endpoint — returns whether database recording is enabled."""
    return jsonify({"enabled": recorder.is_recording_enabled()})


@app.route("/api/admin/recording", methods=["POST"])
@require_admin
def set_recording_setting():
    """Enable or disable database recording."""
    global _recording_enabled
    data = request.get_json()
    enabled = bool(data.get("enabled", True))
    _recording_enabled = enabled
    recorder.set_recording_enabled(enabled)
    return jsonify({"success": True, "enabled": enabled})


@app.route("/api/settings/fare-lines", methods=["GET"])
def get_fare_lines_setting():
    """Public endpoint — returns whether fare route lines should be shown."""
    return jsonify({"visible": _fare_lines_visible})

@app.route("/api/settings/spawn-points", methods=["GET"])
def get_spawn_points_setting():
    """Public endpoint — returns spawn point visibility flag and point data."""
    config_path = Path(__file__).resolve().parents[1] / "Config" / "spawn_points.yaml"
    points = []
    if _spawn_points_visible and config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for sp in data.get("spawn_points", []):
            coords = sp.get("coordinates", {})
            points.append({
                "id":     sp.get("id"),
                "name":   sp.get("name", "?"),
                "x":      float(coords.get("x", 0)),
                "y":      float(coords.get("y", 0)),
                "active": bool(sp.get("active", True)),
            })
    return jsonify({"visible": _spawn_points_visible, "spawnPoints": points})

@app.route("/api/admin/fare-lines", methods=["POST"])
@require_admin
def set_fare_lines_setting():
    """Toggle fare route line visibility on the map dashboard."""
    global _fare_lines_visible
    data = request.get_json()
    _fare_lines_visible = bool(data.get("visible", True))
    return jsonify({"success": True, "visible": _fare_lines_visible})

@app.route("/api/admin/spawn-points-visible", methods=["POST"])
@require_admin
def set_spawn_points_visible():
    """Toggle spawn point visibility on the map dashboard."""
    global _spawn_points_visible
    data = request.get_json()
    _spawn_points_visible = bool(data.get("visible", False))
    return jsonify({"success": True, "visible": _spawn_points_visible})

@app.route("/api/admin/ranking-completed-only", methods=["POST"])
@require_admin
def set_ranking_completed_only():
    """Toggle whether ranking shows only teams with completed fares or all teams."""
    global _ranking_completed_only
    data = request.get_json()
    _ranking_completed_only = bool(data.get("enabled", True))
    return jsonify({"success": True, "enabled": _ranking_completed_only})

@app.route("/api/admin/spawn-points")
@require_admin
def api_admin_spawn_points():
    """Return all spawn points from spawn_points.yaml for admin visualization."""
    config_path = Path(__file__).resolve().parents[1] / "Config" / "spawn_points.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    points = []
    for sp in data.get("spawn_points", []):
        coords = sp.get("coordinates", {})
        points.append({
            "id":     sp.get("id"),
            "name":   sp.get("name", "?"),
            "x":      float(coords.get("x", 0)),
            "y":      float(coords.get("y", 0)),
            "active": bool(sp.get("active", True)),
        })
    return jsonify({"success": True, "spawnPoints": points})

@app.route("/api/admin/match/reset", methods=["POST"])
@require_admin
def admin_reset_match():
    """Stop the match and advance to the next match number, ready to start again.

    All recorded data from the previous run is preserved under its original
    match_id.  The match number is incremented so the new run gets a fresh
    identity and no data ever mixes between runs.
    """
    try:
        with fms.mutex:
            num      = fms.matchNum
            duration = fms.matchDuration
            seed     = fms.matchSeed
        fms.cancel_match()
        new_num = num + 1
        fms.config_match(new_num, duration, seed)
        return jsonify({"success": True, "message": f"Match reset — now configured as match {new_num} ({duration}s, seed={seed})"})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 400

@app.route("/whereami/<int:team>")
def whereami_get(team: int):
    """
    Gets the last known position for the authenticated team.
    Returns x/y coordinates and the last update timestamp.
    Requires authentication - teams can only query their own position.
    Query params:
      - auth: team code or team number depending on mode
    """
    # Authenticate the request
    auth_code = request.args.get("auth", default="")
    authenticated_team = authenticate(auth_code)
    
    # Check if authentication succeeded
    if authenticated_team == -1:
        return jsonify({
            "position": None,
            "last_update": 0,
            "message": "Authentication failed"
        }), 401
    
    # Check if authenticated team matches requested team
    if authenticated_team != team:
        return jsonify({
            "position": None,
            "last_update": 0,
            "message": f"Access denied: Team {authenticated_team} cannot view Team {team}'s position"
        }), 403
    
    point = None
    last_update: int = 0
    message = ""
    if team in fms.teams.keys():
        team_obj = fms.teams[team]
        point = {
            "x": team_obj.pos.x,
            "y": team_obj.pos.y,
            "heading": team_obj.heading,
        }
        last_update = team_obj.lastPosUpdate
    else:
        message = f"Team {team} not in this match"

    return jsonify({
        "position": point,
        "last_update": last_update,
        "message": message
    })

# Socket.IO endpoints

@sock.on("connect")
def sock_connect(auth):
    """Logs when a Socket.IO client connects."""
    print("Connected")
    
    # Send initial state to map monitor clients
    duck_colors = ["Blue.png", "Red.png", "Green.png", "Yellow.png", "Purple.png", "Brown.png", "Grey.png", "Violet.png", "Cyan.png"]
    
    # Gather data under mutex, then emit outside
    with fms.mutex:
        teams_data = []
        positions = {}
        for idx, team in enumerate(sorted(fms.teams.values(), key=lambda t: t.number)):
            teams_data.append({
                "id": team.number,
                "name": getattr(team, 'name', f"Team {team.number}"),
                "duck": duck_colors[idx % len(duck_colors)]
            })
            positions[team.number] = {
                "x": team.pos.x,
                "y": team.pos.y
            }
    
    # Emit outside the mutex to avoid blocking
    emit('initial_state', {
        'teams': teams_data,
        'positions': positions
    })

@sock.on("disconnect")
def sock_disconnect():
    """Logs when a Socket.IO client disconnects."""
    print("Disconnected")

# JSON schema for batched position updates: [{team:int, x:float, y:float}, ...]
whereami_update_schema = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "team": {"type": "number"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "heading": {"type": "number"},
        },
        "required": ["team", "x", "y"],
    },
}

@sock.on("whereami_update")
def whereami_update(json):
    """
    Receives batched position updates over Socket.IO.
    Payload: list of {team, x, y, heading?} objects. Validated by JSON Schema.
    Only accepts updates from localhost.
    """
    if request.remote_addr not in ("127.0.0.1", "::1"):
        print(f"Rejected whereami update from {request.remote_addr} (not localhost)")
        return
    if not _rate_limiter.is_allowed(request.remote_addr):
        print(f"Rate-limited whereami update from {request.remote_addr}")
        return
    # print(f"Recv whereami update from {request.remote_addr}")

    try:
        validate(json, schema=whereami_update_schema)
        for entry in json:
            team = entry['team']
            x = entry['x']
            y = entry['y']
            heading = entry.get('heading', 0.0)
            with fms.mutex:
                if team not in fms.teams:
                    continue
                fms.teams[team].update_position(Point(x, y), heading)
                if recorder is not None and fms.matchRunning:
                    has_fare = fms.teams[team].currentFare is not None
                    recorder.record_position(fms.matchNum, team, x, y, heading, has_fare)
            # Broadcast position update to map monitor clients
            sock.emit('position_update', {
                'team_id': team,
                'x': x,
                'y': y,
                'heading': heading,
            })
    except ValidationError as e:
        print(f"Validation failed: {e}")


def _team_alphas() -> dict:
    """Each team's declared alpha from teams.yaml, held to the allowed range."""
    path = Path(__file__).resolve().parents[1] / "Config" / "teams.yaml"
    with path.open(encoding="utf-8") as fh:
        teams = (yaml.safe_load(fh) or {}).get("teams", {})
    return {int(k): min(ALPHA_MAX, max(ALPHA_MIN, float(v.get("alpha", ALPHA_DEFAULT))))
            for k, v in teams.items()}


@app.route("/ranking")
def serve_ranking():
    """
    Serve the competition ranking page.
    Ranks all teams that have completed at least two fares, aggregated across all matches.
    Three columns: Overall (CS), Money, Reputation.
    CS uses rank-based scoring: CS = alpha * money_rank + (1 - alpha) * rep_rank (0–1, normalised).
    """
    if recorder is None:
        return "Database not available", 503

    db_path = recorder._db_path
    import sqlite3 as _sqlite3

    try:
        con = _sqlite3.connect(db_path)
        con.row_factory = _sqlite3.Row
        cur = con.cursor()

        # Aggregate across all matches: sum money earned, karma from their most recent match.
        if _ranking_completed_only:
            cur.execute("""
                SELECT
                    t.team_id,
                    t.name,
                    SUM(s.fares_completed)  AS fares_completed,
                    (
                        SELECT money_end
                        FROM match_team_summary
                        WHERE team_id = t.team_id
                          AND money_end IS NOT NULL
                        ORDER BY match_id DESC
                        LIMIT 1
                    )                       AS total_money,
                    (
                        SELECT karma_end
                        FROM match_team_summary
                        WHERE team_id = t.team_id
                        ORDER BY match_id DESC
                        LIMIT 1
                    )                       AS final_rep
                FROM match_team_summary s
                JOIN teams t USING(team_id)
                WHERE s.fares_completed > 0
                GROUP BY t.team_id, t.name
                HAVING SUM(s.fares_completed) >= ?
                ORDER BY total_money DESC
            """, (MIN_FARES_TO_RANK,))
        else:
            cur.execute("""
                SELECT
                    t.team_id,
                    t.name,
                    COALESCE(SUM(s.fares_completed), 0) AS fares_completed,
                    (
                        SELECT money_end
                        FROM match_team_summary
                        WHERE team_id = t.team_id
                          AND money_end IS NOT NULL
                        ORDER BY match_id DESC
                        LIMIT 1
                    )                       AS total_money,
                    (
                        SELECT karma_end
                        FROM match_team_summary
                        WHERE team_id = t.team_id
                        ORDER BY match_id DESC
                        LIMIT 1
                    )                       AS final_rep
                FROM teams t
                LEFT JOIN match_team_summary s USING(team_id)
                GROUP BY t.team_id, t.name
                ORDER BY total_money DESC
            """)
        rows = [dict(r) for r in cur.fetchall()]
        con.close()
    except Exception as e:
        print(f"Ranking DB error: {e}")
        return "Database error", 500

    if not rows:
        return render_template('ranking.html', by_cs=[], by_money=[], by_rep=[])

    # Default NULL money/rep (teams with no match data) to 0 before any sorting/ranking.
    for r in rows:
        r['total_money'] = r['total_money'] or 0
        r['final_rep']   = r['final_rep']   or 0

    n = len(rows)
    alphas = _team_alphas()

    # Assign rank-normalised scores (0 = last, 1 = first) for money and rep separately.
    # Sorted ascending so rank index 0 = worst → normalised 0, index n-1 = best → normalised 1.
    # A negative balance counts as $0 in the score
    by_money_sorted = sorted(rows, key=lambda r: max(0, r['total_money']))
    by_rep_sorted   = sorted(rows, key=lambda r: r['final_rep'])

    def ranks(ordered, value):
        """0 (last) to 1 (first); ties share the average position."""
        values = [value(r) for r in ordered]
        return {r['team_id']: (values.index(value(r)) + (values.count(value(r)) - 1) / 2) / (n - 1) if n > 1 else 0.5
                for r in ordered}

    money_rank = ranks(by_money_sorted, lambda r: max(0, r['total_money']))
    rep_rank   = ranks(by_rep_sorted, lambda r: r['final_rep'])

    for r in rows:
        tid = r['team_id']
        alpha = alphas.get(tid, ALPHA_DEFAULT)
        r['cs']        = alpha * money_rank[tid] + (1 - alpha) * rep_rank[tid]
        r['cs_pct']    = round(r['cs'] * 100)
        r['money_disp'] = round(r['total_money'])
        r['rep_disp']   = round(r['final_rep'])

    by_cs    = sorted(rows, key=lambda r: r['cs'],          reverse=True)
    by_money = sorted(rows, key=lambda r: r['total_money'], reverse=True)
    by_rep   = sorted(rows, key=lambda r: r['final_rep'],   reverse=True)

    return render_template('ranking.html', by_cs=by_cs, by_money=by_money, by_rep=by_rep)


if __name__ == "__main__":
    # Start background periodic task that advances match/fare state
    Thread(target=fms.periodic, daemon=True).start()
    # Start the DB recorder (creates/verifies schema on first run).
    if recorder is not None:
        recorder.start()
    # Start HTTP + Socket.IO server; bind to all interfaces
    sock.run(app, host='0.0.0.0', allow_unsafe_werkzeug=True)
