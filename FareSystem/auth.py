"""Authentication helpers for VPFS.

Every operating mode resolves a team from its secret team code, the same code
the team uses to submit 3D prints. Codes are read from Config/teams.yaml,
which is not tracked by git; see Config/teams.example.yaml.
Returns -1 on failure.
"""

from pathlib import Path
import yaml


def _load_auth_codes() -> dict[str, int]:
    config_path = Path(__file__).resolve().parents[1] / "Config" / "teams.yaml"
    if not config_path.exists():
        print(f"No {config_path}: copy Config/teams.example.yaml to teams.yaml and add your team code. "
              "All codes will be rejected until then.")
        return {}
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    # str() because YAML reads an all-digit code as a number
    return {str(info["auth"]).strip(): team_id for team_id, info in data["teams"].items()}

_authCodes: dict[str, int] = _load_auth_codes()

def authenticate(code: str) -> int:
    """
    Get the team corresponding to a given authentication code
    :param code: Provided team code
    :returns: Corresponding team number, or -1 if not found
    """
    return _authCodes.get(code.strip(), -1)
