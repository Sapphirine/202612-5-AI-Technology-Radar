"""Install Radar publication, monitoring and offline lab checks; preserve collectors."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

BEGIN = "# BEGIN EECS6893_RADAR_RUNTIME"
END = "# END EECS6893_RADAR_RUNTIME"


def replace_block(current, entries):
    lines, inside = [], False
    for line in current.splitlines():
        if line == BEGIN:
            if inside:
                raise ValueError("Nested Radar cron block")
            inside = True
        elif line == END:
            if not inside:
                raise ValueError("Unmatched Radar cron end")
            inside = False
        elif not inside:
            lines.append(line)
    if inside:
        raise ValueError("Unclosed Radar cron block")
    return "\n".join(lines).rstrip() + "\n" + BEGIN + "\n" + "\n".join(entries) + "\n" + END + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path.home() / "6893")
    p.add_argument("--install", action="store_true")
    args = p.parse_args()
    project = args.project.resolve()
    for name in ["run-radar.sh", "monitor-radar.sh", "run-research-lab.sh"]:
        path = project / "radar" / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if args.install:path.chmod(0o755)
    entries = [f"22,52 * * * * {project}/radar/run-radar.sh >> {project}/logs/radar-pipeline.log 2>&1",
               f"*/5 * * * * {project}/radar/monitor-radar.sh >> {project}/logs/radar-monitor.log 2>&1",
               f"37 * * * * {project}/radar/run-research-lab.sh >> {project}/logs/radar-research-lab.log 2>&1"]
    prior = subprocess.run(["crontab", "-l"], text=True, capture_output=True)
    if prior.returncode not in {0, 1}:
        raise RuntimeError("Cannot read crontab")
    updated = replace_block(prior.stdout, entries)
    if not args.install:
        print(updated)
        return
    logs = project / "logs"
    logs.mkdir(exist_ok=True)
    backup = logs / ("radar-crontab-before-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".txt")
    backup.write_text(prior.stdout)
    backup.chmod(0o600)
    subprocess.run(["crontab", "-"], input=updated, text=True, check=True)
    rotation = f"{logs}/radar-*.log {{\n    daily\n    rotate 7\n    maxsize 10M\n    compress\n    missingok\n    notifempty\n    copytruncate\n    su ubuntu ubuntu\n}}\n"
    subprocess.run(["sudo", "-n", "tee", "/etc/logrotate.d/6893-radar"], input=rotation, text=True, capture_output=True, check=True)
    subprocess.run(["sudo", "-n", "chmod", "644", "/etc/logrotate.d/6893-radar"], check=True)
    print("Installed Radar publication twice hourly, five-minute monitoring and hourly offline research checks; existing collectors preserved.")


if __name__ == "__main__":
    main()
