"""Download the matching ANTLR tool and generate the parser."""

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
jar = Path.home() / ".antlerinator" / "antlr-4.13.1-complete.jar"
subprocess.run([sys.executable, "-m", "antlerinator", "--lazy"], check=True)
subprocess.run(
    ["java", "-jar", str(jar), "-Dlanguage=Python3", "-o", "generated", "Program.g4"],
    cwd=root / "project",
    check=True,
)
