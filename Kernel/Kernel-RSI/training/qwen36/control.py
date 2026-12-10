from pathlib import Path
import json
def fingerprint():return json.loads((Path(__file__).resolve().parent.parent/'CODE_FINGERPRINT.json').read_text())
