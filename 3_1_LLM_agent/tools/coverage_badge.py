"""Создаю SVG из фактического coverage.xml; скрипт вызывается и в CI."""
from pathlib import Path
import xml.etree.ElementTree as ET

rate = float(ET.parse("coverage.xml").getroot().attrib["line-rate"]) * 100
label = f"{rate:.0f}%"
Path("coverage.svg").write_text(
    '<svg xmlns="http://www.w3.org/2000/svg" width="140" height="24" role="img" '
    f'aria-label="coverage {label}"><rect width="90" height="24" fill="#555"/>'
    '<rect x="90" width="50" height="24" fill="#238636"/>'
    '<g fill="white" font-family="Verdana" font-size="12" text-anchor="middle">'
    f'<text x="45" y="16">coverage</text><text x="115" y="16">{label}</text></g></svg>',
    encoding="utf-8",
)
