#!/usr/bin/env python3
"""
Regenerates sample Preview (60 FPS) and Offline Cinema (24 FPS / 240 Hz)
director shot bakes and the scientific anatomical database JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

from mercelo_face import (
    CharacterRegistry,
    CinematicPerformanceRenderer,
    ProductionMode,
    RenderPipelineMode,
    ScientificAnatomicalDatabase,
    build_example_director_scene,
)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent
    db_path = out_dir / "mila_anatomical_db.json"
    ScientificAnatomicalDatabase().export_json(str(db_path))

    timeline = build_example_director_scene()
    renderer = CinematicPerformanceRenderer()

    preview = renderer.render(
        timeline=timeline,
        character=CharacterRegistry.mila(),
        production_mode=ProductionMode.ANATOMICAL_EDITING,
        pipeline_mode=RenderPipelineMode.INTERACTIVE_PREVIEW,
        output_fps=60,
    )
    preview.export_bake_json(str(out_dir / "director_shot_mila_preview.json"))

    offline = renderer.render(
        timeline=timeline,
        character=CharacterRegistry.marcus(),
        production_mode=ProductionMode.DIRECTOR_CONTROLLED,
        pipeline_mode=RenderPipelineMode.OFFLINE_CINEMA,
        output_fps=24,
    )
    offline.export_bake_json(str(out_dir / "director_shot_marcus_offline.json"))

    print("Exported database:", db_path)
    print("Preview summary:", json.dumps(preview.summary(), indent=2))
    print("Offline Cinema summary:", json.dumps(offline.summary(), indent=2))


if __name__ == "__main__":
    main()
