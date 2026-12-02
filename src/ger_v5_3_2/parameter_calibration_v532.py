from __future__ import annotations
from pathlib import Path
from generation_interface import load_config, evaluate_ur5, real_loss

def run_candidate(protocol_path: str | Path):
    """Single authoritative calibration entry with consistent solver_status."""
    cfg=load_config(protocol_path)
    stats, diagnostics=evaluate_ur5(cfg)
    diagnostics['solver_status']=diagnostics.get('solver_status', diagnostics.get('status','FAIL'))
    diagnostics['status']='PASS' if diagnostics['solver_status']=='PASS' else 'FAIL'
    return stats, diagnostics
