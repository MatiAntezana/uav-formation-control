#!/usr/bin/env python3
"""Script de validación integral de simulación TP2 (Niveles 1, 2, 3 + E-Stop).

Ejecuta la simulación en lazo cerrado para:
  - Nivel 1 (1 CF)
  - Nivel 2 (2 CFs en formación)
  - Nivel 3 (3 CFs en formación)
  - Nivel 3 con pared rotada 30° en SE(3)
  - Los 4 disparadores obligatorios de parada de emergencia

Guarda las métricas cuantitativas en `evidence/validation_summary.json` y
genera gráficos de trayectorias 3D, alturas Z(t) y distancias inter-CF d_ij(t)
en `evidence/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Asegura import directo sin necesidad de overlay si se corre desde el repo
REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / 'ros_ws' / 'src' / 'Grupo4' / 'tp2_uav_nav'
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from tp2_uav_nav.config_model import load_config
from tp2_uav_nav.follower import FormationFollower
from tp2_uav_nav.geometry import WallWindowGeometry, pairwise_distances, yaw_to_quat_xyzw
from tp2_uav_nav.planner import MissionPlanner, MissionStage
from tp2_uav_nav.safety import SafetyMonitor
from tp2_uav_nav.sim_node import MultiCrazyflieSim


def simulate_scenario(
    name: str,
    level: int,
    wall_yaw_deg: float = 0.0,
    origin_centroid=(-1.2, 0.0, 0.0),
    target_centroid=(1.2, 0.0, 1.0),
    fault_at_sec: float | None = None,
    fault_spec: str = '',
) -> Dict[str, object]:
    cfg = load_config(PKG_ROOT / 'config' / 'params_sim.yaml')
    cfg.mission.level = level
    cfg.mission.origin_centroid = tuple(origin_centroid)
    cfg.mission.target_centroid = tuple(target_centroid)
    q = yaw_to_quat_xyzw(np.deg2rad(wall_yaw_deg))
    wall = WallWindowGeometry.from_pose((0.0, 0.0, 1.0), q, cfg.wall_window)

    sim = MultiCrazyflieSim(cfg, wall)
    plan = MissionPlanner(cfg).plan(wall)
    follower = FormationFollower(cfg, plan)
    safety = SafetyMonitor(cfg)
    safety.arm(0.0, plan.drone_names)

    dt = 1.0 / cfg.control.rate_hz
    t = 0.0
    fault_done = False

    times: List[float] = []
    trajs: Dict[str, List[np.ndarray]] = {nm: [] for nm in plan.drone_names}
    pair_hist: Dict[str, List[float]] = {}
    in_form_hist: List[bool] = []
    formation_dists: List[float] = []
    min_cruise_z = float('inf')
    max_dwell = 0.0

    while t < 120.0:
        t += dt
        if fault_at_sec is not None and not fault_done and t >= fault_at_sec:
            sim.inject_fault(fault_spec)
            fault_done = True

        meas = sim.measured_positions(add_noise=True)
        for nm in meas:
            safety.register_pose(nm, t)

        cur_step = follower.current_step
        enforce_alt = cur_step.enforce_min_altitude if cur_step is not None else False
        ev = safety.check(t, meas, wall, enforce_min_altitude=enforce_alt, expected_drones=plan.drone_names)
        if ev.triggered:
            follower.trigger_emergency()

        out = follower.step(dt, meas)
        if out.stage == MissionStage.DWELL_TARGET:
            max_dwell = max(max_dwell, out.dwell_elapsed)

        gt = {nm: sim.states[nm].position.copy() for nm in plan.drone_names}
        times.append(t)
        in_form_hist.append(out.in_formation)
        for nm, p in gt.items():
            trajs[nm].append(p)
            if out.enforce_min_altitude:
                min_cruise_z = min(min_cruise_z, float(p[2]))

        for a, b, d in pairwise_distances(gt):
            key = f'{a}-{b}'
            pair_hist.setdefault(key, []).append(d)
            if out.in_formation:
                formation_dists.append(d)

        for nm, cmd in out.commands.items():
            if cmd.action == 'emergency_land':
                sim.set_land_cmd(nm, cfg.environment.z_min)
            elif cfg.control.control_mode in ('position', 'go_to'):
                sim.set_position_cmd(nm, cmd.position)
            else:
                sim.set_velocity_cmd(nm, cmd.velocity)

        sim.step(dt)
        if out.completed:
            break
        if ev.triggered and all(sim.states[nm].position[2] <= 0.03 for nm in plan.drone_names):
            break

    return {
        'scenario': name,
        'level': level,
        'completed': follower.completed,
        'duration_sec': round(t, 2),
        'dwell_sec': round(max_dwell, 2),
        'min_cruise_z_m': round(min_cruise_z, 4) if min_cruise_z < 1e9 else None,
        'formation_dist_min_m': round(min(formation_dists), 4) if formation_dists else None,
        'formation_dist_max_m': round(max(formation_dists), 4) if formation_dists else None,
        'emergency_triggered': safety.event.triggered,
        'emergency_code': safety.event.code.value,
        'emergency_reason': safety.event.reason,
        'times': times,
        'trajs': {k: np.array(v) for k, v in trajs.items()},
        'pair_hist': pair_hist,
        'in_form_hist': in_form_hist,
        'wall': wall,
    }


def plot_mission(res: Dict[str, object], out_path: Path) -> None:
    fig = plt.figure(figsize=(14, 5.2), dpi=140)
    colors = ['#1f77b4', '#ff7f0e', '#9467bd']

    # 1. Vista 3D de trayectorias + pared + ventana
    ax3d = fig.add_subplot(1, 3, 1, projection='3d')
    w: WallWindowGeometry = res['wall']
    theta = np.linspace(0, 2 * np.pi, 60)
    ring = np.array([
        w.center + w.window_radius * (np.cos(a) * w.tangent_u + np.sin(a) * w.tangent_w)
        for a in theta
    ])
    ax3d.plot(ring[:, 0], ring[:, 1], ring[:, 2], color='green', linewidth=2.5, label='VENTANA')

    for idx, (nm, pts) in enumerate(res['trajs'].items()):
        c = colors[idx % len(colors)]
        ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=c, linewidth=1.8, label=nm)
        ax3d.scatter(pts[0, 0], pts[0, 1], pts[0, 2], color=c, marker='o', s=35)

    ax3d.set_xlim(-2.0, 2.0)
    ax3d.set_ylim(-2.0, 2.0)
    ax3d.set_zlim(0.0, 2.0)
    ax3d.set_xlabel('X [m]')
    ax3d.set_ylabel('Y [m]')
    ax3d.set_zlabel('Z [m]')
    ax3d.set_title(f'{res["scenario"]} — Trayectoria 3D')
    ax3d.legend(loc='upper left', fontsize=8)

    # 2. Altura Z(t)
    ax_z = fig.add_subplot(1, 3, 2)
    times = res['times']
    for idx, (nm, pts) in enumerate(res['trajs'].items()):
        ax_z.plot(times, pts[:, 2], color=colors[idx % len(colors)], label=nm)
    ax_z.axhline(0.50, color='red', linestyle='--', linewidth=1.1, label='Z_min = 0.50 m')
    ax_z.set_xlabel('Tiempo [s]')
    ax_z.set_ylabel('Altura Z [m]')
    ax_z.set_title('Perfil de altura Z(t)')
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(fontsize=8)

    # 3. Distancias inter-CF d_ij(t)
    ax_d = fig.add_subplot(1, 3, 3)
    pair_hist: Dict[str, List[float]] = res['pair_hist']
    if pair_hist:
        for k, vals in pair_hist.items():
            ax_d.plot(times, vals, linewidth=1.5, label=k)
        # Sombrear regiones donde la formación está activa
        in_form = np.array(res['in_form_hist'], dtype=bool)
        ax_d.fill_between(times, 0.25, 0.30, where=in_form, color='green', alpha=0.18, label='Banda formacion [0.25, 0.30] m')
        ax_d.axhline(0.25, color='green', linestyle='--', linewidth=1.0)
        ax_d.axhline(0.30, color='green', linestyle='--', linewidth=1.0)
        ax_d.axhline(0.15, color='red', linestyle=':', linewidth=1.2, label='E-stop = 0.15 m')
        ax_d.set_ylabel('Distancia entre CF [m]')
        ax_d.set_title('Distancias inter-CF y banda de formacion')
        ax_d.legend(fontsize=7, loc='upper right')
    else:
        ax_d.text(0.5, 0.5, 'Nivel 1 (1 CF)\nSin pares inter-CF', ha='center', va='center', fontsize=11)
        ax_d.set_title('Distancias inter-CF')
    ax_d.set_xlabel('Tiempo [s]')
    ax_d.grid(True, alpha=0.3)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    ev_dir = REPO_ROOT / 'evidence'
    ev_dir.mkdir(parents=True, exist_ok=True)

    missions = [
        simulate_scenario('Nivel_1_1CF', level=1),
        simulate_scenario('Nivel_2_2CF_Formacion', level=2),
        simulate_scenario('Nivel_3_3CF_Formacion', level=3),
        simulate_scenario(
            'Nivel_3_Pared_Rotada_30deg',
            level=3,
            wall_yaw_deg=30.0,
            origin_centroid=(-1.1, -0.6, 0.0),
            target_centroid=(1.1, 0.6, 1.0),
        ),
    ]

    for m in missions:
        plot_mission(m, ev_dir / f'{m["scenario"]}.png')

    estops = [
        simulate_scenario('EStop_Wall_Collision', level=2, fault_at_sec=3.0, fault_spec='wall_hit:cf1'),
        simulate_scenario('EStop_Out_Of_Bounds', level=2, fault_at_sec=3.0, fault_spec='out_of_bounds:cf1'),
        simulate_scenario('EStop_Pose_Timeout', level=2, fault_at_sec=3.0, fault_spec='pose_drop:cf2'),
        simulate_scenario('EStop_Inter_CF', level=2, fault_at_sec=3.0, fault_spec='inter_cf'),
    ]

    summary = {
        'missions': [
            {k: v for k, v in m.items() if k not in ('times', 'trajs', 'pair_hist', 'in_form_hist', 'wall')}
            for m in missions
        ],
        'estop_tests': [
            {k: v for k, v in e.items() if k not in ('times', 'trajs', 'pair_hist', 'in_form_hist', 'wall')}
            for e in estops
        ],
    }

    out_json = ev_dir / 'validation_summary.json'
    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
