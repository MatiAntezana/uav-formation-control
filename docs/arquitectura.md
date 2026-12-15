# Arquitectura del Sistema — TP2

## 1. Diagrama de nodos, tópicos y servicios

```mermaid
flowchart LR
    subgraph EXT["Entorno / Framework de prueba"]
        SIM["sim_node / mocap_bridge_node<br/>+ Crazyswarm2"]
    end

    subgraph NAV["Stack tp2_uav_nav"]
        PLAN["planner_node"]
        SAFE["safety_node"]
        FOLL["follower_node"]
        VIZ["viz_node"]
    end

    RVIZ["rviz2"]

    SIM -- "PoseStamped drones y T_v" --> PLAN
    SIM -- "PoseStamped drones y T_v" --> SAFE
    SIM -- "PoseStamped drones y T_v" --> FOLL
    SIM -- "PoseStamped drones y T_v" --> VIZ

    PLAN -- "/tp2/plan_json" --> FOLL
    PLAN -- "/tp2/planned_path/{name}" --> RVIZ
    RVIZ -- "/goal_pose, /clicked_point" --> PLAN

    SAFE -- "/tp2/emergency_stop" --> FOLL
    SAFE -- "/tp2/emergency_stop, /tp2/emergency_reason" --> VIZ

    FOLL -- "/tp2/mission_status" --> SAFE
    FOLL -- "/tp2/mission_status" --> PLAN
    FOLL -- "/tp2/mission_status" --> VIZ
    FOLL -- "/tp2/references" --> RVIZ

    FOLL -- "cmd_position / cmd_velocity / cmd_full_state / takeoff / land" --> SIM
    SAFE -. "emergency_land_all" .-> SIM

    VIZ -- "/tp2/markers" --> RVIZ
```

## 2. Máquina de estados de la misión

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> TAKEOFF: Plan y poses listos
    TAKEOFF --> FORM_UP: Z >= 0.50 m (N >= 2)
    TAKEOFF --> CRUISE_OUT_1: Z >= 0.50 m (N = 1)
    FORM_UP --> CRUISE_OUT_1: Formación activa [0.25, 0.30] m
    CRUISE_OUT_1 --> UNFORM_OUT: Sectores distintos (N >= 2)
    CRUISE_OUT_1 --> WINDOW_CROSS_OUT: Sectores distintos (N = 1)
    CRUISE_OUT_1 --> DWELL_TARGET: Mismo sector
    UNFORM_OUT --> WINDOW_CROSS_OUT: Fila india o cola anti-downwash
    WINDOW_CROSS_OUT --> REFORM_OUT: Cruce completado
    REFORM_OUT --> CRUISE_OUT_2: Formación rearmada
    CRUISE_OUT_2 --> DWELL_TARGET: Llegada a objetivo
    DWELL_TARGET --> CRUISE_RET_1: 2.0 s estable
    CRUISE_RET_1 --> UNFORM_RET: Sectores distintos (N >= 2)
    CRUISE_RET_1 --> WINDOW_CROSS_RET: Sectores distintos (N = 1)
    CRUISE_RET_1 --> BREAK_FOR_LAND: Mismo sector
    UNFORM_RET --> WINDOW_CROSS_RET: Fila india o cola anti-downwash
    WINDOW_CROSS_RET --> REFORM_RET: Cruce completado
    REFORM_RET --> CRUISE_RET_2: Formación rearmada
    CRUISE_RET_2 --> BREAK_FOR_LAND: Sector origen
    BREAK_FOR_LAND --> LAND: Sobre origen a Z >= 0.50 m
    LAND --> DONE: Aterrizaje completado
    DONE --> [*]
```

## 3. Criterios de diseño clave

- **Geometría en $SE(3)$**: la pared y la ventana se evalúan mediante la normal configurada (`x`, `y` o `z`) de $R_v$ y el centro $t_v$, soportando paredes verticales, rotadas, inclinadas y horizontales (techo).
- **Trayectorias Path–Velocity $C^2$**: `trajectories.py` separa la geometría (polilíneas suavizadas con arcos circulares por longitud de arco) del perfil temporal cúbico, garantizando $\|v\| \le v_{\max}$ y $\|a\| \le a_{\max}$ incluyendo la aceleración centrípeta.
- **Seguridad independiente**: `safety_node` corre en un proceso separado del seguidor y mantiene el estado de emergencia enclavado hasta llamar a `/tp2/reset_safety`.
- **Abstracción de hardware**: `cf_interface.py` permite cambiar entre simulación (`SimTopicBackend`) y hardware real (`Crazyswarm2Backend` con `crazyflie_interfaces`) únicamente desde la configuración YAML.
