# Arquitectura del Sistema — TP2 Navegación Autónoma y Vuelo en Formación para UAV

## 1. Diagrama general de nodos, tópicos y servicios (ROS 2)

```mermaid
flowchart LR
    subgraph EXT["Framework de Prueba / Entorno (Simulador o Crazyflie Real)"]
        SIM["sim_node / Framework Laboratorio<br/>(Crazyswarm2 / cflib)"]
    end

    subgraph NAV["Stack de Navegacion Autonoma (tp2_uav_nav)"]
        PLAN["planner_node<br/>(Generador de trayectorias<br/>+ FSM de mision)"]
        SAFE["safety_node<br/>(Monitor de seguridad<br/>y E-Stop independiente)"]
        FOLL["follower_node<br/>(Seguidor sincronizado<br/>en formacion)"]
        VIZ["viz_node<br/>(Marcadores 3D RViz2)"]
    end

    RVIZ["rviz2<br/>(tp2_view.rviz)"]

    %% Entradas desde entorno/framework
    SIM -- "/{name}/pose<br/>PoseStamped (remapeable)" --> PLAN
    SIM -- "/{name}/pose<br/>PoseStamped (remapeable)" --> SAFE
    SIM -- "/{name}/pose<br/>PoseStamped (remapeable)" --> FOLL
    SIM -- "/{name}/pose<br/>PoseStamped" --> VIZ

    SIM -- "/wall/transform (T_v in SE(3))<br/>PoseStamped (remapeable)" --> PLAN
    SIM -- "/wall/transform (T_v)<br/>PoseStamped" --> SAFE
    SIM -- "/wall/transform (T_v)<br/>PoseStamped" --> FOLL
    SIM -- "/wall/transform (T_v)<br/>PoseStamped" --> VIZ

    %% Comunicacion interna entre modulos
    PLAN -- "/tp2/plan_json<br/>String (transient_local)" --> FOLL
    PLAN -- "/tp2/planned_path/{name}<br/>nav_msgs/Path" --> RVIZ

    SAFE -- "/tp2/emergency_stop<br/>Bool (transient_local)" --> FOLL
    SAFE -- "/tp2/emergency_stop &<br/>/tp2/emergency_reason" --> VIZ

    FOLL -- "/tp2/mission_status<br/>String (JSON)" --> SAFE
    FOLL -- "/tp2/mission_status<br/>String (JSON)" --> VIZ
    FOLL -- "/tp2/references<br/>PoseArray" --> RVIZ

    %% Comandos hacia aeronaves (via CrazyflieBackend)
    FOLL -- "cmd_velocity / cmd_position /<br/>takeoff / land (CrazyflieBackend)" --> SIM
    SAFE -. "emergency_land_all<br/>(defensa en profundidad)" .-> SIM

    %% Visualizacion
    VIZ -- "/tp2/markers<br/>MarkerArray" --> RVIZ
```

---

## 2. Detalle de nodos

| Nodo | Módulo (Consigna §5.1) | Responsabilidad |
|---|---|---|
| `planner_node` | Generador de trayectorias | Recibe $T_v \in SE(3)$ y poses iniciales; determina sectores (mismo vs distinto lado de la pared), genera trayectorias unificadas Path–Velocity $C^2$ (`trajectories.py`) respetando $v_{\max}$, $a_{\max}$ (incluyendo aceleración centrípeta) y `target_duration` opcional, diseña la secuencia de etapas (despegue, armado de formación, cruce continuo en fila india `single_file` por ventana —o resguardo 1 a 1 anti-*downwash* en paredes de techo/inclinadas—, permanencia 2 s, retorno y aterrizaje) en modo estándar o progresivo (`progressive_join`), y publica el plan y los `nav_msgs/Path`. |
| `follower_node` | Seguidor de trayectorias | Ejecuta el plan a 50 Hz con reloj virtual sincronizado (regulación de avance $\dot{s}$), control PD + feedforward y acoplamiento de consenso entre pares durante formación para sostener $d_{ij} \in [0.25, 0.30]\text{ m}$. Comanda los UAV mediante `CrazyflieBackend`. |
| `safety_node` | Mecanismos de seguridad | Supervisa de forma independiente a 50 Hz: colisión con `PARED`, límites de `ENTORNO`, watchdog de pose ($> 0.20\text{ s}$), distancia inter-CF ($< 0.15\text{ m}$), *downwash* y altura mínima en crucero. Ante riesgo, imprime el motivo en pantalla, activa `/tp2/emergency_stop` y ordena aterrizaje inmediato de todas las aeronaves. |
| `sim_node` | Entorno de simulación | Simula 1–3 Crazyflies en 3D con inercia de primer orden y ruido de medición; publica poses y $T_v$ en `PoseStamped` y admite inyección de fallas en `/sim/inject_fault`. |
| `viz_node` | Visualización | Publica en `/tp2/markers` el volumen `ENTORNO`, la malla 3D de la `PARED` con abertura cilíndrica `VENTANA`, drones, estelas, enlaces inter-CF coloreados y HUD de estado. |

---

## 3. Tópicos y servicios

### Tópicos

| Tópico | Tipo | Publicador(es) | Suscriptor(es) | Notas |
|---|---|---|---|---|
| `/{name}/pose` | `geometry_msgs/msg/PoseStamped` | `sim_node` / Framework lab | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Remapeable vía `topics.pose_topic_template` o remapping ROS 2. |
| `/wall/transform` | `geometry_msgs/msg/PoseStamped` | `sim_node` / Framework lab | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Transformación $T_v = (R_v, t_v) \in SE(3)$. Eje normal configurable (`x`/`y`/`z`). |
| `/{name}/cmd_velocity` | `geometry_msgs/msg/TwistStamped` | `follower_node` (`SimTopicBackend`) | `sim_node` | En Crazyswarm2 se mapea a `/{name}/cmd_velocity_world`. |
| `/{name}/cmd_position` | `geometry_msgs/msg/PoseStamped` | `follower_node` (`SimTopicBackend`) | `sim_node` | En Crazyswarm2 se mapea a `/{name}/cmd_position`. |
| `/{name}/cmd_takeoff` | `std_msgs/msg/Float64` | `follower_node` (`SimTopicBackend`) | `sim_node` | En Crazyswarm2 se mapea al servicio `/{name}/takeoff`. |
| `/{name}/cmd_land` | `std_msgs/msg/Float64` | `follower_node`, `safety_node` | `sim_node` | En Crazyswarm2 se mapea al servicio `/{name}/land`. |
| `/tp2/plan_json` | `std_msgs/msg/String` | `planner_node` | `follower_node` | QoS `TRANSIENT_LOCAL`. |
| `/tp2/planned_path/{name}` | `nav_msgs/msg/Path` | `planner_node` | `rviz2` | Trayectoria 3D muestreada por dron. |
| `/tp2/mission_status` | `std_msgs/msg/String` | `follower_node` | `safety_node`, `viz_node` | JSON con etapa, progreso, `in_formation`, `dwell_elapsed`, distancias. |
| `/tp2/references` | `geometry_msgs/msg/PoseArray` | `follower_node` | `rviz2` | Consignas instantáneas por aeronave. |
| `/tp2/emergency_stop` | `std_msgs/msg/Bool` | `safety_node` | `follower_node`, `viz_node` | QoS `TRANSIENT_LOCAL`. |
| `/tp2/emergency_reason` | `std_msgs/msg/String` | `safety_node` | `viz_node` / consola | Motivo exacto de la parada de emergencia. |
| `/tp2/markers` | `visualization_msgs/msg/MarkerArray` | `viz_node` | `rviz2` | Escena 3D completa. |
| `/sim/inject_fault` | `std_msgs/msg/String` | Usuario / CLI | `sim_node` | Solo simulación: `wall_hit:<cf>`, `out_of_bounds:<cf>`, `pose_drop:<cf>`, `inter_cf`, `clear`. |

### Servicios

| Servicio | Tipo | Servidor | Función |
|---|---|---|---|
| `/tp2/replan` | `std_srvs/srv/Trigger` | `planner_node` | Regenera el plan con la última $T_v$ y poses recibidas. |
| `/tp2/start_mission` | `std_srvs/srv/Trigger` | `follower_node` | Inicia la misión cuando `mission.auto_start=false` (modo laboratorio). |
| `/tp2/abort_mission` | `std_srvs/srv/Trigger` | `follower_node` | Detiene la misión y ordena aterrizaje inmediato. |
| `/tp2/emergency_stop` | `std_srvs/srv/Trigger` | `safety_node` | Dispara E-Stop manual global con reporte en pantalla. |
| `/tp2/reset_safety` | `std_srvs/srv/Trigger` | `safety_node` | Limpia el enclavamiento de E-Stop (solo con aeronaves en tierra). |

---

## 4. Máquina de estados de misión y formación

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> TAKEOFF: Plan + poses listas
    TAKEOFF --> FORM_UP: Z >= 0.50 m (N >= 2)
    TAKEOFF --> CRUISE_OUT_1: Z >= 0.50 m (N = 1)
    FORM_UP --> CRUISE_OUT_1: Formacion activa [0.25, 0.30] m
    CRUISE_OUT_1 --> UNFORM_OUT: Sectores distintos (N >= 2)
    CRUISE_OUT_1 --> WINDOW_CROSS_OUT: Sectores distintos (N = 1)
    CRUISE_OUT_1 --> DWELL_TARGET: Mismo sector
    UNFORM_OUT --> WINDOW_CROSS_OUT: Enfilado single_file (o cola XY en techo)
    WINDOW_CROSS_OUT --> REFORM_OUT: Cruce por ventana completado
    REFORM_OUT --> CRUISE_OUT_2: Formacion rearmada
    CRUISE_OUT_2 --> DWELL_TARGET: Llegada a OBJETIVO
    DWELL_TARGET --> CRUISE_RET_1: 2.0 s estable
    CRUISE_RET_1 --> UNFORM_RET: Sectores distintos (N >= 2)
    CRUISE_RET_1 --> WINDOW_CROSS_RET: Sectores distintos (N = 1)
    CRUISE_RET_1 --> BREAK_FOR_LAND: Mismo sector
    UNFORM_RET --> WINDOW_CROSS_RET: Enfilado single_file (o cola XY en techo)
    WINDOW_CROSS_RET --> REFORM_RET: Cruce por ventana completado
    REFORM_RET --> CRUISE_RET_2: Formacion rearmada
    CRUISE_RET_2 --> BREAK_FOR_LAND: Sector ORIGEN
    BREAK_FOR_LAND --> LAND: 0.50 m sobre ORIGEN (sin formacion)
    LAND --> DONE: Z <= umbral aterrizaje
    DONE --> [*]

    TAKEOFF --> EMERGENCY_LAND: E-Stop
    FORM_UP --> EMERGENCY_LAND: E-Stop
    CRUISE_OUT_1 --> EMERGENCY_LAND: E-Stop
    WINDOW_CROSS_OUT --> EMERGENCY_LAND: E-Stop
    DWELL_TARGET --> EMERGENCY_LAND: E-Stop
    CRUISE_RET_1 --> EMERGENCY_LAND: E-Stop
    WINDOW_CROSS_RET --> EMERGENCY_LAND: E-Stop
    LAND --> EMERGENCY_LAND: E-Stop
```
