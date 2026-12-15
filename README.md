# TP2 - Sistema de Navegación Autónoma y Vuelo en Formación para UAV (Crazyflie)

Autores: Matias Luciano Antezana, Ignacio Schuemer y Segundo Santos Torrado (Grupo 4).

Implementación en ROS 2 Jazzy de un sistema de navegación autónoma, vuelo en formación y supervisión de seguridad para 1 a 3 drones Crazyflie según la [consigna](tp2-uav.pdf).

## 1. Estructura del paquete

El código fuente se organiza en el paquete ROS 2 `tp2_uav_nav` dentro de `ros_ws/src/Grupo4/tp2_uav_nav/`:

```text
ros_ws/src/Grupo4/tp2_uav_nav/
├── config/
│   ├── params_sim.yaml          # Parámetros de simulación estándar
│   ├── params_sim_ceiling.yaml  # Preset con ventana horizontal (techo)
│   ├── params_real.yaml         # Parámetros para laboratorio (Crazyswarm2 + Mocap)
│   └── tp2_view.rviz            # Vista preconfigurada de RViz2
├── launch/
│   ├── sim.launch.py            # Simulador + stack completo
│   ├── mission.launch.py        # Stack de navegación (vuelo real o sim externo)
│   └── rviz.launch.py           # RViz2 con tp2_view.rviz
├── tp2_uav_nav/
│   ├── config_model.py          # Carga YAML y overrides por parámetros ROS 2
│   ├── geometry.py              # Geometría SE(3) de pared/ventana, formación y downwash
│   ├── trajectories.py          # Caminos por longitud de arco y perfil temporal C^2
│   ├── planner.py               # Planificador de misión (estándar y progresivo)
│   ├── planner_node.py          # Nodo ROS 2 del planificador
│   ├── follower.py              # Seguidor en lazo abierto y lazo cerrado
│   ├── follower_node.py         # Nodo ROS 2 del seguidor
│   ├── safety.py                # Reglas de parada de emergencia
│   ├── safety_node.py           # Nodo ROS 2 de seguridad independiente
│   ├── cf_interface.py          # Backends de comando (simulador y crazyflie_interfaces)
│   ├── mocap_bridge_node.py     # Puente de /poses (NamedPoseArray) a PoseStamped
│   ├── sim_node.py              # Simulador 3D multi-UAV con inyección de fallas
│   └── viz_node.py              # Marcadores 3D para RViz2
└── test/                        # Suite de 46 tests (unitarios, E2E y nodos ROS 2)
```

## 2. Arquitectura del sistema (Sección 6.2)

### 2.1 Diagrama general de la arquitectura

```mermaid
flowchart LR
    subgraph EXT["Entorno / Hardware"]
        SIM["sim_node<br/>(Simulador 3D)"]
        MOCAP["mocap_bridge_node<br/>(/poses -> PoseStamped)"]
        CS2["Crazyswarm2<br/>(crazyflie_interfaces)"]
    end

    subgraph NAV["Paquete tp2_uav_nav"]
        PLAN["planner_node"]
        FOLL["follower_node"]
        SAFE["safety_node"]
        VIZ["viz_node"]
    end

    RVIZ["rviz2"]

    SIM -- "/{name}/pose, /wall/transform<br/>(PoseStamped)" --> PLAN
    SIM -- "/{name}/pose, /wall/transform" --> FOLL
    SIM -- "/{name}/pose, /wall/transform" --> SAFE
    SIM -- "/{name}/pose, /wall/transform" --> VIZ

    MOCAP -- "/tp2/mocap/{name}/pose<br/>/tp2/wall/pose (PoseStamped)" --> PLAN
    MOCAP -- "PoseStamped" --> FOLL
    MOCAP -- "PoseStamped" --> SAFE
    MOCAP -- "PoseStamped" --> VIZ

    PLAN -- "/tp2/plan_json (String)" --> FOLL
    PLAN -- "/tp2/planned_path/{name} (Path)" --> RVIZ
    RVIZ -- "/goal_pose, /clicked_point" --> PLAN

    FOLL -- "/tp2/mission_status (String)" --> SAFE
    FOLL -- "/tp2/mission_status (String)" --> PLAN
    FOLL -- "/tp2/mission_status (String)" --> VIZ
    FOLL -- "/tp2/references (PoseArray)" --> RVIZ
    FOLL -- "/tp/{name}/referencia (PointStamped)" --> CS2

    SAFE -- "/tp2/emergency_stop (Bool)" --> FOLL
    SAFE -- "/tp2/emergency_stop<br/>/tp2/emergency_reason" --> VIZ

    FOLL -- "cmd_position / cmd_velocity /<br/>takeoff / land" --> SIM
    FOLL -- "cmd_position / cmd_velocity_world /<br/>cmd_full_state / takeoff / land" --> CS2
    SAFE -. "emergency_land_all" .-> SIM
    SAFE -. "emergency_land_all" .-> CS2

    VIZ -- "/tp2/markers (MarkerArray)" --> RVIZ
```

### 2.2 Nodos

| Nodo | Módulo | Descripción |
|---|---|---|
| `planner_node` | Generador de trayectorias | Recibe $T_v \in SE(3)$ y poses iniciales, determina si origen y objetivo están en sectores distintos, genera el plan completo con trayectorias $C^2$ (`trajectories.py`) y publica `/tp2/plan_json` y los `nav_msgs/Path`. También escucha `/goal_pose` y `/clicked_point` de RViz2 mientras está en `IDLE`. |
| `follower_node` | Seguidor de trayectorias | Ejecuta el plan etapa por etapa (50 Hz en sim, 25 Hz en lab). Soporta **lazo abierto por tiempo** (`control.open_loop: true`, enviando referencias directas al controlador interno del Crazyflie) y **lazo cerrado** (PD + feedforward + consenso entre pares + sincronización de avance). Envía consignas mediante `cf_interface.py`. |
| `safety_node` | Monitor de seguridad | Supervisa de forma independiente a 50 Hz las poses y $T_v$: pérdida de pose ($> 0{,}20\text{ s}$), salida del entorno, colisión con la pared fuera de la ventana, distancia entre drones ($< 0{,}15\text{ m}$), *downwash* y altura mínima en crucero. Ante una falla, activa la emergencia, informa el motivo por pantalla y comanda aterrizaje inmediato de todos los drones. |
| `mocap_bridge_node` | Integración laboratorio | Convierte `/poses` (`motion_capture_tracking_interfaces/NamedPoseArray`) del sistema de captura de movimiento en tópicos `PoseStamped` individuales para cada dron y la ventana. |
| `sim_node` | Simulador 3D | Simula 1 a 3 Crazyflies con dinámica de primer orden y ruido de medición; publica poses y $T_v$, difunde TF para RViz2 y permite inyectar fallas en `/sim/inject_fault`. |
| `viz_node` | Visualización | Publica en `/tp2/markers` la caja del entorno, la pared con la abertura de la ventana, drones, estelas, enlaces de distancia entre pares, objetivo actual y texto de estado. |

### 2.3 Tópicos

| Tópico | Tipo | Publicador | Suscriptor(es) | Función |
|---|---|---|---|---|
| `/{name}/pose` *(sim)* o `/tp2/mocap/{name}/pose` *(real)* | `geometry_msgs/msg/PoseStamped` | `sim_node` / `mocap_bridge_node` | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Odometría de cada dron (remapeable por YAML). |
| `/wall/transform` *(sim)* o `/tp2/wall/pose` *(real)* | `geometry_msgs/msg/PoseStamped` | `sim_node` / `mocap_bridge_node` | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Transformación $T_v = (R_v, t_v) \in SE(3)$ de pared y ventana. |
| `/poses` *(solo lab)* | `motion_capture_tracking_interfaces/msg/NamedPoseArray` | Mocap laboratorio | `mocap_bridge_node` | Entrada cruda de cuerpos rígidos (drones y `ventana1`). |
| `/tp2/plan_json` | `std_msgs/msg/String` | `planner_node` | `follower_node`, `viz_node` | Plan serializado de etapas y trayectorias (`TRANSIENT_LOCAL`). |
| `/tp2/planned_path/{name}` | `nav_msgs/msg/Path` | `planner_node` | `rviz2` | Trayectoria 3D muestreada por dron. |
| `/tp2/mission_status` | `std_msgs/msg/String` | `follower_node` | `safety_node`, `planner_node`, `viz_node` | Estado JSON (etapa, progreso, `in_formation`, `dwell_elapsed`, distancias). |
| `/tp2/references` | `geometry_msgs/msg/PoseArray` | `follower_node` | `rviz2` | Referencias instantáneas de todos los drones. |
| `/tp/{name}/referencia` *(opcional lab)* | `geometry_msgs/msg/PointStamped` | `follower_node` | Juez del laboratorio | Referencia instantánea por dron cuando `lab_reference_topic_template` está configurado. |
| `/tp2/emergency_stop` | `std_msgs/msg/Bool` | `safety_node` | `follower_node`, `viz_node` | Estado persistente de parada de emergencia (`TRANSIENT_LOCAL`). |
| `/tp2/emergency_reason` | `std_msgs/msg/String` | `safety_node` | `viz_node` / consola | Código y descripción del motivo de E-stop (`TRANSIENT_LOCAL`). |
| `/{name}/cmd_position` | `PoseStamped` *(sim)* / `crazyflie_interfaces/Position` *(real)* | `follower_node` | `sim_node` / Crazyswarm2 | Consigna de posición en marco global. |
| `/{name}/cmd_velocity` o `/{name}/cmd_velocity_world` | `TwistStamped` *(sim)* / `crazyflie_interfaces/VelocityWorld` *(real)* | `follower_node` | `sim_node` / Crazyswarm2 | Consigna de velocidad en marco global. |
| `/{name}/cmd_full_state` *(real)* | `crazyflie_interfaces/msg/FullState` | `follower_node` | Crazyswarm2 | Consigna completa de posición, velocidad y aceleración. |
| `/{name}/cmd_takeoff` y `/{name}/cmd_land` *(sim)* | `std_msgs/msg/Float64` | `follower_node`, `safety_node` | `sim_node` | Comandos de despegue y aterrizaje en simulación. |
| `/goal_pose` y `/clicked_point` | `PoseStamped` / `PointStamped` | `rviz2` | `planner_node` | Permite elegir el objetivo desde RViz2 antes de despegar. |
| `/tp2/markers` | `visualization_msgs/msg/MarkerArray` | `viz_node` | `rviz2` | Visualización 3D completa de la escena. |
| `/sim/inject_fault` *(solo sim)* | `std_msgs/msg/String` | Usuario / CLI | `sim_node` | Inyección de fallas: `wall_hit:<cf>`, `out_of_bounds:<cf>`, `pose_drop:<cf>`, `inter_cf`, `clear`. |

### 2.4 Servicios

| Servicio | Tipo | Servidor | Cliente(s) | Función |
|---|---|---|---|---|
| `/tp2/replan` | `std_srvs/srv/Trigger` | `planner_node` | Usuario / CLI | Recalcula el plan con la última $T_v$ y poses recibidas. |
| `/tp2/start_mission` | `std_srvs/srv/Trigger` | `follower_node` | Usuario / CLI | Inicia la misión cuando `mission.auto_start: false`. |
| `/tp2/abort_mission` | `std_srvs/srv/Trigger` | `follower_node` | Usuario / CLI | Aborta la misión y comanda aterrizaje inmediato. |
| `/tp2/emergency_stop` | `std_srvs/srv/Trigger` | `safety_node` | Usuario / CLI | Activa manualmente la parada de emergencia global. |
| `/tp2/reset_safety` | `std_srvs/srv/Trigger` | `safety_node` | Usuario / CLI | Reinicia el estado de E-stop (solo con drones en tierra). |
| `/{name}/takeoff` *(real)* | `crazyflie_interfaces/srv/Takeoff` | Crazyswarm2 | `follower_node` | Despegue de alto nivel del Crazyflie. |
| `/{name}/land` *(real)* | `crazyflie_interfaces/srv/Land` | Crazyswarm2 | `follower_node`, `safety_node` | Aterrizaje controlado y parada de emergencia. |
| `/{name}/notify_setpoints_stop` *(real)* | `crazyflie_interfaces/srv/NotifySetpointsStop` | Crazyswarm2 | `follower_node`, `safety_node` | Devuelve control al High-Level Commander antes de `land`/`takeoff`. |

### 2.5 Estrategia de navegación y formación

- **Formación horizontal coplanar**: en Nivel 2 se mantiene un segmento de lado nominal $0{,}275\text{ m}$ ($0{,}29\text{ m}$ en lab) y en Nivel 3 un triángulo equilátero horizontal dentro de $[0{,}25;\, 0{,}30]\text{ m}$, con $dz = 0$ para evitar *downwash*.
- **Cruce de ventana sin formación**: en paredes verticales o rotadas los drones se enfilan y cruzan simultáneamente en fila india (`single_file`, separación $0{,}40\text{ m}$) sobre un riel suavizado compartido. En paredes horizontales (techo) o inclinadas ($|n_z| > 0{,}30$), el planificador pasa automáticamente a cruce secuencial con zonas de espera en semiplanos XY opuestos para evitar *downwash*.
- **Trayectorias $C^2$**: cada etapa combina una polilínea suavizada con arcos circulares parametrizada por longitud de arco y una ley temporal cúbica que acota $v_{\max}$ y $a_{\max}$ (incluida la aceleración centrípeta en curvas).
- **Incorporación progresiva opcional**: con `mission.progressive_join: true`, el plan ejecuta rondas sucesivas balanceadas (`cf1` -> `cf2+cf3` -> `cf1+cf2+cf3` para Nivel 3).

## 3. Parametrización

Todos los parámetros del entorno, pared/ventana, misión, formación, control, seguridad y tópicos se cargan desde YAML (`config/params_sim.yaml`, `config/params_sim_ceiling.yaml`, `config/params_real.yaml`) y pueden sobrescribirse al lanzar mediante argumentos:

- `level`: `1`, `2` o `3`
- `open_loop`: `true` (por defecto) o `false` (lazo cerrado)
- `control_mode`: `position`, `full_state` o `velocity`
- `progressive_join`: `true` o `false`
- `wall_normal_axis`: `x`, `y` o `z`
- `backend`: `sim` o `crazyswarm2`

## 4. Compilación, simulación y validación

### Compilación y tests

El workspace usa Pixi con ROS 2 Jazzy (`osx-arm64`):

```bash
pixi run --frozen build
pixi run --frozen test
```

Suite de pruebas (46 tests totales; 45 activos localmente y 1 de integración de `crazyflie_interfaces` que se ejecuta cuando ese paquete está instalado):

| Archivo | Casos | Cobertura |
|---|---:|---|
| `test_trajectories.py` | 4 | Perfil $C^2$, arcos circulares por longitud de arco, aceleración centrípeta y riel compartido `single_file`. |
| `test_geometry.py` | 6 | Transformaciones $SE(3)$, eje normal parametrizable, pared vs ventana, formación coplanar y *downwash*. |
| `test_safety.py` | 5 | Los 4 triggers obligatorios de E-stop, *downwash*, altura mínima y persistencia de E-stop. |
| `test_planner.py` | 10 | Planes Niveles 1 a 3, mismo sector, pared rotada, `single_file`, límites dinámicos, techo horizontal, pared inclinada 45° y modo progresivo. |
| `test_follower_e2e.py` | 13 | Simulación completa en lazo cerrado y lazo abierto (Niveles 1 a 3, pared rotada, techo, inclinada, progresivo y 4 casos de E-stop). |
| `test_real_backend.py` | 6 | Tolerancia Mocap en piso, altura real de pad, ciclo de vida `Crazyswarm2Backend`, orientación del triángulo, modo progresivo balanceado y `/goal_pose`. |
| `test_ros_nodes.py` | 2 | Integración de nodos ROS 2 (`planner_node`, `follower_node`, `safety_node`). |

### Simulación en vivo con RViz2

Terminal 1 (visualización):
```bash
pixi run --frozen rviz
```

Terminal 2 (simulación):
```bash
pixi run --frozen sim-lvl1        # Nivel 1: 1 CF
pixi run --frozen sim-lvl2        # Nivel 2: 2 CFs en formación
pixi run --frozen sim-lvl3        # Nivel 3: 3 CFs en formación
pixi run --frozen sim-progressive # Incorporación progresiva 1 -> 2 -> 3 CFs
pixi run --frozen sim-ceiling     # Ventana horizontal en techo con 3 CFs
```

Inyección de fallas durante el vuelo para probar la parada de emergencia:
```bash
pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" topic pub --once /sim/inject_fault std_msgs/msg/String "data: '\''pose_drop:cf2'\''"'
# Otras fallas disponibles: 'wall_hit:cf1', 'out_of_bounds:cf1', 'inter_cf'
```

### Validación automática y resultados

```bash
pixi run --frozen validate
```

Ejecuta los escenarios de misión y los 4 casos de E-stop, guardando métricas en [evidence/validation_summary.json](evidence/validation_summary.json) y gráficos 3D, de altura $Z(t)$ y distancias inter-CF en `evidence/`:

| Escenario | Nivel | Completada | Duración | Permanencia | $Z_{\min}$ crucero | Banda formación $[d_{\min}, d_{\max}]$ | E-Stop |
|---|:---:|:---:|---:|---:|---:|:---:|:---:|
| `Nivel_1_1CF` | 1 | Sí | 19,96 s | 2,00 s | 0,5427 m | N/A | Ninguno |
| `Nivel_2_2CF_Formacion` | 2 | Sí | 30,60 s | 2,00 s | 0,5344 m | `[0,2698 ; 0,2753] m` | Ninguno |
| `Nivel_3_3CF_Formacion` | 3 | Sí | 31,28 s | 2,00 s | 0,5344 m | `[0,2710 ; 0,2756] m` | Ninguno |
| `Nivel_3_Pared_Rotada_30deg` | 3 | Sí | 31,68 s | 2,00 s | 0,5344 m | `[0,2710 ; 0,2756] m` | Ninguno |

Los 4 ensayos de falla (`EStop_Wall_Collision`, `EStop_Out_Of_Bounds`, `EStop_Pose_Timeout` y `EStop_Inter_CF`) disparan correctamente el código esperado y aterrizan todas las aeronaves.

#### Gráficos de simulación

**Nivel 1 (1 CF):**

![Nivel 1 - 1 CF](evidence/Nivel_1_1CF.png)

**Nivel 2 (2 CFs en formación):**

![Nivel 2 - 2 CFs en formación](evidence/Nivel_2_2CF_Formacion.png)

**Nivel 3 (3 CFs en formación):**

![Nivel 3 - 3 CFs en formación](evidence/Nivel_3_3CF_Formacion.png)

**Nivel 3 con pared rotada 30° en SE(3):**

![Nivel 3 - Pared rotada 30°](evidence/Nivel_3_Pared_Rotada_30deg.png)

### Video de demostración

- [Video de demostración del vuelo (MP4, 1080p)](evidence/Video-Demostracion.mp4)

## 5. Ejecución en laboratorio (vuelo real)

1. Revisar [config/params_real.yaml](ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml) con las dimensiones reales del entorno, geometría de la ventana (`window_radius`, `wall_normal_axis`), `level` y nombres de tópicos.
2. Compilar y lanzar el stack sin simulador (con `mocap_bridge_node` si el laboratorio publica `/poses`):
   ```bash
   pixi run --frozen build
   pixi run --frozen mission level:=1
   ```
3. Opcionalmente ajustar el objetivo desde RViz2 con **2D Goal Pose** (`/goal_pose`) o **Publish Point** (`/clicked_point`) antes de despegar.
4. Iniciar la misión una vez verificadas poses y $T_v$:
   ```bash
   ros2 service call /tp2/start_mission std_srvs/srv/Trigger
   ```
5. Parada de emergencia manual:
   ```bash
   ros2 service call /tp2/emergency_stop std_srvs/srv/Trigger
   ```

Más detalle en [docs/arquitectura.md](docs/arquitectura.md).
