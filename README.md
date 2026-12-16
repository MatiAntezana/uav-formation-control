# TP2 - Navegación Autónoma y Vuelo en Formación (Crazyflie)

---

<table>
  <tr>
    <td width="36%" align="center" valign="middle">
      <img src="https://raw.githubusercontent.com/MatiAntezana/CarRacing/main/image.png" alt="University of San Andres logo" width="320" />
    </td>
    <td width="64%" valign="top">
      <h2>TP2: Navegación Autónoma y Vuelo en Formación (Crazyflie)</h2>
      <p><strong>Materia:</strong> Robótica Avanzada</p>
      <p><strong>Institución:</strong> Universidad de San Andrés, Argentina</p>
      <p><strong>Carrera:</strong> Ingeniería en Inteligencia Artificial</p>
      <p><strong>Año académico:</strong> 5° año</p>
    </td>
  </tr>
</table>

---

Grupo 4: Matias Luciano Antezana, Ignacio Schuemer y Segundo Santos Torrado.

Paquete ROS 2 Jazzy (`ros_ws/src/Grupo4/tp2_uav_nav`) para navegación autónoma, vuelo en formación (1 a 3 Crazyflies) y supervisión de seguridad según la [consigna](tp2-uav.pdf).

![Cruce de 3 Crazyflies en formación por el aro](evidence/demo_3cf_aro.gif)

[Ver video completo (MP4, 1080p)](evidence/Video-Demostracion.mp4)

## Nodos

| Nodo | Función |
|---|---|
| `planner_node` | Lee la pose de la pared/ventana (`T_v`) y las poses iniciales, calcula las trayectorias C2 y publica el plan (`/tp2/plan_json` y `/tp2/planned_path/{name}`). Escucha `/goal_pose` y `/clicked_point` de RViz2 mientras está en `IDLE`. |
| `follower_node` | Ejecuta el plan etapa por etapa en lazo abierto por tiempo (`open_loop: true`) o lazo cerrado con consenso de formación, enviando comandos mediante `cf_interface.py`. |
| `safety_node` | Controla a 50 Hz timeout de pose (> 0.20 s), límites del entorno, colisión con pared fuera de la ventana, distancia entre drones (< 0.15 m), downwash y altura mínima. Si detecta una falla, imprime el motivo y manda aterrizaje inmediato a todos los drones. |
| `mocap_bridge_node` | Convierte `/poses` (`NamedPoseArray` del Mocap del laboratorio) a tópicos `PoseStamped` por dron y ventana. |
| `sim_node` | Simulador 3D de 1 a 3 drones con inyección de fallas (`/sim/inject_fault`). |
| `viz_node` | Publica marcadores 3D (`/tp2/markers`) para RViz2. |

## Tópicos

| Tópico | Tipo | Publicador | Suscriptor(es) | Uso |
|---|---|---|---|---|
| `/{name}/pose` (sim) / `/tp2/mocap/{name}/pose` (real) | `PoseStamped` | `sim_node` / `mocap_bridge_node` | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Pose de cada dron (configurable en YAML). |
| `/wall/transform` (sim) / `/tp2/wall/pose` (real) | `PoseStamped` | `sim_node` / `mocap_bridge_node` | `planner_node`, `follower_node`, `safety_node`, `viz_node` | Pose `T_v` de la pared y ventana. |
| `/poses` (lab) | `NamedPoseArray` | Mocap | `mocap_bridge_node` | Cuerpos rígidos del laboratorio. |
| `/tp2/plan_json` | `String` | `planner_node` | `follower_node`, `viz_node` | Plan de etapas serializado. |
| `/tp2/planned_path/{name}` | `Path` | `planner_node` | `rviz2` | Trayectoria planeada por dron. |
| `/tp2/mission_status` | `String` | `follower_node` | `safety_node`, `planner_node`, `viz_node` | Etapa actual, progreso, formación y distancias. |
| `/tp2/references` | `PoseArray` | `follower_node` | `rviz2` | Referencias actuales de los drones. |
| `/tp/{name}/referencia` (lab) | `PointStamped` | `follower_node` | Juez lab | Referencia por dron (opcional en YAML). |
| `/tp2/emergency_stop` | `Bool` | `safety_node` | `follower_node`, `viz_node` | Estado de parada de emergencia. |
| `/tp2/emergency_reason` | `String` | `safety_node` | `viz_node` | Motivo de la parada de emergencia. |
| `/{name}/cmd_position` | `PoseStamped` / `Position` | `follower_node` | `sim_node` / Crazyswarm2 | Setpoint de posición. |
| `/{name}/cmd_velocity` / `cmd_velocity_world` | `TwistStamped` / `VelocityWorld` | `follower_node` | `sim_node` / Crazyswarm2 | Setpoint de velocidad. |
| `/{name}/cmd_full_state` (real) | `FullState` | `follower_node` | Crazyswarm2 | Setpoint de posición, velocidad y aceleración. |
| `/{name}/cmd_takeoff`, `/{name}/cmd_land` (sim) | `Float64` | `follower_node`, `safety_node` | `sim_node` | Despegue y aterrizaje en simulación. |
| `/goal_pose`, `/clicked_point` | `PoseStamped` / `PointStamped` | `rviz2` | `planner_node` | Selección de objetivo desde RViz2 en `IDLE`. |
| `/tp2/markers` | `MarkerArray` | `viz_node` | `rviz2` | Entorno, pared/ventana, drones y enlaces. |
| `/sim/inject_fault` (sim) | `String` | CLI | `sim_node` | Fallas: `wall_hit:<cf>`, `out_of_bounds:<cf>`, `pose_drop:<cf>`, `inter_cf`, `clear`. |

## Servicios

| Servicio | Tipo | Servidor | Uso |
|---|---|---|---|
| `/tp2/replan` | `std_srvs/srv/Trigger` | `planner_node` | Recalcula el plan con la última `T_v` y poses. |
| `/tp2/start_mission` | `std_srvs/srv/Trigger` | `follower_node` | Arranca la misión cuando `auto_start: false`. |
| `/tp2/abort_mission` | `std_srvs/srv/Trigger` | `follower_node` | Aborta la misión y aterriza todos los drones. |
| `/tp2/emergency_stop` | `std_srvs/srv/Trigger` | `safety_node` | Parada de emergencia manual. |
| `/tp2/reset_safety` | `std_srvs/srv/Trigger` | `safety_node` | Resetea el estado de emergencia en tierra. |
| `/{name}/takeoff`, `/{name}/land`, `/{name}/notify_setpoints_stop` (real) | `crazyflie_interfaces` | Crazyswarm2 | Servicios de alto nivel del Crazyflie. |

## Compilación y simulación

Todos los parámetros físicos, de control y nombres de tópicos están en `config/params_sim.yaml`, `config/params_sim_ceiling.yaml` y `config/params_real.yaml` (sobrescribibles por launch con `level`, `open_loop`, `control_mode`, `progressive_join`, `wall_normal_axis` y `backend`).

Compilar y correr los tests:

```bash
pixi run --frozen build
pixi run --frozen test
```

Simulación en vivo con RViz2:

```bash
# Terminal 1
pixi run --frozen rviz

# Terminal 2 (elegir escenario)
pixi run --frozen sim-lvl1        # 1 CF
pixi run --frozen sim-lvl2        # 2 CFs en formación
pixi run --frozen sim-lvl3        # 3 CFs en formación
pixi run --frozen sim-progressive # Incorporación progresiva 1 -> 2 -> 3
pixi run --frozen sim-ceiling     # Ventana horizontal en techo
```

Inyectar una falla en simulación:

```bash
pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" topic pub --once /sim/inject_fault std_msgs/msg/String "data: '\''pose_drop:cf2'\''"'
```

## Validación y evidencia

El script `scripts/validate_mission.py` (`pixi run --frozen validate`) corre los 4 escenarios y las 4 fallas de E-stop y guarda los resultados en [evidence/validation_summary.json](evidence/validation_summary.json):

| Escenario | Nivel | Duración | Permanencia | Z min crucero | Distancia formación | E-Stop |
|---|:---:|---:|---:|---:|:---:|:---:|
| `Nivel_1_1CF` | 1 | 19.96 s | 2.00 s | 0.5427 m | - | Ninguno |
| `Nivel_2_2CF_Formacion` | 2 | 30.60 s | 2.00 s | 0.5344 m | [0.2698, 0.2753] m | Ninguno |
| `Nivel_3_3CF_Formacion` | 3 | 31.28 s | 2.00 s | 0.5344 m | [0.2710, 0.2756] m | Ninguno |
| `Nivel_3_Pared_Rotada_30deg` | 3 | 31.68 s | 2.00 s | 0.5344 m | [0.2710, 0.2756] m | Ninguno |

Los 4 ensayos de falla (`EStop_Wall_Collision`, `EStop_Out_Of_Bounds`, `EStop_Pose_Timeout` y `EStop_Inter_CF`) activan la parada de emergencia y aterrizan todas las aeronaves.

### Gráficos de simulación

![Nivel 1 - 1 CF](evidence/Nivel_1_1CF.png)

![Nivel 2 - 2 CFs en formación](evidence/Nivel_2_2CF_Formacion.png)

![Nivel 3 - 3 CFs en formación](evidence/Nivel_3_3CF_Formacion.png)

![Nivel 3 - Pared rotada 30°](evidence/Nivel_3_Pared_Rotada_30deg.png)

## Vuelo en laboratorio

1. Ajustar [params_real.yaml](ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml) con las dimensiones reales, radio/normal de la ventana, nivel y tópicos.
2. Compilar y lanzar el stack sin simulador:
   ```bash
   pixi run --frozen build
   pixi run --frozen mission level:=1
   ```
3. Iniciar la misión cuando estén verificadas las poses y `T_v`:
   ```bash
   ros2 service call /tp2/start_mission std_srvs/srv/Trigger
   ```
4. Parada de emergencia manual:
   ```bash
   ros2 service call /tp2/emergency_stop std_srvs/srv/Trigger
   ```
