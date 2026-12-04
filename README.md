# TP2 — Sistema de Navegación Autónoma y Vuelo en Formación para UAV (Crazyflie)

Autores: Matias Luciano Antezana, Ignacio Schuemer y Segundo Santos Torrado — Grupo 4 (Robótica Avanzada).

Implementación completa en **ROS 2 Jazzy** del sistema de navegación autónoma, vuelo en formación y mecanismos de seguridad para vehículos aéreos no tripulados Crazyflie según la [consigna](tp2-uav.pdf).

---

## Características principales

- **Tres módulos desacoplados en ROS 2**:
  1. **Generador de trayectorias (`planner_node`)**: planifica misiones completas de ida y vuelta en $SE(3)$ con perfiles polinomiales quínticos de mínimo jerk ($C^2$), detección automática de sectores respecto a la `PARED`, cruce secuencial 1 a 1 por la `VENTANA` y permanencia estable de $2.0\text{ s}$ en el `OBJETIVO`.
  2. **Seguidor de trayectorias (`follower_node`)**: controlador en lazo cerrado con líder virtual sincronizado (regulación de avance $\dot{s}$), feedforward + PD de posición y acoplamiento de consenso entre pares que sostiene las distancias en formación dentro de $[0.25, 0.30]\text{ m}$.
  3. **Mecanismos de seguridad (`safety_node`)**: supervisor independiente a 50 Hz que dispara aterrizaje inmediato de **todas** las aeronaves y reporta en pantalla el motivo exacto ante colisión con `PARED`, salida del `ENTORNO`, pérdida de pose $> 0.20\text{ s}$, distancia inter-CF $< 0.15\text{ m}$, efecto *downwash*, altura mínima en crucero o E-stop manual.
- **Niveles 1, 2 y 3 sin apilamiento vertical (*downwash*)**:
  - Nivel 1: 1 CF.
  - Nivel 2: 2 CFs en segmento horizontal de $0.275\text{ m}$ (coplanares en $Z$).
  - Nivel 3: 3 CFs en triángulo equilátero horizontal de lado $0.275\text{ m}$ (los 3 pares cumplen $d_{ij} = 0.275\text{ m} \in [0.25, 0.30]\text{ m}$ y ningún dron vuela debajo de otro).
  - Transiciones explícitas sin formación en despegue, aterrizaje y cruce por `VENTANA`.
- **Modo de incorporación progresiva (`mission.progressive_join: true`)**: permite que despegue primero `cf1` solo (ida, permanencia `2 s` y vuelta), luego despegue `cf2` para unirse en formación de 2 (ida y vuelta), y finalmente despegue `cf3` para completar la formación de 3 (ida, vuelta y aterrizaje conjunto), manteniendo cero *downwash* incluso sobre los drones en tierra.
- **Parametrización total**: cero valores fijos en el código (`config/params_sim.yaml` y `config/params_real.yaml`), incluyendo eje normal de $R_v$ (`x`/`y`/`z`), límites de `ENTORNO`, $\Delta_P$, $D_P$, $r_v$, remapping de tópicos y backend (`sim` / `crazyswarm2`).

Ver arquitectura detallada (diagrama de nodos, tópicos, servicios y máquina de estados) en [docs/arquitectura.md](docs/arquitectura.md).

---

## Instalación, compilación y pruebas

Usa el mismo entorno **Pixi + RoboStack ROS 2 Jazzy (`osx-arm64`)** compartido con el resto del repositorio:

```bash
# Desde Advanced-Robotics-tp2/
pixi run --frozen build
pixi run --frozen test
```

### Suite de pruebas (`28 casos`)

| Archivo | Casos | Qué valida |
|---|---:|---|
| `test_geometry.py` | 6 | Transformaciones $SE(3)$, normal parametrizable de $R_v$, colisión con pared vs ventana, geometría coplanar de formación $[0.25, 0.30]\text{ m}$, límites del entorno, anti-downwash y asignación óptima sin cruces. |
| `test_safety.py` | 5 | Los 4 triggers obligatorios de E-stop (pared, entorno, timeout $> 0.2\text{ s}$, distancia $< 0.15\text{ m}$), *downwash*, altura mínima y enclavamiento (*latching*). |
| `test_planner.py` | 6 | Planes completos de ida y vuelta para Niveles 1, 2 y 3, omisión de ventana en mismo sector, pared rotada arbitrariamente en $SE(3)$ e incorporación progresiva `1 -> 2 -> 3`. |
| `test_follower_e2e.py` | 9 | Simulación cerrada con inercia y ruido para Niveles 1, 2, 3, pared rotada 30°, incorporación progresiva `1 -> 2 -> 3` y los 4 escenarios de E-stop con aterrizaje global. |
| `test_ros_nodes.py` | 2 | Integración real `rclpy` entre `sim_node`, `planner_node`, `follower_node` y `safety_node`. |

---

## Simulación interactiva y validación

### 1. Validación automática y gráficos (`evidence/`)

```bash
pixi run --frozen validate
```

Resultados obtenidos en lazo cerrado con dinámica de 1.er orden ($\tau = 0.10\text{ s}$) y ruido de posición ($\sigma = 2\text{ mm}$):

| Escenario | Nivel | Completada | Duración | Permanencia | $Z_{\min}$ crucero | Banda formación $[d_{\min}, d_{\max}]$ | E-Stop |
|---|:---:|:---:|---:|---:|---:|:---:|:---:|
| `Nivel_1_1CF` | 1 | Sí | 33.50 s | 2.00 s | 0.5047 m | N/A | Ninguno |
| `Nivel_2_2CF_Formacion` | 2 | Sí | 75.46 s | 2.00 s | 0.5048 m | **[0.2727, 0.2830] m** | Ninguno |
| `Nivel_3_3CF_Formacion` | 3 | Sí | 84.14 s | 2.00 s | 0.5051 m | **[0.2541, 0.2798] m** | Ninguno |
| `Nivel_3_Pared_Rotada_30deg` | 3 | Sí | 97.82 s | 2.00 s | 0.5048 m | **[0.2617, 0.2772] m** | Ninguno |

Los 4 ensayos de inyección de falla (`WALL_COLLISION`, `OUT_OF_BOUNDS`, `POSE_TIMEOUT`, `INTER_CF_COLLISION`) dispararon la parada de emergencia inmediatamente, imprimieron el motivo en pantalla y aterrizaron todas las aeronaves ($z \le 0.03\text{ m}$).

Gráficos generados en `evidence/`:
- `evidence/Nivel_1_1CF.png`
- `evidence/Nivel_2_2CF_Formacion.png`
- `evidence/Nivel_3_3CF_Formacion.png`
- `evidence/Nivel_3_Pared_Rotada_30deg.png`
- `evidence/validation_summary.json`

### 2. Ejecutar simulación ROS 2 en vivo + RViz2

Terminal 1 (simulador + stack de navegación):
```bash
pixi run --frozen sim-lvl1        # Nivel 1 (1 CF)
pixi run --frozen sim-lvl2        # Nivel 2 (2 CFs en formación)
pixi run --frozen sim-lvl3        # Nivel 3 (3 CFs en formación)
pixi run --frozen sim-progressive # Incorporación progresiva: 1 CF -> +2do CF -> +3er CF (79 pasos)
```

Terminal 2 (visualización 3D en RViz2):
```bash
pixi run --frozen rviz
```

Para demostrar en vivo los mecanismos de parada de emergencia durante la simulación:
```bash
# Ejemplo: provocar pérdida de pose de cf2 (> 0.2 s)
pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" topic pub --once /sim/inject_fault std_msgs/msg/String "data: '\''pose_drop:cf2'\''"'
# Otras fallas soportadas: 'wall_hit:cf1', 'out_of_bounds:cf1', 'inter_cf'
```

---

## Adaptación al turno de vuelo real

1. Editar `ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml` con los valores entregados por la cátedra:
   - Dimensiones del `ENTORNO`, $\Delta_P$, $D_P$, $r_v$ y `wall_normal_axis` (`"x"`, `"y"` o `"z"`).
   - Tópicos reales (`topics.pose_topic_template`, `topics.wall_transform_topic`) y `topics.backend` (`"crazyswarm2"`).
   - `mission.use_initial_pose_as_origin: true` captura automáticamente el `ORIGEN` de cada CF sobre el piso.
2. Recompilar (`pixi run --frozen build`) y lanzar el stack sin simulador:
   ```bash
   pixi run --frozen mission level:=1
   ```
3. Iniciar la misión explícitamente una vez verificadas las poses y $T_v$:
   ```bash
   pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" service call /tp2/start_mission std_srvs/srv/Trigger'
   ```
4. Parada de emergencia manual en cualquier instante:
   ```bash
   pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" service call /tp2/emergency_stop std_srvs/srv/Trigger'
   ```
