# TP2 — Navegación Autónoma y Vuelo en Formación para UAV (Crazyflie)

Autores: Matias Luciano Antezana, Ignacio Schuemer y Segundo Santos Torrado.

Trabajo práctico de Robótica Avanzada, Grupo 4. Implementa en ROS 2 Jazzy un sistema de navegación autónoma, vuelo en formación y supervisión de seguridad para 1 a 3 aeronaves Crazyflie según la [consigna](tp2-uav.pdf).

## Arquitectura

El paquete `tp2_uav_nav` separa el sistema en tres nodos principales más un simulador 3D y visualización en RViz2 (ver diagrama completo de nodos, tópicos y servicios en [docs/arquitectura.md](docs/arquitectura.md)):

- `planner_node`: lee la transformación $T_v \in SE(3)$ de la pared/ventana y las poses de inicio, detecta si origen y objetivo están en sectores distintos y genera las trayectorias quínticas ($C^2$) de ida y vuelta. Soporta pared en cualquier orientación 3D (vertical, inclinada u horizontal tipo techo) y tanto despegue simultáneo como incorporación progresiva (`1 -> 2 -> 3` drones).
- `follower_node`: sigue las trayectorias a 50 Hz con reloj virtual sincronizado (regulación de avance ante rezago), lazo PD + feedforward y término de consenso entre pares durante los tramos en formación para mantener las distancias en $[0,25;\, 0,30]\text{ m}$. En Nivel 3 usa triángulo equilátero horizontal de lado $0,275\text{ m}$ para que los tres pares cumplan la banda y ningún dron vuele debajo de otro.
- `safety_node`: supervisa de forma independiente a 50 Hz colisión con `PARED`, límites de `ENTORNO`, timeout de pose ($> 0,20\text{ s}$), distancia inter-CF ($< 0,15\text{ m}$), *downwash* y altura mínima en crucero. Si se dispara cualquier condición, imprime el motivo en pantalla y ordena el aterrizaje inmediato de todas las aeronaves.
- `cf_interface.py`: abstrae el envío de consignas entre el simulador local y `crazyflie_interfaces` (incluyendo `notify_setpoints_stop` antes de llamar a `takeoff`/`land`/`go_to`).

Todos los parámetros físicos, límites, tópicos y modos se configuran por YAML en `config/params_sim.yaml`, `config/params_sim_ceiling.yaml` y `config/params_real.yaml`.

## Instalación, compilación y pruebas

Usa Pixi + RoboStack con ROS 2 Jazzy (`osx-arm64`), compartiendo el entorno `.pixi` del repositorio:

```bash
pixi run --frozen build
pixi run --frozen test
```

Los 32 tests cubren:

| Archivo | Casos | Qué comprueba |
|---|---:|---|
| `test_geometry.py` | 6 | Transformaciones $SE(3)$, eje normal parametrizable de $R_v$, colisión con pared vs ventana, formación coplanar, límites de entorno y *downwash*. |
| `test_safety.py` | 5 | Los 4 triggers de parada de emergencia, *downwash*, altura mínima y enclavamiento. |
| `test_planner.py` | 8 | Planes completos para Niveles 1–3, mismo sector, pared rotada, pared horizontal en techo, pared inclinada 45° e incorporación progresiva `1 -> 2 -> 3`. |
| `test_follower_e2e.py` | 11 | Simulación cerrada con inercia y ruido para Niveles 1–3, pared rotada 30°, techo horizontal, pared inclinada 45°, modo progresivo y los 4 escenarios de E-stop. |
| `test_ros_nodes.py` | 2 | Integración real con nodos `rclpy`. |

## Simulación y validación

### Simulación en vivo con RViz2

Terminal 1 (abrir RViz2 primero):
```bash
pixi run --frozen rviz
```

Terminal 2 (elegir escenario):
```bash
pixi run --frozen sim-lvl1        # Nivel 1: 1 CF
pixi run --frozen sim-lvl2        # Nivel 2: 2 CFs en formación
pixi run --frozen sim-lvl3        # Nivel 3: 3 CFs en formación
pixi run --frozen sim-progressive # Incorporación progresiva: 1 CF -> +2do CF -> +3er CF
pixi run --frozen sim-ceiling     # Ventana horizontal en techo (normal = [0, 0, 1]) con 3 CFs
```

Para disparar fallas en vivo durante la simulación y verificar la parada de emergencia:
```bash
pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" topic pub --once /sim/inject_fault std_msgs/msg/String "data: '\''pose_drop:cf2'\''"'
# Otras fallas: 'wall_hit:cf1', 'out_of_bounds:cf1', 'inter_cf'
```

### Validación automática y gráficos

```bash
pixi run --frozen validate
```

Guarda métricas y gráficos 3D/altura/distancias en `evidence/`:

| Escenario | Nivel | Completada | Duración | Permanencia | $Z_{\min}$ crucero | Banda formación $[d_{\min}, d_{\max}]$ | E-Stop |
|---|:---:|:---:|---:|---:|---:|:---:|:---:|
| `Nivel_1_1CF` | 1 | Sí | 21,52 s | 2,00 s | 0,5129 m | N/A | Ninguno |
| `Nivel_2_2CF_Formacion` | 2 | Sí | 48,44 s | 2,00 s | 0,5128 m | `[0,2727, 0,2855] m` | Ninguno |
| `Nivel_3_3CF_Formacion` | 3 | Sí | 54,12 s | 2,00 s | 0,5126 m | `[0,2598, 0,2783] m` | Ninguno |
| `Nivel_3_Pared_Rotada_30deg` | 3 | Sí | 62,84 s | 2,00 s | 0,5130 m | `[0,2588, 0,2777] m` | Ninguno |

## Uso en laboratorio (vuelo real)

1. Ajustar `ros_ws/src/Grupo4/tp2_uav_nav/config/params_real.yaml` con las dimensiones del entorno, $\Delta_P$, $D_P$, $r_v$, `wall_normal_axis` (`x`/`y`/`z`) y nombres de tópicos del framework de prueba (`crazyflie_interfaces`).
2. Recompilar con `pixi run --frozen build` y lanzar el stack sin simulador:
   ```bash
   pixi run --frozen mission level:=1
   ```
3. Iniciar la misión cuando las poses y $T_v$ estén verificadas:
   ```bash
   pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" service call /tp2/start_mission std_srvs/srv/Trigger'
   ```
4. Parada de emergencia manual:
   ```bash
   pixi run --frozen bash -c 'python "$CONDA_PREFIX/bin/ros2" service call /tp2/emergency_stop std_srvs/srv/Trigger'
   ```
