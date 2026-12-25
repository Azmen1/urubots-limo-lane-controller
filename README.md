# Urubots LIMO — Controlador 100% Visão de Faixa Direita + Desvio de Cones

Controlador puramente baseado em visão computacional (OpenCV + NumPy, sem telemetria do simulador para controle) para manter um veículo autônomo (**DonkeySim** e **AgileX LIMO / Jetson Nano**) centralizado na **faixa da direita** e **contornar cones** pela faixa da esquerda, retornando à faixa da direita logo após a ultrapassagem.

---

## Demonstração no Simulador (DonkeySim)

<p align="center">
  <img src="docs/media/limo_cone_overtake.gif" alt="Ultrapassagem de cone em tempo real no DonkeySim" width="480" />
</p>

| Faixa direita (`RIGHT`) | Desvio pela esquerda (`SHIFT_LEFT`) | Retorno à faixa (`RETURN_RIGHT`) |
| :---: | :---: | :---: |
| ![Faixa direita](docs/media/limo_right_lane.png) | ![Desvio de cone](docs/media/limo_cone_avoidance.png) | ![Retorno à faixa direita](docs/media/limo_return_lane.png) |

---

## Estrutura do Repositório

- `right_lane_controller.py` — Controlador principal 100% visão (`RightLaneController`, `RightLaneConfig`):
  - Rastreamento perspectiva linha-a-linha das faixas brancas (borda sólida externa direita + faixa tracejada central).
  - Detecção de polaridade de faixa (direita vs. esquerda com histerese) e proteção contra cruzamento de borda sólida.
  - Máquina de estados de ultrapassagem de cones: `RIGHT → SHIFT_LEFT → PASS_CONE → RETURN_RIGHT → RIGHT` (ignora cones parados na faixa esquerda).
  - Otimizado para ARM (Jetson Nano em modo `5W`: `~28 ms/frame`, `15+ FPS` estáveis em Python 3.8 + OpenCV 4.2 + NumPy 1.17).
- `limo_right_lane_runner.py` — Script ponte para o **AgileX LIMO real** (Jetson Nano):
  - Captura em thread dedicada da câmera USB **Orbbec Dabai DC1** (`/dev/video0`, `640x480 MJPG`).
  - Comunicação UART direta com a STM32 do chassi em `/dev/ttyTHS1 @ 460800` bps (protocolo AgileX `0x421 / 0x111 / 0x211 / 0x221 / 0x251..0x254`).
  - Suporte automático a **Ackermann (`motion_mode = 1`, LEDs verdes)** e **4WD Diferencial (`motion_mode = 0`, LEDs amarelos)**.
  - Segurança: watchdog `0,5 s`, parada imediata `(0, 0)` em `Ctrl+C`, perda de câmera ou perda de faixa.
- `limo_lane_config.json` — Parâmetros calibrados na arena real com a câmera Dabai DC1 (`horizon_y = 24`, `W(y) = 1.298 * (y - 6.4)`, limiares HSV reais de branco/laranja, ganhos suaves para 4WD).
- `sim/` — Scripts de execução e benchmark no DonkeySim (`run_race_cones_sim.py`, `run_outer_loop_sim.py`, `benchmark_outer_3x10.py`, `benchmark_3x10.py`).
- `benchmarks/` — Resultados JSON validados no simulador.

---

## Resultados Validados no Simulador (DonkeySim — Pista `race` com Cones)

- **Benchmark formal de 10 voltas** (`benchmarks/benchmark_race_cones_10laps.json`):
  - **10 / 10 voltas concluídas** (`268,53 m` em `12 min 03 s`, `14.463` frames)
  - **0 colisões** (`40` ultrapassagens de cones na faixa direita + `10` passagens ao lado do cone da faixa esquerda)
  - **0 cruzamentos** da borda externa esquerda
  - Centralização na faixa direita (`RIGHT`): `|e_lat| = 0,102`, **`96,01%`** centralizado (`<= 0,35`), **`99,41%`** dentro da faixa (`<= 0,70`)
- **Validação visual adicional de 5 voltas** (`benchmarks/race_cones_5laps_visual.json`):
  - **5 / 5 voltas concluídas**, **20 / 20 desvios exatos**, **0 colisões**, **`96,27%`** centralizado (`99,46%` dentro).
  - **Total acumulado:** **15 voltas seguidas / 60 cones contornados com 0 colisões**.

---

## Como Rodar no AgileX LIMO Real (Jetson Nano — Python 3.8 do Host)

Copie `right_lane_controller.py`, `limo_right_lane_runner.py` e `limo_lane_config.json` para a mesma pasta que `limo_driver.py` (ex.: `~/urubots-car-framework/app/control/`).

```bash
# 1. Capturar 1 foto + debug + mascaras HSV (motores desligados)
python3 limo_right_lane_runner.py --capture /tmp/check.jpg

# 2. Dry-run ao vivo (camera + visao sem acionar motores)
python3 limo_right_lane_runner.py --dry-run --duration 10

# 3. Teste seguro de atuadores (RODAS SUSPENSAS!)
python3 limo_right_lane_runner.py --test-actuators --max-speed 0.25

# 4. Rodar na arena sem cones
python3 limo_right_lane_runner.py --drive --no-cones --max-speed 0.24 --duration 60

# 5. Rodar na arena COM desvio de cones
python3 limo_right_lane_runner.py --drive --max-speed 0.24 --duration 90 --debug-dir /tmp/limo_run --save-every 6
```

## Como Rodar no Simulador (DonkeySim)

```bash
# Pista continua com cones ('race')
PYTHONPATH=. python3 sim/run_race_cones_sim.py --scene race --laps 10

# Pista continua externa sem cones
PYTHONPATH=. python3 sim/run_outer_loop_sim.py --scene urban_no_conos --laps 10
```

## Licença

Distribuído sob a licença **MIT** — veja [LICENSE](LICENSE).
