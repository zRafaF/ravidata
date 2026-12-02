# O radar como régua do mapa 3D (prova de conceito)

Pi3X, janelas das duas caminhadas. O pico mais forte de cada quadro do radar (≥ 15 dB, isolado, persistente, 0.5-4.0 m) vota na escala de cada janela, sem tags. L1 usa um atraso radar-câmera por caminhada. As tags só julgam. Gerado em 2026-12-02 17:41.

## Escala por janela contra as tags (janelas com ≥ 3 avistamentos)

| caminhada | janelas | \|erro\| mediano rede (%) | \|erro\| mediano radar L0 (%) | radar L1 (%) | precisão radar, pares × ímpares (%) | atraso L1 mediano (s) |
|---|---|---|---|---|---|---|
| as duas | 19 | 8.3 | 4.2 | 4.2 | 1.4 | +0.00 |
| indoor_course | 11 | 3.7 | 3.9 | 3.9 | 0.8 | +0.00 |
| outdoor_course | 8 | 13.2 | 12.1 | 12.1 | 4.1 | +0.00 |

Só janelas com pelo menos 80 quadros de radar usados (critério de quantidade de dados, sem olhar as tags):

| caminhada | janelas | \|erro\| mediano rede (%) | radar L0 (%) | radar L1 (%) | janelas com radar L0 ≤ 5 % | janelas com rede ≤ 5 % |
|---|---|---|---|---|---|---|
| as duas | 9 | 7.4 | 3.1 | 3.1 | 7 | 3 |
| indoor_course | 7 | 6.0 | 3.1 | 3.1 | 6 | 3 |
| outdoor_course | 2 | 14.9 | 8.1 | 8.1 | 1 | 0 |

## Erro de profundidade nas tags (cm), por avistamento

| caminhada | avistamentos | método | mediana \|erro\| | p90 \|erro\| | dentro de ±8 cm (%) |
|---|---|---|---|---|---|
| as duas | 401 | rede | 8.9 | 21.6 | 46 |
| as duas | 394 | tags_loo | 2.0 | 7.2 | 91 |
| as duas | 401 | radar_L0 | 5.6 | 63.0 | 57 |
| as duas | 401 | radar_L1 | 5.6 | 63.0 | 57 |
| as duas | 401 | radar_L2 | 30.1 | 75.3 | 29 |
| as duas | 401 | radar_L3 | 11.7 | 72.6 | 33 |
| indoor_course | 256 | rede | 5.3 | 22.5 | 66 |
| indoor_course | 253 | tags_loo | 2.5 | 8.7 | 89 |
| indoor_course | 256 | radar_L0 | 4.5 | 41.3 | 63 |
| indoor_course | 256 | radar_L1 | 4.5 | 41.3 | 63 |
| indoor_course | 256 | radar_L2 | 32.9 | 61.7 | 27 |
| indoor_course | 256 | radar_L3 | 10.7 | 48.9 | 39 |
| outdoor_course | 145 | rede | 10.9 | 19.9 | 11 |
| outdoor_course | 141 | tags_loo | 1.1 | 4.8 | 95 |
| outdoor_course | 145 | radar_L0 | 10.6 | 75.7 | 48 |
| outdoor_course | 145 | radar_L1 | 10.6 | 75.7 | 48 |
| outdoor_course | 145 | radar_L2 | 23.4 | 75.7 | 32 |
| outdoor_course | 145 | radar_L3 | 16.9 | 77.1 | 23 |

## Leitura rápida

- útil se o radar (L1) tiver |erro| mediano de escala bem menor que o da rede e próximo das tags, e se pares × ímpares concordarem (precisão) melhor que o erro;
- L2/L3 só valem se reduzirem o erro nas tags em relação a L1;
- janelas com contraste baixo (pico pouco acima da mediana) são decisões fracas: ver windows.csv.

