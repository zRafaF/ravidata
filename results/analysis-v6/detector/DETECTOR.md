# Detector aprendido (o celular ensina o radar)

Rótulos do analysis-v6 (cone ±45°, tolerância ±8 cm). Rede: últimos 8 perfis de distância -> distância do obstáculo mais próximo (uma resposta por quadro); os detectores clássicos entram com o seu retorno mais próximo.
pass = teste em uma passada, treino nas outras cinco gravações (mesmos percursos); env = treino em um ambiente, teste no outro (cena nunca vista). Intervalos de 95 % por bootstrap em blocos de 5 s.

## as duas caminhadas (limiar da rede 0.0)

| método | esquema | ret./q | precisão | outro inst. | ganho | nada | rev. mais próximo | alarme 1,5 m P/R/TFP |
|---|---|---|---|---|---|---|---|---|
| limiar 12 dB (mais próximo) | - | 0.81 | 0.66 [0.59; 0.73] | 0.48 | 0.17 [0.12; 0.24] | 0.23 | 0.11 [0.08; 0.15] | 0.73/0.57/0.35 |
| CA-CFAR (mais próximo) | - | 0.53 | 0.70 [0.64; 0.76] | 0.54 | 0.17 [0.09; 0.24] | 0.19 | 0.11 [0.08; 0.14] | 0.80/0.45/0.19 |
| rede | pass | 0.87 | 0.64 [0.59; 0.68] | 0.44 | 0.20 [0.13; 0.25] | 0.24 | 0.40 [0.35; 0.45] | 0.83/0.88/0.32 |
| rede | env | 1.00 | 0.43 [0.38; 0.49] | 0.46 | -0.02 [-0.10; 0.05] | 0.43 | 0.18 [0.14; 0.21] | 0.64/0.80/0.76 |

## indoor_course (limiar da rede 0.0)

| método | esquema | ret./q | precisão | outro inst. | ganho | nada | rev. mais próximo | alarme 1,5 m P/R/TFP |
|---|---|---|---|---|---|---|---|---|
| limiar 12 dB (mais próximo) | - | 0.97 | 0.76 [0.66; 0.83] | 0.60 | 0.16 [0.06; 0.24] | 0.18 | 0.18 [0.12; 0.22] | 0.85/0.72/0.41 |
| CA-CFAR (mais próximo) | - | 0.76 | 0.68 [0.59; 0.75] | 0.60 | 0.07 [-0.02; 0.15] | 0.23 | 0.12 [0.09; 0.16] | 0.80/0.52/0.44 |
| rede | pass | 1.00 | 0.64 [0.58; 0.69] | 0.50 | 0.14 [0.03; 0.22] | 0.30 | 0.42 [0.35; 0.47] | 0.87/0.93/0.46 |
| rede | env | 0.99 | 0.52 [0.44; 0.61] | 0.55 | -0.03 [-0.16; 0.07] | 0.39 | 0.19 [0.14; 0.24] | 0.79/0.77/0.69 |

## outdoor_course (limiar da rede 0.0)

| método | esquema | ret./q | precisão | outro inst. | ganho | nada | rev. mais próximo | alarme 1,5 m P/R/TFP |
|---|---|---|---|---|---|---|---|---|
| limiar 12 dB (mais próximo) | - | 0.68 | 0.53 [0.40; 0.66] | 0.34 | 0.19 [0.10; 0.28] | 0.29 | 0.04 [0.03; 0.05] | 0.54/0.37/0.33 |
| CA-CFAR (mais próximo) | - | 0.34 | 0.76 [0.66; 0.83] | 0.40 | 0.36 [0.26; 0.46] | 0.11 | 0.09 [0.05; 0.15] | 0.81/0.35/0.09 |
| rede | pass | 0.75 | 0.63 [0.55; 0.71] | 0.37 | 0.26 [0.16; 0.35] | 0.17 | 0.38 [0.30; 0.47] | 0.77/0.83/0.26 |
| rede | env | 1.00 | 0.35 [0.27; 0.43] | 0.37 | -0.02 [-0.14; 0.08] | 0.46 | 0.16 [0.11; 0.21] | 0.52/0.83/0.80 |

## Varredura do limiar da rede (as duas caminhadas)

| esquema | limiar | ret./q | precisão | ganho | rev. mais próximo |
|---|---|---|---|---|---|
| pass | 0.0 | 0.87 | 0.64 | +0.20 | 0.40 |
| pass | 0.2 | 0.84 | 0.64 | +0.20 | 0.40 |
| pass | 0.3 | 0.72 | 0.67 | +0.23 | 0.37 |
| pass | 0.4 | 0.56 | 0.70 | +0.27 | 0.31 |
| pass | 0.5 | 0.40 | 0.73 | +0.34 | 0.24 |
| pass | 0.6 | 0.27 | 0.76 | +0.41 | 0.18 |
| pass | 0.7 | 0.17 | 0.79 | +0.47 | 0.12 |
| env | 0.0 | 1.00 | 0.43 | -0.02 | 0.18 |
| env | 0.2 | 0.96 | 0.43 | -0.02 | 0.17 |
| env | 0.3 | 0.83 | 0.43 | -0.02 | 0.15 |
| env | 0.4 | 0.63 | 0.43 | -0.03 | 0.12 |
| env | 0.5 | 0.43 | 0.43 | -0.02 | 0.09 |
| env | 0.6 | 0.26 | 0.44 | -0.02 | 0.06 |
| env | 0.7 | 0.14 | 0.46 | -0.00 | 0.03 |
