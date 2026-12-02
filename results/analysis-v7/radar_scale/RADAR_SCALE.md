# O radar como régua do mapa 3D (análise final)

Gerado em 2026-12-02 18:30. Caminhada interna (a externa ficou de fora: em espaço aberto há poucas superfícies planas de frente para o radar, e o método por planos não decidiu bem lá na versão 2). Parâmetros iguais aos da versão 2, fixados antes de ela rodar; nada foi ajustado depois de ver a interna. O Doppler (velocímetro) foi retirado: a borda do espectro, dominada pelo vazamento do eco de Doppler zero em bins de 0,25 m/s, deu velocidades cerca de duas vezes a do mapa e não decidiu nenhuma janela interna.

Métodos: rede = escala própria da rede; R0 = votação do pico mais forte; R1 = votação por trilhas consistentes; P1 = votação nos planos grandes (RANSAC), o método proposto. Quando o método se abstém, '+ rede' usa a escala da rede (só para redes com saída em metros).

## pi3x

| caminhada | método | decididas | \|erro de escala\| nas decididas: mediano / médio / p90 / máx (%) | melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |
|---|---|---|---|---|---|
| interna | rede | 11/11 | 3.6 / 4.8 / 9.8 / 13.2 | - | - |
| interna | R0: votação, pico mais forte | 5/11 | 13.4 / 16.5 / 35.1 / 39.9 | 2/5 | 7.4 / 10.7 / 27.7 / 39.9 |
| interna | R1: votação, trilhas consistentes | 7/11 | 3.9 / 11.5 / 30.5 / 34.1 | 4/7 | 2.3 / 8.3 / 28.2 / 34.1 |
| interna | P1: votação nos planos grandes (RANSAC), trilhas | 5/11 | 1.7 / 1.6 / 2.8 / 3.1 | 5/5 | 1.8 / 2.0 / 3.6 / 4.5 |

## Erro nas tags, por avistamento

| rede | caminhada | escala | avist. | \|erro de profundidade\| mediano / p90 (cm) | dentro de ±8 cm | \|erro do lado da tag\| mediano (%) [n] |
|---|---|---|---|---|---|---|
| pi3x | interna | tags_sem_a_tag | 253 | 2.4 / 8.6 | 89 % | 2.0 [166] |
| pi3x | interna | rede | 262 | 5.3 / 22.3 | 65 % | 3.5 [172] |
| pi3x | interna | R0 + rede | 262 | 6.4 / 42.4 | 57 % | 4.7 [172] |
| pi3x | interna | R1 + rede | 262 | 6.7 / 44.9 | 53 % | 6.9 [172] |
| pi3x | interna | P1 + rede | 262 | 4.1 / 10.6 | 81 % | 3.5 [172] |
| pi3x | interna | R0 | 85 | 35.3 / 52.2 | 35 % | 27.7 [45] |
| pi3x | interna | R1 | 158 | 19.7 / 47.2 | 38 % | 33.1 [83] |
| pi3x | interna | P1 | 102 | 4.0 / 10.5 | 76 % | 3.9 [41] |

## Pi3X, janela a janela (interna)

| janela | quadros de radar | planos | avist. de tag | escala pelas tags | erro da rede (%) | P1 decide | erro P1 (%) | erro R1 (%) | erro R0 (%) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 278 | 3 | 69 | 0.999 | +0.1 | não | - | - | - |
| 1 | 459 | 6 | 18 | 1.023 | -2.3 | sim | -0.6 | - | +39.9 |
| 3 | 451 | 5 | 29 | 1.064 | -6.0 | sim | -1.7 | -1.3 | -1.1 |
| 4 | 397 | 6 | 10 | 1.080 | -7.4 | sim | -0.1 | - | - |
| 7 | 476 | 4 | 12 | 1.152 | -13.2 | sim | -2.2 | +0.8 | - |
| 8 | 115 | 4 | 50 | 1.037 | -3.6 | não | - | -34.1 | - |
| 10 | 142 | 7 | 3 | 0.988 | +1.3 | não | - | - | - |
| 11 | 127 | 8 | 7 | 1.048 | -4.5 | não | - | +12.2 | +13.4 |
| 15 | 150 | 2 | 21 | 1.027 | -2.6 | não | - | +28.2 | +27.7 |
| 16 | 221 | 6 | 6 | 1.019 | -1.8 | não | - | -0.2 | +0.5 |
| 19 | 293 | 5 | 31 | 1.109 | -9.8 | sim | +3.1 | +3.9 | - |

## Radar parado contra as tags (Bland-Altman)

859 avistamentos de uma pessoa com tags andando diante do radar parado (tomadas paradas e piloto). Diferença radar - tag: viés -1.4 cm, desvio-padrão 5.6 cm, limites de concordância de 95 % de -12.4 a +9.7 cm; mediana do \|erro\| 3.7 cm; distâncias de 0.53 a 3.80 m. A diferença inclui a distância entre a tag e a parte do corpo que mais reflete.

## Figura de antes e depois

`render_ajuste_janela7.png`: janela 7 do Pi3X, quadro-chave 282. Escala pelas tags 1.152; erro da escala da rede -13.2 %, do radar (P1) -2.2 %.

## Como ler

- 'decididas': janelas em que o método se compromete com uma escala; nas outras ele se abstém.
- Útil = decide boa parte das janelas, erra pouco nelas e, com recurso à rede, não piora a média nem o máximo em relação à rede sozinha.
- O lado da tag só é medido em tags com pelo menos 24 px na resolução do mapa.
- Para a VGGT (sem escala métrica) não há recurso à rede: compare só as decididas.

