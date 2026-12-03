# O radar como régua do mapa 3D (análise final)

Gerado em 2026-12-03 10:56. Caminhada interna (a externa ficou de fora: em espaço aberto há poucas superfícies planas de frente para o radar, e o método por planos não decidiu bem lá na versão 2). Parâmetros iguais aos da versão 2, fixados antes de ela rodar; nada foi ajustado depois de ver a interna. O Doppler (velocímetro) foi retirado: a borda do espectro, dominada pelo vazamento do eco de Doppler zero em bins de 0,25 m/s, deu velocidades cerca de duas vezes a do mapa e não decidiu nenhuma janela interna.

Métodos: rede = escala própria da rede; R0 = votação do pico mais forte; R1 = votação por trilhas consistentes; P1 = votação nos planos grandes (RANSAC), o método proposto; P1G = os votos P1 de todas as janelas somados numa escala comum pelo grafo de poses do mapa fundido (só geometria), o que dá uma escala do radar a toda janela. As tags não entram em nenhuma estimativa: só servem de juiz. Quando o método se abstém, '+ rede' usa a escala da rede (só para redes com saída em metros).

## Resultado principal: Pi3X

| caminhada | método | decididas | \|erro de escala\| nas decididas: mediano / médio / p90 / máx (%) | melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |
|---|---|---|---|---|---|
| interna | rede | 11/11 | 3.6 / 4.8 / 9.8 / 13.2 | - | - |
| interna | R0: votação, pico mais forte | 5/11 | 13.4 / 16.5 / 35.1 / 39.9 | 2/5 | 7.4 / 10.7 / 27.7 / 39.9 |
| interna | R1: votação, trilhas consistentes | 7/11 | 3.9 / 11.5 / 30.5 / 34.1 | 4/7 | 2.3 / 8.3 / 28.2 / 34.1 |
| interna | P1: votação nos planos grandes (RANSAC), trilhas | 5/11 | 1.7 / 1.6 / 2.8 / 3.1 | 5/5 | 1.8 / 2.0 / 3.6 / 4.5 |
| interna | P1G: planos, voto único do percurso pelo grafo de poses | 11/11 | 1.9 / 1.6 / 3.0 / 3.2 | 8/11 | 1.9 / 1.6 / 3.0 / 3.2 |

## Verificação com outra rede: da3

| caminhada | método | decididas | \|erro de escala\| nas decididas: mediano / médio / p90 / máx (%) | melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |
|---|---|---|---|---|---|
| interna | rede | 11/11 | 2.6 / 3.0 / 5.6 / 5.7 | - | - |
| interna | R0: votação, pico mais forte | 1/11 | 4.9 / 4.9 / 4.9 / 4.9 | 0/1 | 2.6 / 3.1 / 5.6 / 5.7 |
| interna | R1: votação, trilhas consistentes | 3/11 | 4.6 / 10.4 / 21.8 / 26.0 | 1/3 | 4.4 / 5.2 / 5.7 / 26.0 |
| interna | P1: votação nos planos grandes (RANSAC), trilhas | 3/11 | 3.0 / 7.6 / 14.7 / 17.6 | 1/3 | 3.0 / 4.5 / 5.7 / 17.6 |
| interna | P1G: planos, voto único do percurso pelo grafo de poses | 11/11 | 2.1 / 2.3 / 3.9 / 5.8 | 8/11 | 2.1 / 2.3 / 3.9 / 5.8 |

## Verificação com outra rede: mapanything

| caminhada | método | decididas | \|erro de escala\| nas decididas: mediano / médio / p90 / máx (%) | melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |
|---|---|---|---|---|---|
| interna | rede | 11/11 | 8.1 / 11.8 / 21.6 / 38.8 | - | - |
| interna | R0: votação, pico mais forte | 1/11 | 1.7 / 1.7 / 1.7 / 1.7 | 1/1 | 8.1 / 11.7 / 21.6 / 38.8 |
| interna | R1: votação, trilhas consistentes | 5/11 | 30.5 / 32.3 / 68.8 / 87.7 | 2/5 | 13.4 / 23.2 / 40.5 / 87.7 |
| interna | P1: votação nos planos grandes (RANSAC), trilhas | 3/11 | 1.1 / 1.5 / 2.7 / 3.0 | 3/3 | 5.6 / 10.0 / 21.6 / 38.8 |
| interna | P1G: planos, voto único do percurso pelo grafo de poses | 11/11 | 5.1 / 5.4 / 8.9 / 10.5 | 9/11 | 5.1 / 5.4 / 8.9 / 10.5 |

## Verificação com outra rede: vggt (saída sem escala métrica)

| caminhada | método | decididas | \|erro de escala\| nas decididas: mediano / médio / p90 / máx (%) | melhor que a rede | com recurso à rede: mediano / médio / p90 / máx (%) |
|---|---|---|---|---|---|
| interna | rede | 11/11 | - | - | - |
| interna | R0: votação, pico mais forte | 2/11 | 5.1 / 5.1 / 7.2 / 7.7 | - | - |
| interna | R1: votação, trilhas consistentes | 6/11 | 31.6 / 33.3 / 51.5 / 58.5 | - | - |
| interna | P1: votação nos planos grandes (RANSAC), trilhas | 1/11 | 3.4 / 3.4 / 3.4 / 3.4 | - | - |
| interna | P1G: planos, voto único do percurso pelo grafo de poses | 11/11 | 3.4 / 4.3 / 8.2 / 10.8 | - | - |

## Erro nas tags, por avistamento

| rede | caminhada | escala | avist. | \|erro de profundidade\| mediano / p90 (cm) | dentro de ±8 cm | \|erro do lado da tag\| mediano (%) [n] |
|---|---|---|---|---|---|---|
| da3 | interna | tags_sem_a_tag | 253 | 3.5 / 11.0 | 85 % | 1.6 [166] |
| da3 | interna | rede | 262 | 5.2 / 12.3 | 71 % | 3.7 [172] |
| da3 | interna | R0 + rede | 262 | 5.3 / 12.5 | 69 % | 3.8 [172] |
| da3 | interna | R1 + rede | 262 | 5.6 / 16.2 | 65 % | 3.8 [172] |
| da3 | interna | P1 + rede | 262 | 5.8 / 12.7 | 66 % | 3.8 [172] |
| da3 | interna | P1G + rede | 262 | 3.9 / 14.5 | 75 % | 2.5 [172] |
| da3 | interna | R0 | 14 | 10.7 / 31.2 | 29 % | 13.0 [3] |
| da3 | interna | R1 | 53 | 11.1 / 49.2 | 40 % | 1.0 [11] |
| da3 | interna | P1 | 44 | 7.9 / 14.1 | 50 % | 15.7 [10] |
| da3 | interna | P1G | 262 | 3.9 / 14.5 | 75 % | 2.5 [172] |
| mapanything | interna | tags_sem_a_tag | 257 | 4.0 / 17.5 | 73 % | 6.6 [163] |
| mapanything | interna | rede | 262 | 11.4 / 50.4 | 36 % | 6.5 [166] |
| mapanything | interna | R0 + rede | 262 | 11.3 / 50.4 | 37 % | 6.5 [166] |
| mapanything | interna | R1 + rede | 262 | 16.5 / 61.3 | 27 % | 9.0 [166] |
| mapanything | interna | P1 + rede | 262 | 6.8 / 50.4 | 54 % | 5.9 [166] |
| mapanything | interna | P1G + rede | 262 | 7.1 / 26.4 | 56 % | 5.2 [166] |
| mapanything | interna | R0 | 6 | 5.2 / 6.8 | 100 % | 11.2 [4] |
| mapanything | interna | R1 | 89 | 38.4 / 67.3 | 29 % | 35.9 [65] |
| mapanything | interna | P1 | 112 | 4.7 / 14.0 | 76 % | 4.4 [98] |
| mapanything | interna | P1G | 262 | 7.1 / 26.4 | 56 % | 5.2 [166] |
| pi3x | interna | tags_sem_a_tag | 253 | 2.4 / 8.6 | 89 % | 2.0 [166] |
| pi3x | interna | rede | 262 | 5.3 / 22.3 | 65 % | 3.5 [172] |
| pi3x | interna | R0 + rede | 262 | 6.4 / 42.4 | 57 % | 4.7 [172] |
| pi3x | interna | R1 + rede | 262 | 6.7 / 44.9 | 53 % | 6.9 [172] |
| pi3x | interna | P1 + rede | 262 | 4.1 / 10.6 | 81 % | 3.5 [172] |
| pi3x | interna | P1G + rede | 262 | 2.7 / 10.4 | 82 % | 2.2 [172] |
| pi3x | interna | R0 | 85 | 35.3 / 52.2 | 35 % | 27.7 [45] |
| pi3x | interna | R1 | 158 | 19.7 / 47.2 | 38 % | 33.1 [83] |
| pi3x | interna | P1 | 102 | 4.0 / 10.5 | 76 % | 3.9 [41] |
| pi3x | interna | P1G | 262 | 2.7 / 10.4 | 82 % | 2.2 [172] |
| vggt | interna | tags_sem_a_tag | 257 | 3.8 / 11.5 | 78 % | 5.6 [169] |
| vggt | interna | R0 + rede | 41 | 17.2 / 64.6 | 10 % | 12.4 [6] |
| vggt | interna | R1 + rede | 164 | 42.0 / 85.9 | 4 % | 28.7 [120] |
| vggt | interna | P1 + rede | 5 | 6.0 / 12.3 | 60 % | 10.7 [1] |
| vggt | interna | P1G + rede | 262 | 7.6 / 18.9 | 52 % | 4.7 [172] |
| vggt | interna | R0 | 41 | 17.2 / 64.6 | 10 % | 12.4 [6] |
| vggt | interna | R1 | 164 | 42.0 / 85.9 | 4 % | 28.7 [120] |
| vggt | interna | P1 | 5 | 6.0 / 12.3 | 60 % | 10.7 [1] |
| vggt | interna | P1G | 262 | 7.6 / 18.9 | 52 % | 4.7 [172] |

## Pi3X, janela a janela (interna)

| janela | quadros de radar | planos | avist. de tag | escala pelas tags | erro da rede (%) | P1 decide | erro P1 (%) | erro P1G (%) | erro R1 (%) | erro R0 (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 278 | 3 | 69 | 0.999 | +0.1 | não | - | +1.9 | - | - |
| 1 | 459 | 6 | 18 | 1.023 | -2.3 | sim | -0.6 | +2.1 | - | +39.9 |
| 3 | 451 | 5 | 29 | 1.064 | -6.0 | sim | -1.7 | -1.4 | -1.3 | -1.1 |
| 4 | 397 | 6 | 10 | 1.080 | -7.4 | sim | -0.1 | +0.1 | - | - |
| 7 | 476 | 4 | 12 | 1.152 | -13.2 | sim | -2.2 | -2.1 | +0.8 | - |
| 8 | 115 | 4 | 50 | 1.037 | -3.6 | não | - | -0.5 | -34.1 | - |
| 10 | 142 | 7 | 3 | 0.988 | +1.3 | não | - | +3.0 | - | - |
| 11 | 127 | 8 | 7 | 1.048 | -4.5 | não | - | -0.8 | +12.2 | +13.4 |
| 15 | 150 | 2 | 21 | 1.027 | -2.6 | não | - | -0.3 | +28.2 | +27.7 |
| 16 | 221 | 6 | 6 | 1.019 | -1.8 | não | - | -2.1 | -0.2 | +0.5 |
| 19 | 293 | 5 | 31 | 1.109 | -9.8 | sim | +3.1 | -3.2 | +3.9 | - |

Voto único do percurso (P1G): g = 1.018, razão de decisão 3.48 (decidido); a escala de cada janela é g vezes o tamanho relativo dela no grafo de poses do mapa fundido (só geometria, sem tags).


## Radar parado contra as tags (Bland-Altman)

859 avistamentos de uma pessoa com tags andando diante do radar parado (tomadas paradas e piloto). Diferença radar - tag: viés -1.4 cm, desvio-padrão 5.6 cm, limites de concordância de 95 % de -12.4 a +9.7 cm; mediana do \|erro\| 3.7 cm; distâncias de 0.53 a 3.80 m. A diferença inclui a distância entre a tag e a parte do corpo que mais reflete.

## Figuras

- `erro_por_janela_pi3x`: erro de escala de cada janela, rede × radar (P1 e P1G).

- `como_funciona_janela7`: como o radar escolhe a escala (planos, votos, uma janela e o percurso inteiro).
- `render_ajuste_janela7`: janela 7, quadro-chave 282; escala pelas tags 1.152, erro da rede -13.2 %, do radar -2.2 %; tags a 37.2 cm (rede) e 6.3 cm (radar) de onde o mapa as põe (mediana).
- `render_ajuste_janela19`: janela 19, quadro-chave 694; escala pelas tags 1.109, erro da rede -9.8 %, do radar +3.1 %; tags a 5.1 cm (rede) e 8.6 cm (radar) de onde o mapa as põe (mediana).
- `render_ajuste_janela4`: janela 4, quadro-chave 150; escala pelas tags 1.080, erro da rede -7.4 %, do radar -0.1 %; tags a 15.7 cm (rede) e 0.2 cm (radar) de onde o mapa as põe (mediana).
- `render_ajuste_janela3`: janela 3, quadro-chave 145; escala pelas tags 1.064, erro da rede -6.0 %, do radar -1.7 %; tags a 15.1 cm (rede) e 4.6 cm (radar) de onde o mapa as põe (mediana).
- `render_ajuste_janela1`: janela 1, quadro-chave 42; escala pelas tags 1.023, erro da rede -2.3 %, do radar -0.6 %; tags a 1.5 cm (rede) e 0.7 cm (radar) de onde o mapa as põe (mediana).

## Como ler

- 'decididas': janelas em que o método se compromete com uma escala; nas outras ele se abstém.
- Útil = decide boa parte das janelas, erra pouco nelas e, com recurso à rede, não piora a média nem o máximo em relação à rede sozinha.
- O lado da tag só é medido em tags com pelo menos 24 px na resolução do mapa.
- Para a VGGT (sem escala métrica) não há recurso à rede: compare só as decididas.

