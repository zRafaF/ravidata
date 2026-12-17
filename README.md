# RAVIDATA: RAdar, VIsual and inertial DATAset

A 60 GHz FMCW radar, a phone camera and the phone's IMU recorded together, and the tools to record, align and analyse
them.

## Versions

| version | where | what |
|---|---|---|
| v1.0.0 | tag [`v1.0.0`](https://github.com/zRafaF/ravidata/tree/v1.0.0), branch [`v1`](https://github.com/zRafaF/ravidata/tree/v1) | the version used in the thesis below. Later fixes to v1 go on branch `v1` as v1.0.x |
| v2 | this branch (`main`) | in development |

v2 will consist of one PC program that records the radar, a phone app and, optionally, a depth camera, with clock
synchronisation driven by the PC.

The history of this repository was consolidated on 2026-12-17. It starts with the thesis version.

## Links

- Data: <https://huggingface.co/datasets/DoninhaD/ravidata> (CC BY-NC 4.0). v1 needs dataset v1.1 or later.
- Thesis: R. F. Meneses, *Escala métrica para reconstruções 3D de redes neurais feed-forward com radar FMCW de 60 GHz
  de baixo custo* (Metric scale for 3D reconstructions from feed-forward neural networks with a low-cost 60 GHz FMCW
  radar), undergraduate thesis, UTFPR, 2026. It used ravidata v1.0.0.
- Licence: PolyForm Noncommercial 1.0.0 ([`LICENSE.md`](LICENSE.md)), for every version in this repository.

## Running v1

```bash
git clone --branch v1 https://github.com/zRafaF/ravidata ravidata-v1
cd ravidata-v1
make install    # uv environment from uv.lock
make help       # every command
```
