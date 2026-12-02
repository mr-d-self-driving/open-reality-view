# Status (1 December 2026)

Where the project stands. The method is in [`ARCHITECTURE.md`](ARCHITECTURE.md); every experiment behind these
statements is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

## What works

Settings: `configs/reality_view_av2.yaml`. Checked on four Argoverse 2 clips (graffiti street, Miami boulevard,
bus clip, turn clip) with the camera tour.

| Part | State |
| --- | --- |
| Causal replay | Strict: any read ahead of the current tick raises an error; tested on full clips |
| Static world | Buildings, murals, road markings and parked cars are sharp and hold their shape through orbits |
| Moving objects | Cars, vans, trucks and pedestrians move without trails; trucks keep a recognisable shape |
| Parked and badly seen cars | Completed with a body shape in the car's own colour, with a painted roof |
| Road | One even surface across cameras (brightness matching); unseen road continues the road around it |
| Own car | Shaded 3D body lit by the real sky |
| Browser viewer | Orbit, height, distance and time on a saved drive, about 0.8 s per frame |

## Full map of a drive (2 December 2026)

- `--save_world` also writes `world_map.npz`: every confirmed static point of the whole drive. Points that leave
  the live window go to a worker thread, with no measurable cost to the live loop.
- The browser viewer has a "Full map" switch, `scripts/fly_map.py` renders a drone fly-through, and
  `scripts/export_world.py` writes a standard splat `.ply`.
- Vehicles that stood still are restored from the per-tick vehicle layer.
- Not good yet: surfaces more than about 40 m to the side are thin, roofs and unseen ground are a flat fill, and
  this view has no repair pass.

## Measured

Share of pixels that pop between consecutive frames after motion compensation (`scripts/video_check.py`), far half /
near half of the view. Lower is steadier.

| Clip | Far half | Near half |
| --- | --- | --- |
| Graffiti street | 3.6 % | 1.4 % |
| Miami boulevard | 9.8 % | 3.3 % |
| Bus clip | 4.8 % | 2.1 % |
| Turn clip | 4.3 % | 3.2 % |

Speed on a DGX Spark at 1440x810: about 0.2 Hz (geometry about 2.9 s per map update, render and repair pass about
0.8 s per frame). The target is 18 Hz.

## Known problems

1. **Speed.** Two orders of magnitude from real time.
2. **Stand-ins.** Depth uses LiDAR where it has returns; moving objects use the dataset's 3D boxes. The target is
   camera-only.
3. **Horizon.** The map now reaches 220 m using LiDAR-measured surfaces only beyond 100 m, which shows real
   distant cars, trees and buildings at the end of a street. Farther out, and on tall far buildings with few
   returns, it is still a flat fill or patchy. Image-based backdrops were tried in four forms and rejected.
4. **Glass.** Windows and glass fronts are still speckled in places (a facade-plane fix removes part of it).
5. **Car outlines.** Fuzzy in places.
6. **Flicker.** Far, thinly observed surfaces change from frame to frame, most on the Miami clip.
7. **Third-party research models.** The repair pass (Difix) and the depth model (Depth Anything V2 Large) are
   limited to research use. See [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Tried and not adopted

- **Own repair model** (Difix weights with a LoRA, trained on pairs made by withholding one camera): repairs badly
  seen cars but softens well-seen ones; more data and steps did not change that.
- **Video fixer ArtiFixer:** output looked unnatural.
- **Live far field** beyond the map, flat or depth-aware: ghost facades or torn fragments in the sky.

## Camera-only path

`configs/tesla_world_v12b.yaml` runs on Tesla footage without LiDAR or boxes ([`tesla.md`](tesla.md)). It is far
behind the Argoverse 2 results: slabbed road, sparse surroundings, moving objects as flat cut-outs.

## Direction

Replace the restricted third-party parts with our own or permissively licensed ones (table at the end of
`THIRD_PARTY.md`), make geometry camera-only, and get the per-tick cost down toward real time.
