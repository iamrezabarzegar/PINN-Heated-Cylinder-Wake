# PINN for a Heated-Cylinder Wake

I trained a time-dependent physics-informed neural network (PINN) in PyTorch to predict the velocity $(u, v)$, pressure $p$ and temperature $T$ around a heated circular cylinder from the coordinates $(x, y, t)$ alone, with no simulation or experimental data. The goal was to find out whether a mesh-free network trained only on the governing equations could produce the von Kármán vortex street behind the cylinder at Re = 200 and its shedding frequency.

It could not, and the repository documents why. Over five design iterations the model moved from a small, wall-bounded domain to an open domain with far-field side conditions, wake-biased collocation points and an early inlet perturbation. The saved analysis of the final version reports a Strouhal number of 0.153. When I reloaded the checkpoint and analyzed it again, the learned flow turned out to be a steady, mirror-symmetric wake that drifts slowly, and the reported frequency follows the lower edge of the frequency search band rather than any oscillation in the signal.

![Computational domain with boundary conditions and a sample of interior collocation points colored by sampling group](docs/images/domain-and-collocation-points.png)

*The domain, its boundary conditions and a 6000-point draw of the interior collocation points: uniform (20%), wake band (55%) and ring around the cylinder (25%).*

## Problem

The cylinder has unit diameter and sits at the origin of the domain $x \in [-4, 12]$, $y \in [-4, 4]$, with $t \in [0, 60]$. All quantities are dimensionless. The network minimizes the residuals of the two-dimensional incompressible Navier-Stokes, continuity and energy equations at Re = 200 and Pr = 0.71:

$$\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$$

$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} + v \frac{\partial u}{\partial y} = -\frac{\partial p}{\partial x} + \frac{1}{Re} \nabla^2 u$$

$$\frac{\partial v}{\partial t} + u \frac{\partial v}{\partial x} + v \frac{\partial v}{\partial y} = -\frac{\partial p}{\partial y} + \frac{1}{Re} \nabla^2 v$$

$$\frac{\partial T}{\partial t} + u \frac{\partial T}{\partial x} + v \frac{\partial T}{\partial y} = \frac{1}{Re \cdot Pr} \nabla^2 T$$

together with inlet, outlet, far-field, no-slip and wall-temperature conditions on the cylinder, and the initial condition. The shedding frequency $f$ is reported as the Strouhal number $St = f D / U_\infty$; for this flow it should be about 0.196.

## Final configuration

| Item | Setting |
|:--|:--|
| Network | 3 inputs, 6 hidden layers of 128 Tanh units, 4 outputs; 83,588 parameters |
| Collocation | 80,000 points per draw (20% uniform, 55% wake band, 25% ring), redrawn every 1000 steps |
| Loss weights | continuity 0.5, pressure gauge 1, boundary and initial terms 10 |
| Adam | learning rate 10⁻³ with cosine decay over 37,000 steps, gradients clipped at norm 1.0 |
| Time-window stages | t ≤ 5: 6000 steps; t ≤ 20: 9000 steps; t ≤ 60: 22,000 steps |
| L-BFGS | 16 chunks of at most 250 iterations after Adam |

## Five design iterations

| Version | Domain and time shown | What the saved figures show | Reported St |
|:--|:--|:--|:--|
| 1 | [−2, 8] × [−2, 2], t = 5 | loss, u and T; the flow almost stops behind the cylinder | none |
| 2 | [−2, 8] × [−2, 2], t = 40 | vorticity sheets along the side walls and a steady wake | 0.144 |
| 3 | [−4, 12] × [−4, 4], t = 60 | steady symmetric shear layers; spectrum largest at f = 0 | 0.151 |
| 4 | [−4, 12] × [−4, 4], t = 45 to 60 | four nearly identical vorticity snapshots | 0.154 / 0.152 |
| 5 | [−4, 12] × [−4, 4], t = 53 to 60 | the same field with fluctuations of about 0.06 | 0.149 / 0.146 |

The figures each version produced are in [`results/`](results), one folder per version.

![Vorticity at t = 45, 50, 55 and 60 from version 4; the four snapshots are nearly identical](docs/images/version-4-vorticity-snapshots.png)

*Version 4: vorticity at t = 45, 50, 55 and 60. A shedding wake would change visibly between these times.*

## What the checkpoint shows

Reloading [`checkpoints/re200_openflow_xm4_x12_ym4_y4_t60.pt`](checkpoints) reproduces the saved values exactly: St = 0.154 and 0.152 at the mirrored probes (4, ±0.7), a mean of 0.153 and a probe correlation of −0.996. The re-analysis also shows what those numbers mean:

- No probe signal completes a single oscillation in the analysis window, and the spectra fall monotonically from zero frequency.
- The reported value follows the lower edge of the frequency search band: a lower edge of 0.10 gives 0.153, and 0.14 gives 0.20.
- In a vortex street the transverse velocity at mirrored probes moves in phase. The correlation of −0.996 therefore confirms that the slow drift of the learned wake is mirror-symmetric.

![Re-analysis of the saved checkpoint: raw probe signals over the whole run and their spectra](docs/images/checkpoint-reanalysis.png)

![Temperature field at t = 60 from the saved checkpoint with contour lines](docs/images/temperature-t60.png)

*Temperature at t = 60 computed from the saved checkpoint.*

The model therefore did not reproduce vortex shedding, which agrees with published experience with data-free PINNs for this flow. The changes most likely to help are a perturbation whose transverse velocity is even in y, causal weighting in time and more collocation points ahead of the cylinder.

## Running it

The notebook was written for Google Colab with a GPU. Open [`pinn_heated_cylinder_wake.ipynb`](pinn_heated_cylinder_wake.ipynb) in Colab and run the five cells in order: setup, network, physics residuals, sampling, and training with validation. The first cell mounts Google Drive and keeps checkpoints in `MyDrive/pinn_checkpoints`; if the mount fails it uses `/content/pinn_checkpoints`.

To analyze the trained model instead of training again, copy the file from `checkpoints/` into that folder before running the last cell; the notebook loads `re200_openflow_xm4_x12_ym4_y4_t60.pt` and continues from it.

To run it locally, install the dependencies and change `CKPT_DIR` in the first cell to a local folder:

```bash
pip install -r requirements.txt
jupyter notebook pinn_heated_cylinder_wake.ipynb
```

## Repository layout

| Path | Contents |
|:--|:--|
| `pinn_heated_cylinder_wake.ipynb` | The final notebook, with its saved outputs |
| `checkpoints/` | Trained network and optimizer state (83,588 parameters) |
| `results/version-1` to `version-5` | Figures saved by each design iteration |
| `docs/` | Project report (PDF and Word) and the figures used here |

## Report

The report covers the formulation, the five iterations, the re-analysis of the checkpoint with the residuals of the learned field, and the limitations: [docs/PINN Heated-Cylinder Wake - Project Report.pdf](docs/PINN%20Heated-Cylinder%20Wake%20-%20Project%20Report.pdf) ([Word version](docs/PINN%20Heated-Cylinder%20Wake%20-%20Project%20Report.docx)).

Independent academic project, Sharif University of Technology.

## License

MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology · [github.com/iamrezabarzegar](https://github.com/iamrezabarzegar)
